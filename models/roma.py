"""Whole-frame 3008x2008 matchers: no spatial resize or image tiles.

LoFTR uses the paper's exact streaming dual-softmax/sequential backbone.
RoMa uses minimal replicate padding to 2016x3024 (multiple of 14 and 16),
sequential whole-image encoding with CPU feature storage, and streamed GP
kernels. GP Cholesky may run on CPU when GPU workspace is insufficient.
These are execution adaptations, not feature/image subsampling.
"""
from pathlib import Path
import sys, math, types, inspect, textwrap, gc, time, hashlib
from collections import OrderedDict
import cv2, numpy as np, torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def streamed_gp(self, x, y, **kwargs):
    """Exact GP posterior; materialize only Kyy, not the full Kxy."""
    if self.training or not self.no_cov:
        raise ValueError("Frozen no-covariance inference required")
    b, c, h, w = x.shape
    f = self.reshape(self.get_pos_enc(y))
    ny = y.shape[-2] * y.shape[-1]
    x = self.reshape(x.float())
    y = self.reshape(y.float())
    if b != 1:
        raise ValueError("Sequential batch-one GP required")
    row_chunk = 256
    free, _ = torch.cuda.mem_get_info(x.device) if x.is_cuda else (0, 0)
    # Budget Kyy, Cholesky output, and a conservative workspace margin.
    cpu = not x.is_cuda or free < 2 * ny * ny * 4 + 1400 * 1024**2
    device = torch.device("cpu") if cpu else x.device
    k = torch.empty((b, ny, ny), dtype=torch.float32, device=device)
    for s in range(0, ny, row_chunk):
        k[:, s : s + row_chunk] = self.K(y[:, s : s + row_chunk], y).to(device)
    k.diagonal(dim1=-2, dim2=-1).add_(self.sigma_noise)
    try:
        chol = torch.linalg.cholesky(k)
    except torch.OutOfMemoryError:
        if device.type == "cpu":
            raise
        k = k.cpu()
        torch.cuda.empty_cache()
        chol = torch.linalg.cholesky(k)
        device = torch.device("cpu")
    del k
    emb = torch.cholesky_solve(f.to(device), chol).to(x.device)
    del chol
    posterior = torch.empty(
        (b, x.shape[1], f.shape[-1]), dtype=emb.dtype, device=x.device
    )
    for s in range(0, x.shape[1], row_chunk):
        posterior[:, s : s + row_chunk] = self.K(x[:, s : s + row_chunk], y) @ emb
    self._execution_device = device.type
    return posterior.transpose(1, 2).reshape(b, f.shape[-1], h, w)


def install_offloaded_decoder(model):
    """Keep original decoder algebra and loop; transfer only current-scale maps."""
    from romatch.models import matcher as module

    source = textwrap.dedent(inspect.getsource(module.Decoder.forward))
    source = source.replace("device = f1[1].device", "device = torch.device('cuda')")
    source = source.replace("device=f1[coarsest_scale].device", "device=device")
    source = source.replace(
        "f1_s, f2_s = f1[ins], f2[ins]",
        "f1_s, f2_s = f1[ins].to(device), f2[ins].to(device)",
    )
    ns = dict(module.__dict__)
    exec(source, ns)
    model.decoder.forward = types.MethodType(ns["forward"], model.decoder)

    def extract(self, batch, batched=True, upsample=False):
        if not batched or upsample:
            raise ValueError("Batch-one whole-frame native pass only")
        pyramids = []
        cache = self._full_image_cache
        for index, key in enumerate(["im_A", "im_B"]):
            identity = self._active_image_keys[index]
            if identity not in cache:
                maps = self.encoder(batch[key], upsample=False)
                cache[identity] = {s: v.cpu() for s, v in maps.items()}
                del maps
                if len(cache) > 2:
                    cache.popitem(last=False)
                torch.cuda.empty_cache()
            cache.move_to_end(identity)
            pyramids.append(cache[identity])
        return {s: torch.cat([p[s] for p in pyramids], 0) for s in pyramids[0]}

    model._full_image_cache = OrderedDict()
    model.extract_backbone_features = types.MethodType(extract, model)


def load_roma():
    sys.path.insert(0, str(ROOT / "third_party/RoMa_official"))
    from functools import partial
    import romatch.utils.local_correlation as corr

    corr.shitty_native_torch_local_corr = partial(striped_roma_correlation, rows=8)
    from romatch import roma_outdoor

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    weights = Path(torch.hub.get_dir()) / "checkpoints"
    model = roma_outdoor(
        device="cuda",
        weights=torch.load(
            weights / "roma_outdoor.pth", map_location="cpu", weights_only=True
        ),
        dinov2_weights=torch.load(
            weights / "dinov2_vitl14_pretrain.pth",
            map_location="cpu",
            weights_only=True,
        ),
        coarse_res=(2016, 3024),
        upsample_res=(2016, 3024),
        upsample_preds=False,
        symmetric=False,
        use_custom_corr=False,
        amp_dtype=torch.float16,
    )
    model.eval().requires_grad_(False)
    for dino in model.encoder.dinov2_vitl14:
        dino.eval().requires_grad_(False)
    gp = model.decoder.gps["16"]
    original = gp.forward
    with torch.inference_mode():
        torch.manual_seed(42)
        x = torch.randn(1, 512, 8, 9, device="cuda")
        y = torch.randn(1, 512, 9, 8, device="cuda")
        a = original(x, y)
        b = streamed_gp(gp, x, y)
        error = float((a - b).abs().max())
    if error > 1e-5:
        raise ValueError(f"GP execution parity failed: {error}")
    gp.forward = types.MethodType(streamed_gp, gp)
    install_offloaded_decoder(model)
    model._fullframe_metadata = dict(
        GP_small_case_max_abs=error,
        image_resize=False,
        image_tiles=False,
        padded_size=[2016, 3024],
        native_size=[2008, 3008],
        coarse_image_size=[2016, 3024],
        upsample_preds=False,
        GP="streamed full-set kernels, full Cholesky, CPU fallback",
        feature_storage="CPU, full-frame sequential encoders",
        feature_cache="CPU LRU2, exact full-image RGB SHA keys",
    )
    return model


def roma_pair(model, a, b):
    if a.shape[:2] != (2008, 3008) or b.shape[:2] != a.shape[:2]:
        raise ValueError("Whole 3008x2008 RGB required")

    def tensor(im):
        im = cv2.copyMakeBorder(im, 0, 8, 0, 16, cv2.BORDER_REPLICATE)
        x = torch.from_numpy(im.copy()).permute(2, 0, 1).float()[None] / 255.0
        return (
            (x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
            / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        ).cuda()

    result = {}
    for direction, im0, im1 in [("forward", a, b), ("reverse", b, a)]:
        model._active_image_keys = [
            hashlib.sha256(im.tobytes()).hexdigest() for im in [im0, im1]
        ]
        with torch.inference_mode():
            warp, certainty = model.match(tensor(im0), tensor(im1), device="cuda")
        if warp.ndim == 4:
            warp = warp[0]
        if certainty.ndim == 3:
            certainty = certainty[0]
        coords = warp[:2008, :3008, 2:4].float().cpu().numpy()
        q = certainty[:2008, :3008].float().cpu().numpy()
        # Padded normalized reference coordinates -> original normalized centres.
        coords[..., 0] = (coords[..., 0] + 1) * (3024 / 3008) - 1
        coords[..., 1] = (coords[..., 1] + 1) * (2016 / 2008) - 1
        q[(np.abs(coords) > 1).any(-1)] = 0
        result[direction + "_flow"] = coords
        result[direction + "_certainty"] = q
        del warp, certainty
        torch.cuda.empty_cache()
    return result


def striped_roma_correlation(
    feature0,
    feature1,
    warp,
    local_window,
    B,
    K,
    c,
    r,
    h,
    w,
    device,
    padding_mode="zeros",
    sample_mode="bilinear",
    dtype=torch.float32,
    rows=32,
):
    """Exactly the official native local-correlation operations, in row chunks.

    The support feature image and normalized grid remain global. Only query
    rows are chunked; there is no change to neighbourhood, weights or scales.
    """
    corr = torch.empty((B, K, h, w), device=device, dtype=dtype)
    for batch in range(B):
        for start in range(0, h, rows):
            end = min(h, start + rows)
            coords = (
                warp[batch, start:end, :, None] + local_window[:, None, None]
            ).reshape(1, end - start, w * K, 2)
            sampled = F.grid_sample(
                feature1[batch : batch + 1],
                coords,
                padding_mode=padding_mode,
                align_corners=False,
                mode=sample_mode,
            ).reshape(c, end - start, w, K)
            corr[batch, :, start:end] = (
                (feature0[batch, :, start:end, ..., None] / (c**0.5) * sampled)
                .sum(0)
                .permute(2, 0, 1)
            )
    return corr, None
