from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import MethodType

import cv2
import numpy as np
import torch


def streaming_coarse(self, a, b, data, mask_c0=None, mask_c1=None):
    if self.training or self.match_type != "dual_softmax" or a.shape[0] != 1:
        raise ValueError("Streaming LoFTR requires eval dual-softmax, batch one")
    if mask_c0 is not None or mask_c1 is not None or "mask0" in data or "mask1" in data:
        raise ValueError("Streaming LoFTR uses image-wide features; filter semantic masks afterwards")
    a, b = [f / f.shape[-1] ** 0.5 for f in (a, b)]
    a, b = a[0], b[0]
    length, size = len(a), len(b)
    row_norm = torch.empty(length, device=a.device, dtype=a.dtype)
    col_norm = torch.full((size,), -torch.inf, device=a.device, dtype=a.dtype)
    for start in range(0, length, self._stream_chunk):
        stop = min(start + self._stream_chunk, length)
        sim = (a[start:stop] @ b.T) / self.temperature
        row_norm[start:stop] = sim.logsumexp(-1)
        col_norm = torch.logaddexp(col_norm, sim.logsumexp(0))

    # Borders are excluded from selection, but participate in normalisation and
    # mutual maxima exactly as in upstream get_coarse_match.
    def interior(count, shape):
        ids = torch.arange(count, device=a.device)
        y, x = ids // shape[1], ids % shape[1]
        border = self.border_rm
        return (y >= border) & (y < shape[0] - border) & (x >= border) & (x < shape[1] - border)

    allowed0, allowed1 = interior(length, data["hw0_c"]), interior(size, data["hw1_c"])
    row_max = torch.empty(length, device=a.device, dtype=a.dtype)
    valid_max = torch.empty_like(row_max)
    row_j = torch.empty(length, device=a.device, dtype=torch.long)
    col_max = torch.full((size,), -torch.inf, device=a.device, dtype=a.dtype)
    for start in range(0, length, self._stream_chunk):
        stop = min(start + self._stream_chunk, length)
        sim = (a[start:stop] @ b.T) / self.temperature
        confidence = torch.exp(sim - row_norm[start:stop, None]) * torch.exp(sim - col_norm[None])
        row_max[start:stop] = confidence.max(-1).values
        col_max = torch.maximum(col_max, confidence.max(0).values)
        confidence[:, ~allowed1] = -torch.inf
        value, index = confidence.max(-1)
        valid_max[start:stop], row_j[start:stop] = value, index
    selected = allowed0 & (valid_max > self.thr) & (valid_max == row_max) & (valid_max == col_max[row_j])
    i = torch.where(selected)[0]
    j, conf = row_j[i], valid_max[i]
    batch = torch.zeros_like(i)
    scale = data["hw0_i"][0] / data["hw0_c"][0]
    scale0 = scale * data["scale0"][batch] if "scale0" in data else scale
    scale1 = scale * data["scale1"][batch] if "scale1" in data else scale
    points0 = torch.stack((i % data["hw0_c"][1], i // data["hw0_c"][1]), -1) * scale0
    points1 = torch.stack((j % data["hw1_c"][1], j // data["hw1_c"][1]), -1) * scale1
    data.update(
        b_ids=batch,
        i_ids=i,
        j_ids=j,
        gt_mask=conf == 0,
        m_bids=batch,
        mkpts0_c=points0.to(a.dtype),
        mkpts1_c=points1.to(a.dtype),
        mconf=conf,
    )


def install_streaming_loftr(model, chunk=256, sequential_backbone=False):
    if model.training or type(chunk) is not int or chunk < 1:
        raise ValueError("Frozen LoFTR and positive chunk required")
    matching = model.coarse_matching
    matching._stream_chunk = chunk
    matching.forward = MethodType(streaming_coarse, matching)
    if sequential_backbone:
        original = model.backbone.forward

        def forward(self, images):
            if self.training:
                raise ValueError("Sequential LoFTR backbone is evaluation only")
            if images.shape[0] == 1:
                return original(images)
            outputs = [original(image) for image in images.split(1)]
            return tuple(torch.cat([out[level] for out in outputs], 0) for level in range(len(outputs[0])))

        model.backbone.forward = MethodType(forward, model.backbone)
    return model


@dataclass
class Motion:
    affine: np.ndarray
    background_motion_px: np.ndarray
    n_tracks: int
    n_inliers: int
    inlier_ratio: float
    rmse_px: float
    image_rotation_rad: float
    image_scale: float
    overlap_fraction: float = 1.0
    spatial_coverage: float = 1.0


def _gray(img):
    if img is None:
        raise ValueError("Missing frame image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def prepare_ground_mask(mask, shape, erosion_px=3):
    """Validate native geometry and shrink allowed ground; never resize masks."""
    ground = np.asarray(mask)
    if ground.ndim != 2 or ground.shape != tuple(shape):
        raise ValueError("Ground mask size mismatch; native dimensions required")
    if (
        not (np.issubdtype(ground.dtype, np.number) or ground.dtype == np.bool_)
        or not np.isfinite(ground).all()
    ):
        raise ValueError("Ground mask must be finite numeric or boolean pixels")
    if not isinstance(erosion_px, (int, np.integer)) or erosion_px < 0:
        raise ValueError("Ground erosion must be a nonnegative integer")
    ground = (ground > 0).astype(np.uint8) * 255
    if erosion_px:
        ground = cv2.erode(
            ground,
            np.ones((2 * erosion_px + 1, 2 * erosion_px + 1), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return ground


def points_in_ground(points, mask):
    """Finite/in-image endpoints first; clipping must not rescue outside tracks."""
    xy = np.asarray(points)
    h, w = mask.shape
    inside = np.isfinite(xy).all(axis=1) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    safe = np.where(inside[:, None], xy, 0.0)
    px = np.clip(np.rint(safe[:, 0]), 0, w - 1).astype(np.int64)
    py = np.clip(np.rint(safe[:, 1]), 0, h - 1).astype(np.int64)
    return inside & (mask[py, px] > 0)


@dataclass(frozen=True)
class LoFTRConfig:
    max_side: int = 3008
    confidence: float = 0.5
    seed: int = 42

    def __post_init__(self):
        if self.max_side < 32 or not 0 <= self.confidence <= 1:
            raise ValueError("Invalid LoFTR resolution/confidence")


def network_image(gray, max_side):
    """Resize in memory preserving aspect, then pad to stride 8; JPEG unchanged."""
    h, w = gray.shape
    ratio = min(1.0, max_side / max(h, w))
    rh, rw = max(1, round(h * ratio)), max(1, round(w * ratio))
    resized = cv2.resize(gray, (rw, rh), interpolation=cv2.INTER_AREA) if (rh, rw) != (h, w) else gray
    padded = cv2.copyMakeBorder(resized, 0, (-rh) % 8, 0, (-rw) % 8, cv2.BORDER_REPLICATE)
    return padded, (rw / w, rh / h), (rh, rw)


def native_points(points, scales):
    # Inverse of OpenCV's pixel-centre resize mapping, separately in x and y.
    return ((np.asarray(points, dtype=np.float64) + 0.5) / np.asarray(scales) - 0.5).astype(np.float32)


def fit_correspondences(a, b, shape):
    """Same RANSAC/similarity settings and centre displacement as classical KLT."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if len(a) < 20:
        return None, np.zeros(len(a), bool)
    affine, inliers = cv2.estimateAffinePartial2D(
        a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=3000, confidence=0.995, refineIters=10
    )
    if (
        affine is None
        or inliers is None
        or not np.isfinite(affine).all()
        or np.linalg.det(affine[:, :2]) <= 0
    ):
        return None, np.zeros(len(a), bool)
    selected = inliers.ravel().astype(bool)
    if selected.sum() < 12:
        return None, selected
    residual = a @ affine[:, :2].T + affine[:, 2] - b
    rmse = float(np.sqrt(np.mean(np.sum(residual[selected] ** 2, axis=1))))
    h, w = shape
    centre = np.array([w / 2.0, h / 2.0])
    displacement = affine[:, :2] @ centre + affine[:, 2] - centre
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    warped = (corners @ affine[:, :2].T + affine[:, 2]).astype(np.float32)
    overlap = float(cv2.intersectConvexConvex(corners, warped)[0] / (w * h))
    spatial = float(cv2.contourArea(cv2.convexHull(b[selected])) / (w * h))
    a00, a10 = affine[0, 0], affine[1, 0]
    return Motion(
        affine,
        displacement,
        len(a),
        int(selected.sum()),
        float(selected.mean()),
        rmse,
        float(np.arctan2(a10, a00)),
        float(np.hypot(a00, a10)),
        overlap,
        spatial,
    ), selected


class LoFTRMatcher:
    def __init__(self, weights=None, device="cuda", config=None, model=None):
        import torch

        self.torch = torch
        self.config = config or LoFTRConfig()
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; select --device cpu explicitly")
        started = perf_counter()
        torch.manual_seed(self.config.seed)
        # Disable TF32 for subpixel geometry reproducibility; no AMP/FP16.
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.weights_path = None
        if model is None:
            import kornia
            from kornia.feature import LoFTR

            self.weights_path = (
                Path(weights) if weights else Path(torch.hub.get_dir()) / "checkpoints/loftr_outdoor.ckpt"
            )
            if not self.weights_path.is_file():
                raise FileNotFoundError(f"Frozen outdoor weights required: {self.weights_path}")
            model = LoFTR(pretrained=None)
            payload = torch.load(self.weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(payload["state_dict"])
            self.kornia_version = kornia.__version__
        else:
            self.kornia_version = "injected_test_model"
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.synchronize()
        self.load_s = perf_counter() - started
        self.last_diagnostics = {}
        self.last_points = None

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def __call__(
        self, image0, image1, *, ground_mask0=None, ground_mask1=None, ground_erosion_px=3, **kwargs
    ):
        gray0, gray1 = _gray(image0), _gray(image1)
        if gray0.shape != gray1.shape:
            raise ValueError("Image resolutions differ; refusing implicit resizing")
        if (ground_mask0 is None) != (ground_mask1 is None):
            raise ValueError("Both ground masks required; no fallback")
        masks = [prepare_ground_mask(m, gray0.shape, ground_erosion_px) for m in (ground_mask0, ground_mask1)]
        self.last_diagnostics = dict(
            network_raw_matches=0,
            confidence_matches=0,
            background_matches=0,
            loftr_forward_s=0.0,
            loftr_ransac_s=0.0,
            matcher_rejection="",
        )
        self.last_points = None
        if any(not m.any() for m in masks):
            self.last_diagnostics["matcher_rejection"] = "empty_allowed_background"
            return None
        prepared = [network_image(g, self.config.max_side) for g in (gray0, gray1)]
        batch = {
            f"image{k}": self.torch.from_numpy(p[0].copy()).to(self.device, dtype=self.torch.float32)[
                None, None
            ]
            / 255.0
            for k, p in enumerate(prepared)
        }
        self.synchronize()
        start = perf_counter()
        with self.torch.inference_mode():
            output = self.model(batch)
        self.synchronize()
        self.last_diagnostics["loftr_forward_s"] = perf_counter() - start
        points = [output[f"keypoints{k}"].detach().cpu().numpy() for k in (0, 1)]
        confidence = output["confidence"].detach().cpu().numpy()
        self.last_diagnostics["network_raw_matches"] = len(confidence)
        valid = np.isfinite(confidence) & (confidence >= self.config.confidence)
        self.last_diagnostics["confidence_matches"] = int(valid.sum())
        native = [native_points(p, prep[1]) for p, prep in zip(points, prepared)]
        # Reject padded and out-of-image outputs rather than clipping them in.
        for p, prep, np_, mask in zip(points, prepared, native, masks):
            rh, rw = prep[2]
            valid &= (
                np.isfinite(p).all(axis=1) & (p[:, 0] >= 0) & (p[:, 0] < rw) & (p[:, 1] >= 0) & (p[:, 1] < rh)
            )
            valid &= points_in_ground(np_, mask)
        a, b = (p[valid] for p in native)
        self.last_diagnostics["background_matches"] = len(a)
        cv2.setRNGSeed(self.config.seed)
        start = perf_counter()
        motion, selected = fit_correspondences(a, b, gray0.shape)
        self.last_diagnostics["loftr_ransac_s"] = perf_counter() - start
        self.last_points = (a, b, selected)
        if motion is None:
            self.last_diagnostics["matcher_rejection"] = (
                "too_few_background_matches" if len(a) < 20 else "ransac_failed"
            )
        return motion
