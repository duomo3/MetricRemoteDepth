from types import MethodType
import torch


def streaming_coarse(self, a, b, data, mask_c0=None, mask_c1=None):
    if self.training or self.match_type != "dual_softmax" or a.shape[0] != 1:
        raise ValueError("Streaming LoFTR requires eval dual-softmax, batch one")
    if mask_c0 is not None or mask_c1 is not None or "mask0" in data or "mask1" in data:
        raise ValueError(
            "Streaming LoFTR uses image-wide features; filter semantic masks afterwards"
        )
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
        return (
            (y >= border)
            & (y < shape[0] - border)
            & (x >= border)
            & (x < shape[1] - border)
        )

    allowed0, allowed1 = interior(length, data["hw0_c"]), interior(size, data["hw1_c"])
    row_max = torch.empty(length, device=a.device, dtype=a.dtype)
    valid_max = torch.empty_like(row_max)
    row_j = torch.empty(length, device=a.device, dtype=torch.long)
    col_max = torch.full((size,), -torch.inf, device=a.device, dtype=a.dtype)
    for start in range(0, length, self._stream_chunk):
        stop = min(start + self._stream_chunk, length)
        sim = (a[start:stop] @ b.T) / self.temperature
        confidence = torch.exp(sim - row_norm[start:stop, None]) * torch.exp(
            sim - col_norm[None]
        )
        row_max[start:stop] = confidence.max(-1).values
        col_max = torch.maximum(col_max, confidence.max(0).values)
        confidence[:, ~allowed1] = -torch.inf
        value, index = confidence.max(-1)
        valid_max[start:stop], row_j[start:stop] = value, index
    selected = (
        allowed0
        & (valid_max > self.thr)
        & (valid_max == row_max)
        & (valid_max == col_max[row_j])
    )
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
            return tuple(
                torch.cat([out[level] for out in outputs], 0)
                for level in range(len(outputs[0]))
            )

        model.backbone.forward = MethodType(forward, model.backbone)
    return model
