from dataclasses import dataclass
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from .nadir_depth import DepthConfig, DenseStereo, stereo_geometry, opencv_intrinsic


@dataclass(frozen=True)
class DenseDepthConfig(DepthConfig):
    min_std: float = 3.0
    min_ncc: float = 0.85
    strong_min_std: float = 3.0
    strong_min_ncc: float = 0.85
    stripe_rows: int = 192
    epipolar_band_px: float = 0.0
    hypotheses: int = 2
    trace_stride: int = 0
    cost: str = "ncc"

    def __post_init__(self):
        super().__post_init__()
        if (
            self.stripe_rows < 16
            or not 0 <= self.epipolar_band_px <= 2
            or self.strong_min_std < self.min_std
            or not self.min_ncc <= self.strong_min_ncc < 1
            or self.hypotheses not in [2, 4, 8]
            or self.trace_stride < 0
            or self.cost not in ["ncc", "ncc-census-gradient"]
        ):
            raise ValueError("Invalid dense-depth configuration")


class BeamStereo(DenseStereo):
    """Retain two disparity basins by default; final uniqueness is recomputed.

    Four/eight basins and sparse search tracing are optional ablation settings.

    Strip halos preserve patch scores, with memory independent of full-frame
    cost-volume size. Weaker evidence requires multiple reference support;
    strong one-reference evidence retains the baseline NCC/texture thresholds.
    """

    def __init__(self, device="cuda", config=None):
        super().__init__(device, config or DenseDepthConfig())

    def _one_direction(self, left, right, left_mask, right_mask, bounds):
        cfg = self.config
        full_h, full_w = left.shape[-2:]
        prior = None
        trace = {}
        if cfg.trace_stride:
            trace_y = np.arange(0, full_h, cfg.trace_stride)
            trace_x = np.arange(0, full_w, cfg.trace_stride)
            trace.update(
                grid_y=trace_y, grid_x=trace_x, full_size=np.array([full_h, full_w])
            )
        for level in range(cfg.pyramid_levels - 1, -1, -1):
            size = (
                max(cfg.patch + 2, full_h // 2**level),
                max(cfg.patch + 2, full_w // 2**level),
            )
            h, w = size
            sx = (w - 1) / (full_w - 1)
            a = F.interpolate(left, size=size, mode="bilinear", align_corners=True)
            b = F.interpolate(right, size=size, mode="bilinear", align_corners=True)
            am = F.interpolate(left_mask, size=size, mode="nearest")[0, 0]
            bm = F.interpolate(right_mask, size=size, mode="nearest")
            centres = None
            if prior is not None:
                centres = F.interpolate(
                    prior[None], size=size, mode="bilinear", align_corners=True
                )[0]
                centres = (centres * ((w - 1) / (prior.shape[-1] - 1))).round()
                if getattr(self, "_active_guidance", None) is not None:
                    guidance = torch.as_tensor(
                        np.ascontiguousarray(self._active_guidance), device=self.device
                    )[None, None]
                    supported = torch.isfinite(guidance).float()
                    scaled = (
                        F.interpolate(
                            torch.nan_to_num(guidance),
                            size=size,
                            mode="bilinear",
                            align_corners=True,
                        )[0, 0]
                        * sx
                    )
                    supported = (
                        F.interpolate(
                            supported, size=size, mode="bilinear", align_corners=True
                        )[0, 0]
                        > 0.999
                    )
                    # Duplicate the primary centre where learned evidence is absent.
                    extra = torch.where(supported, scaled.round(), centres[0])
                    centres = torch.cat([centres, extra[None]])
            else:
                lo, hi = np.floor(bounds[0] * sx) - 1, np.ceil(bounds[1] * sx) + 1
                if hi - lo > 512:
                    raise ValueError("Coarse search too wide; increase pyramid levels")
            next_prior = torch.empty((cfg.hypotheses, h, w), device=self.device)
            if cfg.trace_stride:
                yi = np.rint(trace_y * (h - 1) / (full_h - 1)).astype(int)
                xi = np.rint(trace_x * (w - 1) / (full_w - 1)).astype(int)
                prefix = f"l{level}_"
                trace[prefix + "size"] = np.array([h, w])
                trace[prefix + "search_bounds"] = np.array(bounds) * sx
                trace[prefix + "centres"] = (
                    centres[:, yi[:, None], xi[None, :]].cpu().numpy()
                    if centres is not None
                    else np.empty((0, len(yi), len(xi)), "f4")
                )
                for field in [
                    "raw_disparity",
                    "best_ncc",
                    "gap",
                    "std",
                    "inside",
                    "photo_valid",
                    "perpendicular",
                ]:
                    trace[prefix + field] = np.full((len(yi), len(xi)), np.nan, "f4")
            best_image = torch.empty((h, w), device=self.device)
            valid_image = torch.empty((h, w), device=self.device, dtype=torch.bool)
            flags = torch.zeros((h, w), device=self.device, dtype=torch.uint8)
            perpendicular = torch.zeros((h, w), device=self.device)
            strong_image = torch.zeros((h, w), device=self.device, dtype=torch.bool)
            radius = cfg.patch // 2
            for start in range(0, h, cfg.stripe_rows):
                halo = radius + (1 if cfg.cost != "ncc" else 0)
                end = min(h, start + cfg.stripe_rows)
                top = max(0, start - halo)
                bottom = min(h, end + halo)
                crop = slice(start - top, end - top)
                y, x = torch.meshgrid(
                    torch.arange(top, bottom, device=self.device, dtype=torch.float32),
                    torch.arange(w, device=self.device, dtype=torch.float32),
                    indexing="ij",
                )
                pool = lambda v: F.avg_pool2d(v[None, None], cfg.patch, 1, radius)[0, 0]
                raw = a[0, 0, top:bottom]
                mean = pool(raw)
                variance = (pool(raw.square()) - mean.square()).clamp_min(0)
                inside = pool(am[top:bottom]) > 0.999
                textured = variance >= cfg.min_std**2
                if centres is None:
                    candidates = [
                        torch.full_like(x, float(d))
                        for d in range(int(lo), int(hi) + 1)
                    ]
                    beam_width = len(candidates)
                else:
                    candidates = [
                        centres[k, top:bottom] + offset
                        for k in range(len(centres))
                        for offset in range(-cfg.refine_radius, cfg.refine_radius + 1)
                    ]
                    beam_width = 2 * cfg.refine_radius + 1
                scores = []
                ncc_options = []
                perpendicular_options = []
                strong_options = []
                band = (
                    [0.0]
                    if level
                    else np.arange(
                        -cfg.epipolar_band_px, cfg.epipolar_band_px + 0.01, 0.5
                    ).tolist()
                )
                for candidate in candidates:
                    best_band = torch.full_like(x, -2.0)
                    best_offset = torch.zeros_like(x)
                    best_band_ncc = torch.full_like(x, -2.0)
                    best_strong = torch.zeros_like(x, dtype=torch.bool)
                    for offset_y in band:
                        warped = self._sample(b, x - candidate, y + offset_y)
                        reference_mask = self._sample(bm, x - candidate, y + offset_y)
                        mv = pool(warped)
                        vv = (pool(warped.square()) - mv.square()).clamp_min(0)
                        ncc = (pool(raw * warped) - mean * mv) / (
                            variance * vv
                        ).clamp_min(1e-8).sqrt()
                        usable = (
                            inside
                            & textured
                            & (pool(reference_mask) > 0.999)
                            & (vv >= cfg.min_std**2)
                        )
                        usable &= (candidate >= bounds[0] * sx) & (
                            candidate <= bounds[1] * sx
                        )
                        rank = ncc.clamp(-1, 1)
                        if cfg.cost == "ncc-census-gradient":
                            from .dense_matching_extensions import hybrid_similarity

                            rank = hybrid_similarity(raw, warped, ncc, pool)
                        value = torch.where(usable, rank, -torch.ones_like(ncc) * 2)
                        better = value > best_band
                        best_band = torch.where(better, value, best_band)
                        best_band_ncc = torch.where(
                            better, ncc.clamp(-1, 1), best_band_ncc
                        )
                        best_offset = torch.where(better, offset_y, best_offset)
                        strong = (
                            usable
                            & (variance >= cfg.strong_min_std**2)
                            & (vv >= cfg.strong_min_std**2)
                            & (ncc >= cfg.strong_min_ncc)
                        )
                        best_strong = torch.where(better, strong, best_strong)
                    scores.append(best_band[crop])
                    perpendicular_options.append(best_offset[crop])
                    strong_options.append(best_strong[crop])
                    if cfg.cost != "ncc":
                        ncc_options.append(best_band_ncc[crop])
                volume = torch.stack(scores)
                hypotheses = torch.stack([v[crop] for v in candidates])
                best, index = volume.max(0)
                disparity = hypotheses.gather(0, index[None])[0]
                best_ncc = (
                    best
                    if cfg.cost == "ncc"
                    else torch.stack(ncc_options).gather(0, index[None])[0]
                )
                # Exclude by disparity, not candidate index: beams can converge.
                competitors = volume.masked_fill(
                    (hypotheses - disparity[None]).abs() <= 2.0, -2
                )
                second, second_index = competitors.max(0)
                alternative = hypotheses.gather(0, second_index[None])[0]
                alternative = torch.where(second > -1.5, alternative, disparity)
                next_prior[0, start:end] = disparity
                next_prior[1, start:end] = alternative
                if cfg.hypotheses > 2:
                    remaining = competitors.clone()
                    for beam in range(2, cfg.hypotheses):
                        remaining.masked_fill_(
                            (hypotheses - alternative[None]).abs() <= 2.0, -2
                        )
                        value, choice = remaining.max(0)
                        alternative = hypotheses.gather(0, choice[None])[0]
                        alternative = torch.where(value > -1.5, alternative, disparity)
                        next_prior[beam, start:end] = alternative
                    del remaining
                if level == 0:
                    perpendicular[start:end] = torch.stack(
                        perpendicular_options
                    ).gather(0, index[None])[0]
                    strong_image[start:end] = torch.stack(strong_options).gather(
                        0, index[None]
                    )[0]
                    below = (index - 1).clamp(0, len(candidates) - 1)
                    above = (index + 1).clamp(0, len(candidates) - 1)
                    l = volume.gather(0, below[None])[0]
                    r = volume.gather(0, above[None])[0]
                    denominator = l - 2 * best + r
                    offset = (
                        0.5
                        * (l - r)
                        / torch.where(
                            denominator.abs() > 1e-6,
                            denominator,
                            torch.ones_like(denominator),
                        )
                    )
                    within = (index % beam_width > 0) & (
                        index % beam_width < beam_width - 1
                    )
                    subpixel = within & (denominator < -1e-6) & (best < 0.99999)
                    disparity = disparity + torch.where(
                        subpixel, offset.clamp(-0.75, 0.75), 0
                    )
                    accepted = (
                        inside[crop]
                        & textured[crop]
                        & (best_ncc >= cfg.min_ncc)
                        & (best - second >= cfg.uniqueness_gap)
                    )
                    valid_image[start:end] = accepted
                    flags[start:end] = (
                        (~inside[crop]).to(torch.uint8)
                        | ((~textured[crop]).to(torch.uint8) * 2)
                        | ((best_ncc < cfg.min_ncc).to(torch.uint8) * 4)
                        | ((best - second < cfg.uniqueness_gap).to(torch.uint8) * 8)
                    )
                    next_prior[0, start:end] = disparity
                    best_image[start:end] = best_ncc
                if cfg.trace_stride:
                    rows = np.flatnonzero((yi >= start) & (yi < end))
                    if len(rows):
                        ty = torch.as_tensor(yi[rows] - start, device=self.device)[
                            :, None
                        ]
                        tx = torch.as_tensor(xi, device=self.device)[None, :]
                        values = dict(
                            raw_disparity=disparity,
                            best_ncc=best_ncc,
                            gap=best - second,
                            std=variance[crop].sqrt(),
                            inside=inside[crop],
                            photo_valid=valid_image[start:end]
                            if level == 0
                            else (best >= cfg.min_ncc),
                            perpendicular=perpendicular[start:end],
                        )
                        for field, value in values.items():
                            trace[prefix + field][rows] = value[ty, tx].cpu().numpy()
                del (
                    volume,
                    hypotheses,
                    competitors,
                    scores,
                    candidates,
                    perpendicular_options,
                    strong_options,
                    ncc_options,
                )
            prior = next_prior
        self._direction_flags = flags
        self._direction_offset = perpendicular
        self._direction_strong = strong_image & valid_image
        if cfg.trace_stride:
            self._direction_trace = trace
            self._direction_raw_disparity = prior[0]
        return torch.where(valid_image, prior[0], float("nan")), best_image, valid_image

    @torch.inference_mode()
    def match(self, left, right, left_valid, right_valid, bounds):
        image = lambda v: torch.as_tensor(
            np.ascontiguousarray(v), device=self.device, dtype=torch.float32
        )[None, None]
        a, b, am, bm = map(image, [left, right, left_valid, right_valid])
        self._active_guidance = getattr(self, "guidance_forward", None)
        d, score, valid = self._one_direction(a, b, am, bm, bounds)
        flags = self._direction_flags
        offset = self._direction_offset
        strong = self._direction_strong
        trace = self._direction_trace if self.config.trace_stride else None
        self._active_guidance = getattr(self, "guidance_reverse", None)
        reverse, _, reverse_valid = self._one_direction(
            b, a, bm, am, [-bounds[1], -bounds[0]]
        )
        h, w = left.shape
        y, x = torch.meshgrid(
            torch.arange(h, device=self.device, dtype=torch.float32),
            torch.arange(w, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        finite = torch.nan_to_num(d, nan=0)
        back = self._sample(
            torch.nan_to_num(reverse, nan=0)[None, None], x - finite, y + offset
        )
        back_offset = self._sample(
            self._direction_offset[None, None], x - finite, y + offset
        )
        supported = (
            self._sample(reverse_valid.float()[None, None], x - finite, y + offset)
            > 0.999
        )
        lr = ((finite + back).square() + (offset + back_offset).square()).sqrt()
        consistent = supported & (lr <= self.config.max_lr_px)
        flags = flags | ((~consistent).to(torch.uint8) * 16)
        valid &= consistent
        reverse_strong = (
            self._sample(
                self._direction_strong.float()[None, None], x - finite, y + offset
            )
            > 0.999
        )
        self.last_strong_mask = (strong & reverse_strong & valid).cpu().numpy()
        self.last_match_diagnostics = {
            name: int(((flags & bit) != 0).sum().item())
            for name, bit in [
                ("outside_rectified_image", 1),
                ("low_texture", 2),
                ("low_NCC", 4),
                ("ambiguous", 8),
                ("LR_inconsistent", 16),
            ]
        }
        self.last_match_diagnostics["accepted"] = int(valid.sum().item())
        self.last_match_diagnostics["perpendicular_nonzero_fraction"] = (
            float((offset[valid] != 0).float().mean().item()) if valid.any() else None
        )
        if trace is not None:
            ty = torch.as_tensor(trace["grid_y"], device=self.device)[:, None]
            tx = torch.as_tensor(trace["grid_x"], device=self.device)[None, :]
            reverse_raw = self._sample(
                self._direction_raw_disparity[None, None], x - finite, y + offset
            )
            for name, value in dict(
                match_valid=valid,
                lr_error=lr,
                reverse_supported=supported,
                reverse_raw_at_forward=reverse_raw,
                forward_masked_disparity=d,
            ).items():
                trace[name] = value[ty, tx].cpu().numpy()
            self.last_trace = trace
        return [
            v.cpu().numpy()
            for v in [torch.where(valid, d, float("nan")), score, valid, lr]
        ]


def pair_depth_dense(
    matcher, target_gray, reference_gray, camera, reference, background_xyz
):
    """Inverse mapping avoids forward rounded-raster holes; no depth completion."""
    h, w = target_gray.shape
    geometry = stereo_geometry(
        camera, reference, (w, h), background_xyz, matcher.config
    )
    matcher.guidance_forward = None
    matcher.guidance_reverse = None
    if getattr(matcher, "learned_pair", None) is not None:
        from .dense_matching_extensions import guidance_in_rectified_grid

        learned = matcher.learned_pair
        matcher.guidance_forward = guidance_in_rectified_grid(
            learned["forward_flow"],
            learned["forward_certainty"],
            camera,
            reference,
            geometry,
            (w, h),
        )
        reverse_geometry = dict(
            geometry,
            maps=geometry["maps"][::-1],
            ra=geometry["rb"],
            rb=geometry["ra"],
            pa=geometry["pb"],
            pb=geometry["pa"],
        )
        matcher.guidance_reverse = guidance_in_rectified_grid(
            learned["reverse_flow"],
            learned["reverse_certainty"],
            reference,
            camera,
            reverse_geometry,
            (w, h),
        )
    rectified = []
    masks = []
    for gray, (mx, my) in zip([target_gray, reference_gray], geometry["maps"]):
        rectified.append(cv2.remap(gray, mx, my, cv2.INTER_LINEAR))
        masks.append(((mx >= 0) & (my >= 0) & (mx < w - 1) & (my < h - 1)).astype("f4"))
    if geometry["axis"] == 1:
        rectified = [v.T for v in rectified]
        masks = [v.T for v in masks]
    d, ncc, valid, lr = matcher.match(*rectified, *masks, geometry["disparity_bounds"])
    if geometry["axis"] == 1:
        d, ncc, valid, lr = [v.T for v in [d, ncc, valid, lr]]
    # The target pixel centre is mapped to rectified coordinates. Sample only
    # verified disparity, then reconstruct the ray at that exact target pixel.
    y, x = np.indices((h, w), dtype="f4")
    pixels = np.stack([x, y], -1).reshape(-1, 1, 2)
    k = opencv_intrinsic(camera, (w, h))
    p = geometry["pa"]
    rect = cv2.undistortPoints(pixels, k, None, R=geometry["ra"], P=p).reshape(h, w, 2)
    rx, ry = np.ascontiguousarray(rect[..., 0]), np.ascontiguousarray(rect[..., 1])
    disparity = cv2.remap(np.nan_to_num(d), rx, ry, cv2.INTER_NEAREST)
    supported = cv2.remap(valid.astype("u1"), rx, ry, cv2.INTER_NEAREST).astype(bool)
    score = cv2.remap(ncc, rx, ry, cv2.INTER_NEAREST)
    axis = geometry["axis"]
    reference_position = (rx if axis == 0 else ry) - disparity
    supported &= (rx >= 0) & (ry >= 0) & (rx < w - 1) & (ry < h - 1)
    supported &= (reference_position >= 0) & (
        reference_position < (w - 1 if axis == 0 else h - 1)
    )
    supported &= np.isfinite(disparity) & (np.abs(disparity) > 1e-6)
    z = geometry["baseline_focal"] / np.where(supported, disparity, 1.0)
    original_z = z * (
        (rx - p[0, 2]) / p[0, 0] * geometry["ra"][0, 2]
        + (ry - p[1, 2]) / p[1, 1] * geometry["ra"][1, 2]
        + geometry["ra"][2, 2]
    )
    supported &= np.isfinite(original_z) & (original_z > 0)
    depth = np.where(supported, original_z, np.nan).astype("f4")
    confidence = np.where(supported, score, 0).astype("f4")
    matcher.last_pair_strong_mask = supported & cv2.remap(
        matcher.last_strong_mask.astype("u1"), rx, ry, cv2.INTER_NEAREST
    ).astype(bool)
    diag = dict(
        rectification_axis="vertical" if axis else "horizontal",
        pair_valid_pixels=int(supported.sum()),
        disparity_bounds_px=geometry["disparity_bounds"].tolist(),
        mapping="inverse rectification with nearest verified disparity; no hole filling",
        matcher_checks=getattr(matcher, "last_match_diagnostics", {}),
        learned_guidance_fraction=(
            float(np.isfinite(matcher.guidance_forward).mean())
            if matcher.guidance_forward is not None
            else None
        ),
        median_lr_px=float(np.median(lr[valid])) if valid.any() else None,
    )
    return depth, confidence, diag


def fuse_consensus(depths, confidences, config=None, strong_masks=None):
    """Strict majority depth cluster; tied or inconsistent measurements rejected."""
    cfg = config or DenseDepthConfig()
    if not depths or len(depths) > 6:
        raise ValueError("Expected one to six reference depths")
    d = np.stack(depths)
    c = np.stack(confidences)
    valid = np.isfinite(d) & (d > 0)
    best_count = np.zeros(d.shape[1:], dtype="u1")
    winner = np.zeros(d.shape[1:], dtype="u1")
    for i in range(len(d)):
        tolerance = np.maximum(
            cfg.consistency_absolute_m, cfg.consistency_relative * d[i]
        )
        support = valid & valid[i][None] & (abs(d - d[i]) <= tolerance)
        count = support.sum(0)
        better = count > best_count
        winner = np.where(better, i, winner)
        best_count = np.maximum(best_count, count).astype("u1")
    centre = np.take_along_axis(d, winner[None], axis=0)[0]
    members = valid & (
        abs(d - centre)
        <= np.maximum(cfg.consistency_absolute_m, cfg.consistency_relative * centre)
    )
    available = valid.sum(0)
    accepted = (best_count > available / 2) & (available > 0)
    if strong_masks is not None:
        if len(strong_masks) != len(depths):
            raise ValueError("Strong masks must match references")
        strong = np.stack(strong_masks) & members
        accepted &= strong.any(0) | (members.sum(0) >= 2)
    # Weighted mean within the supported mode, rather than averaging outliers.
    weights = np.where(members, c.clip(0.01, 1), 0)
    result = (np.where(members, d, 0) * weights).sum(0) / weights.sum(0).clip(0.001)
    count = np.where(accepted, members.sum(0), 0).astype("u1")
    score = np.where(
        accepted, weights.sum(0) / np.maximum(members.sum(0), 1), 0
    ).astype("f4")
    return np.where(accepted, result, np.nan).astype("f4"), score, count
