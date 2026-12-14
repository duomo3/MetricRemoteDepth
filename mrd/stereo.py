"""Independent image/GPS-camera stereo depth branch; no terrain/GT completion.

Camera inputs here are the current upstream solve, never measured calibration.
Depth is optical-axis distance in metres, not local U or radial range.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DepthConfig:
    patch: int = 9
    min_std: float = 3.0
    min_ncc: float = 0.85
    uniqueness_gap: float = 0.015
    max_lr_px: float = 1.0
    pyramid_levels: int = 4
    refine_radius: int = 4
    depth_lower_factor: float = 0.5
    depth_upper_factor: float = 1.5
    consistency_absolute_m: float = 0.75
    consistency_relative: float = 0.01

    def __post_init__(self):
        if (
            self.patch < 3
            or self.patch % 2 != 1
            or self.min_std <= 0
            or not 0 < self.min_ncc < 1
            or not 0 < self.uniqueness_gap < 1
            or self.max_lr_px <= 0
            or self.pyramid_levels < 1
            or self.refine_radius < 3
            or not 0 < self.depth_lower_factor < 1 < self.depth_upper_factor
            or self.consistency_absolute_m <= 0
            or self.consistency_relative <= 0
        ):
            raise ValueError("Invalid stereo depth configuration")


def opencv_intrinsic(camera, size):
    """Native edge-origin camera -> resized OpenCV pixel centres."""
    w, h = size
    sx = w / camera.width
    sy = h / camera.height
    return np.array(
        [[camera.fx * sx, 0, camera.cx * sx - 0.5], [0, camera.fy * sy, camera.cy * sy - 0.5], [0, 0, 1.0]],
        float,
    )


def stereo_geometry(camera, reference, size, background_xyz, config=None):
    cfg = config or DepthConfig()
    axis = np.diag([1.0, -1.0, -1.0])
    world_to_a = axis @ camera.rotation.T
    world_to_b = axis @ reference.rotation.T
    relative = world_to_b @ world_to_a.T
    translation = world_to_b @ (camera.centre - reference.centre)
    if np.linalg.norm(translation) < 1e-6:
        raise ValueError("Zero stereo baseline")
    ka, kb = opencv_intrinsic(camera, size), opencv_intrinsic(reference, size)
    ra, rb, pa, pb, q, _, _ = cv2.stereoRectify(
        ka, None, kb, None, size, relative, translation, flags=cv2.CALIB_ZERO_DISPARITY, alpha=1
    )
    disparity_axis = int(abs(pb[1, 3]) > abs(pb[0, 3]))
    baseline_focal = -pb[disparity_axis, 3]
    if abs(baseline_focal) < 1e-6:
        raise ValueError("Degenerate rectified baseline")
    z = ((np.asarray(background_xyz) - camera.centre) @ world_to_a.T @ ra.T)[:, 2]
    z = z[np.isfinite(z) & (z > 0)]
    if len(z) < 10:
        raise ValueError("Too few image-derived depths for search bounds")
    near = max(0.1, float(np.percentile(z, 1)) * cfg.depth_lower_factor)
    far = float(np.percentile(z, 99)) * cfg.depth_upper_factor
    if not near < far:
        raise ValueError("Invalid image-derived depth bounds")
    bounds = np.sort(baseline_focal / np.array([near, far]))
    maps = [
        cv2.initUndistortRectifyMap(k, None, r, p[:, :3], size, cv2.CV_32FC1)
        for k, r, p in [(ka, ra, pa), (kb, rb, pb)]
    ]
    return dict(
        ra=ra,
        rb=rb,
        pa=pa,
        pb=pb,
        maps=maps,
        axis=disparity_axis,
        disparity_bounds=bounds,
        near=near,
        far=far,
        baseline_focal=baseline_focal,
    )


class DenseStereo:
    """Coarse-to-fine rectified ZNCC matching on Torch CPU/CUDA."""

    def __init__(self, device="cuda", config=None):
        self.device = torch.device(device)
        self.config = config or DepthConfig()
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

    def _sample(self, image, x, y):
        h, w = image.shape[-2:]
        grid = torch.stack((2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1), -1)
        return F.grid_sample(image, grid[None], align_corners=True, padding_mode="zeros")[0, 0]


def _map_fractions(maps, size):
    w, h = size
    return [
        float(
            ((mx >= 0) & (my >= 0) & (mx < w - 1) & (my < h - 1) & np.isfinite(mx) & np.isfinite(my)).mean()
        )
        for mx, my in maps
    ]


def supported_stereo_geometry(camera, reference, size, background_xyz, config=None):
    geometry = stereo_geometry(camera, reference, size, background_xyz, config)
    fractions = _map_fractions(geometry["maps"], size)
    diagnostic = dict(
        adapter="geometry_canvas_fit_v1",
        original_alpha=1.0,
        original_map_valid_fractions=fractions,
        canvas_refit=False,
    )
    # Retain the original canvas when both images have sufficient support.
    if min(fractions) >= 0.01:
        geometry["canvas_diagnostic"] = diagnostic
        return geometry
    w, h = size
    corners = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], float)
    footprints = []
    for cam, r in [(camera, geometry["ra"]), (reference, geometry["rb"])]:
        k = opencv_intrinsic(cam, size)
        rays = np.c_[corners, np.ones(4)] @ np.linalg.inv(k).T @ r.T
        if not np.isfinite(rays).all() or np.any(rays[:, 2] <= 1e-8):
            raise ValueError("rectification_footprint_crosses_virtual_horizon")
        footprints.append(rays[:, :2] / rays[:, 2:3])
    points = np.concatenate(footprints)
    lo = points.min(0)
    hi = points.max(0)
    if np.any(hi - lo < 1e-12):
        raise ValueError("degenerate_rectification_footprint")
    margin = 2.0
    focal = float(min((w - 1 - 2 * margin) / (hi[0] - lo[0]), (h - 1 - 2 * margin) / (hi[1] - lo[1])))
    principal = np.array([(w - 1) / 2, (h - 1) / 2]) - focal * (lo + hi) / 2
    pa = geometry["pa"].copy()
    pb = geometry["pb"].copy()
    scale = focal / pa[0, 0]
    for p in (pa, pb):
        p[0, 0] = p[1, 1] = focal
        p[:2, 2] = principal
        p[:2, 3] *= scale
    maps = [
        cv2.initUndistortRectifyMap(opencv_intrinsic(cam, size), None, r, p[:, :3], size, cv2.CV_32FC1)
        for cam, r, p in [(camera, geometry["ra"], pa), (reference, geometry["rb"], pb)]
    ]
    new_fractions = _map_fractions(maps, size)
    if min(new_fractions) <= min(fractions):
        raise ValueError("rectification_canvas_refit_not_supported")
    baseline_focal = -pb[geometry["axis"], 3]
    geometry.update(
        pa=pa,
        pb=pb,
        maps=maps,
        baseline_focal=baseline_focal,
        disparity_bounds=np.sort(baseline_focal / np.array([geometry["near"], geometry["far"]])),
    )
    diagnostic.update(
        canvas_refit=True,
        map_valid_fractions=new_fractions,
        focal_px=focal,
        principal_point=principal.tolist(),
        selection="fit union of positive-depth transformed image corners; only when original map support <1 percent",
    )
    geometry["canvas_diagnostic"] = diagnostic
    return geometry


def guidance_in_rectified_grid(
    flow, certainty, target_camera, reference_camera, geometry, size, min_certainty=0.5
):
    """Map normalized learned image correspondence into rectified disparity.

    Learned flow is interpolated as a SEARCH candidate, not accepted depth.
    Final native-image stereo NCC, uniqueness and bidirectional checks remain.
    """

    w, h = size
    fh, fw = certainty.shape
    if flow.shape != (fh, fw, 2):
        raise ValueError("Expected HxWx2 reference coordinates")
    mx, my = geometry["maps"][0]
    # align_corners=False centre convention of official dense-match grids.
    gx = (mx + 0.5) * fw / w - 0.5
    gy = (my + 0.5) * fh / h - 0.5
    coords = cv2.remap(flow.astype("f4"), gx, gy, cv2.INTER_LINEAR, borderValue=2)
    quality = cv2.remap(certainty.astype("f4"), gx, gy, cv2.INTER_LINEAR, borderValue=0)
    pixels = np.empty_like(coords)
    pixels[..., 0] = (coords[..., 0] + 1) * w * 0.5 - 0.5
    pixels[..., 1] = (coords[..., 1] + 1) * h * 0.5 - 0.5
    rect = cv2.undistortPoints(
        pixels.reshape(-1, 1, 2),
        opencv_intrinsic(reference_camera, size),
        None,
        R=geometry["rb"],
        P=geometry["pb"],
    ).reshape(h, w, 2)
    y, x = np.indices((h, w), dtype="f4")
    axis = geometry["axis"]
    disparity = (x - rect[..., 0]) if axis == 0 else (y - rect[..., 1])
    perpendicular = (rect[..., 1] - y) if axis == 0 else (rect[..., 0] - x)
    valid = (quality >= min_certainty) & np.isfinite(disparity) & np.isfinite(perpendicular)
    valid &= (mx >= 0) & (mx < w - 1) & (my >= 0) & (my < h - 1) & (abs(perpendicular) <= 4.0)
    valid &= (
        (pixels[..., 0] >= 0) & (pixels[..., 0] < w - 1) & (pixels[..., 1] >= 0) & (pixels[..., 1] < h - 1)
    )
    result = np.where(valid, disparity, np.nan).astype("f4")
    return result.T if axis else result


@dataclass(frozen=True)
class DenseDepthConfig(DepthConfig):
    min_std: float = 3.0
    min_ncc: float = 0.85
    stripe_rows: int = 192
    epipolar_band_px: float = 0.0
    hypotheses: int = 2

    def __post_init__(self):
        super().__post_init__()
        if self.stripe_rows < 16 or not 0 <= self.epipolar_band_px <= 2 or self.hypotheses != 2:
            raise ValueError("Invalid dense-depth configuration")


class BeamStereo(DenseStereo):
    """Search two disparity modes in stripes with full patch support."""

    def __init__(self, device="cuda", config=None):
        super().__init__(device, config or DenseDepthConfig())

    def _one_direction(self, left, right, left_mask, right_mask, bounds):
        cfg = self.config
        full_h, full_w = left.shape[-2:]
        prior = None
        for level in range(cfg.pyramid_levels - 1, -1, -1):
            size = (max(cfg.patch + 2, full_h // 2**level), max(cfg.patch + 2, full_w // 2**level))
            h, w = size
            sx = (w - 1) / (full_w - 1)
            a = F.interpolate(left, size=size, mode="bilinear", align_corners=True)
            b = F.interpolate(right, size=size, mode="bilinear", align_corners=True)
            am = F.interpolate(left_mask, size=size, mode="nearest")[0, 0]
            bm = F.interpolate(right_mask, size=size, mode="nearest")
            centres = None
            if prior is not None:
                centres = F.interpolate(prior[None], size=size, mode="bilinear", align_corners=True)[0]
                centres = (centres * ((w - 1) / (prior.shape[-1] - 1))).round()
                if getattr(self, "_active_guidance", None) is not None:
                    guidance = torch.as_tensor(
                        np.ascontiguousarray(self._active_guidance), device=self.device
                    )[None, None]
                    supported = torch.isfinite(guidance).float()
                    scaled = (
                        F.interpolate(
                            torch.nan_to_num(guidance), size=size, mode="bilinear", align_corners=True
                        )[0, 0]
                        * sx
                    )
                    supported = (
                        F.interpolate(supported, size=size, mode="bilinear", align_corners=True)[0, 0] > 0.999
                    )
                    # Duplicate the primary centre where learned evidence is absent.
                    extra = torch.where(supported, scaled.round(), centres[0])
                    centres = torch.cat([centres, extra[None]])
            else:
                lo, hi = np.floor(bounds[0] * sx) - 1, np.ceil(bounds[1] * sx) + 1
                if hi - lo > 512:
                    raise ValueError("Coarse search too wide; increase pyramid levels")
            next_prior = torch.empty((cfg.hypotheses, h, w), device=self.device)
            best_image = torch.empty((h, w), device=self.device)
            valid_image = torch.empty((h, w), device=self.device, dtype=torch.bool)
            flags = torch.zeros((h, w), device=self.device, dtype=torch.uint8)
            perpendicular = torch.zeros((h, w), device=self.device)
            radius = cfg.patch // 2
            for start in range(0, h, cfg.stripe_rows):
                halo = radius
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
                    candidates = [torch.full_like(x, float(d)) for d in range(int(lo), int(hi) + 1)]
                    beam_width = len(candidates)
                else:
                    candidates = [
                        centres[k, top:bottom] + offset
                        for k in range(len(centres))
                        for offset in range(-cfg.refine_radius, cfg.refine_radius + 1)
                    ]
                    beam_width = 2 * cfg.refine_radius + 1
                scores = []
                perpendicular_options = []
                band = (
                    [0.0]
                    if level
                    else np.arange(-cfg.epipolar_band_px, cfg.epipolar_band_px + 0.01, 0.5).tolist()
                )
                for candidate in candidates:
                    best_band = torch.full_like(x, -2.0)
                    best_offset = torch.zeros_like(x)
                    for offset_y in band:
                        warped = self._sample(b, x - candidate, y + offset_y)
                        reference_mask = self._sample(bm, x - candidate, y + offset_y)
                        mv = pool(warped)
                        vv = (pool(warped.square()) - mv.square()).clamp_min(0)
                        ncc = (pool(raw * warped) - mean * mv) / (variance * vv).clamp_min(1e-8).sqrt()
                        usable = inside & textured & (pool(reference_mask) > 0.999) & (vv >= cfg.min_std**2)
                        usable &= (candidate >= bounds[0] * sx) & (candidate <= bounds[1] * sx)
                        rank = ncc.clamp(-1, 1)
                        value = torch.where(usable, rank, -torch.ones_like(ncc) * 2)
                        better = value > best_band
                        best_band = torch.where(better, value, best_band)
                        best_offset = torch.where(better, offset_y, best_offset)
                    scores.append(best_band[crop])
                    perpendicular_options.append(best_offset[crop])
                volume = torch.stack(scores)
                hypotheses = torch.stack([v[crop] for v in candidates])
                best, index = volume.max(0)
                disparity = hypotheses.gather(0, index[None])[0]
                best_ncc = best
                # Exclude by disparity, not candidate index: beams can converge.
                competitors = volume.masked_fill((hypotheses - disparity[None]).abs() <= 2.0, -2)
                second, second_index = competitors.max(0)
                alternative = hypotheses.gather(0, second_index[None])[0]
                alternative = torch.where(second > -1.5, alternative, disparity)
                next_prior[0, start:end] = disparity
                next_prior[1, start:end] = alternative
                if level == 0:
                    perpendicular[start:end] = torch.stack(perpendicular_options).gather(0, index[None])[0]
                    below = (index - 1).clamp(0, len(candidates) - 1)
                    above = (index + 1).clamp(0, len(candidates) - 1)
                    l = volume.gather(0, below[None])[0]
                    r = volume.gather(0, above[None])[0]
                    denominator = l - 2 * best + r
                    offset = (
                        0.5
                        * (l - r)
                        / torch.where(denominator.abs() > 1e-6, denominator, torch.ones_like(denominator))
                    )
                    within = (index % beam_width > 0) & (index % beam_width < beam_width - 1)
                    subpixel = within & (denominator < -1e-6) & (best < 0.99999)
                    disparity = disparity + torch.where(subpixel, offset.clamp(-0.75, 0.75), 0)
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
                del volume, hypotheses, competitors, scores, candidates, perpendicular_options
            prior = next_prior
        self._direction_flags = flags
        self._direction_offset = perpendicular
        return torch.where(valid_image, prior[0], float("nan")), best_image, valid_image

    @torch.inference_mode()
    def match(self, left, right, left_valid, right_valid, bounds):
        image = lambda v: torch.as_tensor(np.ascontiguousarray(v), device=self.device, dtype=torch.float32)[
            None, None
        ]
        a, b, am, bm = map(image, [left, right, left_valid, right_valid])
        self._active_guidance = getattr(self, "guidance_forward", None)
        d, score, valid = self._one_direction(a, b, am, bm, bounds)
        flags = self._direction_flags
        offset = self._direction_offset
        self._active_guidance = getattr(self, "guidance_reverse", None)
        reverse, _, reverse_valid = self._one_direction(b, a, bm, am, [-bounds[1], -bounds[0]])
        h, w = left.shape
        y, x = torch.meshgrid(
            torch.arange(h, device=self.device, dtype=torch.float32),
            torch.arange(w, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        finite = torch.nan_to_num(d, nan=0)
        back = self._sample(torch.nan_to_num(reverse, nan=0)[None, None], x - finite, y + offset)
        back_offset = self._sample(self._direction_offset[None, None], x - finite, y + offset)
        supported = self._sample(reverse_valid.float()[None, None], x - finite, y + offset) > 0.999
        lr = ((finite + back).square() + (offset + back_offset).square()).sqrt()
        consistent = supported & (lr <= self.config.max_lr_px)
        flags = flags | ((~consistent).to(torch.uint8) * 16)
        valid &= consistent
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
        return [v.cpu().numpy() for v in [torch.where(valid, d, float("nan")), score, valid, lr]]


def pair_depth_dense(matcher, target_gray, reference_gray, camera, reference, background_xyz):
    """Inverse mapping avoids forward rounded-raster holes; no depth completion."""
    h, w = target_gray.shape
    geometry = supported_stereo_geometry(camera, reference, (w, h), background_xyz, matcher.config)
    matcher.guidance_forward = None
    matcher.guidance_reverse = None
    if getattr(matcher, "learned_pair", None) is not None:
        learned = matcher.learned_pair
        matcher.guidance_forward = guidance_in_rectified_grid(
            learned["forward_flow"], learned["forward_certainty"], camera, reference, geometry, (w, h)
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
            learned["reverse_flow"], learned["reverse_certainty"], reference, camera, reverse_geometry, (w, h)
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
    supported &= (reference_position >= 0) & (reference_position < (w - 1 if axis == 0 else h - 1))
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


def fuse_consensus(depths, confidences, config=None):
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
        tolerance = np.maximum(cfg.consistency_absolute_m, cfg.consistency_relative * d[i])
        support = valid & valid[i][None] & (abs(d - d[i]) <= tolerance)
        count = support.sum(0)
        better = count > best_count
        winner = np.where(better, i, winner)
        best_count = np.maximum(best_count, count).astype("u1")
    centre = np.take_along_axis(d, winner[None], axis=0)[0]
    members = valid & (
        abs(d - centre) <= np.maximum(cfg.consistency_absolute_m, cfg.consistency_relative * centre)
    )
    available = valid.sum(0)
    accepted = (best_count > available / 2) & (available > 0)
    # Weighted mean within the supported mode, rather than averaging outliers.
    weights = np.where(members, c.clip(0.01, 1), 0)
    result = (np.where(members, d, 0) * weights).sum(0) / weights.sum(0).clip(0.001)
    count = np.where(accepted, members.sum(0), 0).astype("u1")
    score = np.where(accepted, weights.sum(0) / np.maximum(members.sum(0), 1), 0).astype("f4")
    return np.where(accepted, result, np.nan).astype("f4"), score, count
