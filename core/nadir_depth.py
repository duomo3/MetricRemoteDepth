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
        [
            [camera.fx * sx, 0, camera.cx * sx - 0.5],
            [0, camera.fy * sy, camera.cy * sy - 0.5],
            [0, 0, 1.0],
        ],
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
        ka,
        None,
        kb,
        None,
        size,
        relative,
        translation,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=1,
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
        return F.grid_sample(
            image, grid[None], align_corners=True, padding_mode="zeros"
        )[0, 0]

    def _one_direction(self, left, right, left_mask, right_mask, bounds):
        cfg = self.config
        full_h, full_w = left.shape[-2:]
        prior = None
        global_gap = None
        for level in range(cfg.pyramid_levels - 1, -1, -1):
            factor = 2**level
            size = (
                max(cfg.patch + 2, full_h // factor),
                max(cfg.patch + 2, full_w // factor),
            )
            a = F.interpolate(left, size=size, mode="bilinear", align_corners=True)
            b = F.interpolate(right, size=size, mode="bilinear", align_corners=True)
            am = F.interpolate(left_mask, size=size, mode="nearest")[0, 0]
            bm = F.interpolate(right_mask, size=size, mode="nearest")
            h, w = size
            sx = (w - 1) / (full_w - 1)
            y, x = torch.meshgrid(
                torch.arange(h, device=self.device, dtype=torch.float32),
                torch.arange(w, device=self.device, dtype=torch.float32),
                indexing="ij",
            )
            pool = lambda image: F.avg_pool2d(
                image[None, None], cfg.patch, 1, cfg.patch // 2
            )[0, 0]
            raw = a[0, 0]
            mean = pool(raw)
            variance = (pool(raw.square()) - mean.square()).clamp_min(0)
            patch_valid = (pool(am) > 0.999) & (variance >= cfg.min_std**2)
            if prior is None:
                lo, hi = np.floor(bounds[0] * sx) - 1, np.ceil(bounds[1] * sx) + 1
                if hi - lo > 512:
                    raise ValueError(
                        "Coarse disparity search too wide; add pyramid levels"
                    )
                options = torch.arange(
                    lo, hi + 1, device=self.device, dtype=torch.float32
                )
                candidates = [torch.full_like(x, float(d)) for d in options]
            else:
                previous_w = prior.shape[-1]
                centre = F.interpolate(
                    prior[None, None], size=size, mode="bilinear", align_corners=True
                )[0, 0]
                centre *= (w - 1) / (previous_w - 1)
                # Evaluate a true integer-disparity lattice before subpixel
                # fitting, avoiding interpolation bias accumulated by pyramids.
                centre = centre.round()
                options = torch.arange(
                    -cfg.refine_radius, cfg.refine_radius + 1, device=self.device
                )
                candidates = [centre + int(d) for d in options]
            scores = []
            for candidate in candidates:
                warped = self._sample(b, x - candidate, y)
                ref_valid = self._sample(bm, x - candidate, y)
                mv = pool(warped)
                vv = (pool(warped.square()) - mv.square()).clamp_min(0)
                covariance = pool(raw * warped) - mean * mv
                ncc = covariance / (variance * vv).clamp_min(1e-8).sqrt()
                valid = (
                    patch_valid & (pool(ref_valid) > 0.999) & (vv >= cfg.min_std**2)
                )
                valid &= (candidate >= bounds[0] * sx) & (candidate <= bounds[1] * sx)
                scores.append(
                    torch.where(valid, ncc.clamp(-1, 1), -torch.ones_like(ncc) * 2)
                )
            volume = torch.stack(scores)
            best, index = volume.max(0)
            ids = torch.arange(len(candidates), device=self.device)[:, None, None]
            second = volume.masked_fill((ids - index).abs() <= 2, -2).max(0).values
            gap = best - second
            if prior is None:
                global_gap = gap
            else:
                global_gap = F.interpolate(
                    global_gap[None, None], size=size, mode="nearest"
                )[0, 0]
            prior = torch.stack(candidates).gather(0, index[None])[0]
            if level == 0:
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
                subpixel = (
                    (index > 0)
                    & (index < len(candidates) - 1)
                    & (denominator < -1e-6)
                    & (best < 0.99999)
                )
                prior = prior + torch.where(subpixel, offset.clamp(-0.75, 0.75), 0)
                valid = (
                    (best >= cfg.min_ncc)
                    & (global_gap >= cfg.uniqueness_gap)
                    & patch_valid
                )
                prior = torch.where(valid, prior, float("nan"))
                return prior, best, valid

    @torch.inference_mode()
    def match(self, left, right, left_valid, right_valid, bounds):
        image = lambda value: torch.as_tensor(
            np.ascontiguousarray(value), device=self.device, dtype=torch.float32
        )[None, None]
        a, b, am, bm = map(image, [left, right, left_valid, right_valid])
        d, score, valid = self._one_direction(a, b, am, bm, bounds)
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
        back = self._sample(torch.nan_to_num(reverse, nan=0)[None, None], x - finite, y)
        supported = (
            self._sample(reverse_valid.float()[None, None], x - finite, y) > 0.999
        )
        lr = (finite + back).abs()
        valid &= supported & (lr <= self.config.max_lr_px)
        return [
            x.cpu().numpy()
            for x in [torch.where(valid, d, float("nan")), score, valid, lr]
        ]
