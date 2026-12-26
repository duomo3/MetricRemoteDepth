from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class ObliqueConfig:
    seed: int = 42
    min_baseline_m: float = 1.5
    max_baseline_m: float = 120.0
    min_tracks: int = 25
    min_inlier_ratio: float = 0.5
    ransac_px: float = 3.0
    fb_px: float = 1.5
    min_parallax_deg: float = 0.5
    max_reprojection_px: float = 3.0
    max_range_m: float = 2000.0
    local_radius_px: float = 1500.0
    local_max_points: int = 150
    plane_threshold_m: float = 0.75
    plane_trials: int = 300
    max_plane_slope_deg: float = 30.0
    min_plane_spread_m: float = 1.0
    max_support_distance_m: float = 50.0

    def __post_init__(self):
        values = asdict(self)
        if any(not np.isfinite(v) for v in values.values()):
            raise ValueError("Nonfinite oblique configuration")
        if (
            self.min_tracks < 4
            or not 0 < self.min_inlier_ratio <= 1
            or not 0 < self.min_parallax_deg < 90
            or not 0 < self.max_plane_slope_deg < 90
            or not 0 < self.min_baseline_m < self.max_baseline_m
            or self.local_max_points < self.min_tracks
            or self.plane_trials < 1
            or any(values[k] <= 0 for k in values if k != "seed")
        ):
            raise ValueError("Invalid oblique configuration")


@dataclass(frozen=True)
class Camera:
    centre: np.ndarray
    rotation: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self):
        if (
            np.shape(self.centre) != (3,)
            or np.shape(self.rotation) != (3, 3)
            or not np.isfinite(self.centre).all()
            or not np.isfinite(self.rotation).all()
            or not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all()
            or min(self.fx, self.fy, self.width, self.height) <= 0
            or not 0 <= self.cx <= self.width
            or not 0 <= self.cy <= self.height
            or not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(self.rotation), 1.0, atol=1e-6)
        ):
            raise ValueError("Invalid calibrated camera")

    def rays(self, pixels):
        xy = np.asarray(pixels, dtype=float).reshape(-1, 2)
        if not np.isfinite(xy).all():
            raise ValueError("Nonfinite ray pixel")
        local = np.column_stack(
            (
                (xy[:, 0] - self.cx) / self.fx,
                -(xy[:, 1] - self.cy) / self.fy,
                -np.ones(len(xy)),
            )
        )
        world = local @ self.rotation.T
        return world / np.linalg.norm(world, axis=1)[:, None]

    def project(self, xyz):
        local = (np.asarray(xyz, float).reshape(-1, 3) - self.centre) @ self.rotation
        depth = -local[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels = np.column_stack(
                (
                    self.cx + self.fx * local[:, 0] / depth,
                    self.cy - self.fy * local[:, 1] / depth,
                )
            )
        return pixels, depth


def triangulate_background(camera0, camera1, pixels0, pixels1, config=None):
    """Closest points on calibrated rays, with cheirality/parallax/reprojection gates."""
    config = config or ObliqueConfig()
    a, b = np.asarray(pixels0, float).reshape(-1, 2), np.asarray(
        pixels1, float
    ).reshape(-1, 2)
    if a.shape != b.shape:
        raise ValueError("Correspondence shape mismatch")
    d0, d1 = camera0.rays(a), camera1.rays(b)
    baseline = camera1.centre - camera0.centre
    cosine = np.clip(np.sum(d0 * d1, axis=1), -1.0, 1.0)
    denom = 1 - cosine**2
    u, v = d0 @ baseline, d1 @ baseline
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = (u - cosine * v) / denom, (cosine * u - v) / denom
        p0 = camera0.centre + t0[:, None] * d0
        p1 = camera1.centre + t1[:, None] * d1
        xyz = (p0 + p1) / 2
    pred0, z0 = camera0.project(xyz)
    pred1, z1 = camera1.project(xyz)
    reprojection = np.maximum(
        np.linalg.norm(pred0 - a, axis=1), np.linalg.norm(pred1 - b, axis=1)
    )
    parallax = np.rad2deg(np.arccos(cosine))
    keep = (
        np.isfinite(xyz).all(axis=1)
        & (z0 > 0)
        & (z1 > 0)
        & (t0 > 0)
        & (t1 > 0)
        & (t0 <= config.max_range_m)
        & (t1 <= config.max_range_m)
        & (parallax >= config.min_parallax_deg)
        & (reprojection <= config.max_reprojection_px)
    )
    return (
        xyz,
        keep,
        dict(
            parallax_deg=parallax,
            reprojection_px=reprojection,
            ray_gap_m=np.linalg.norm(p0 - p1, axis=1),
        ),
    )
