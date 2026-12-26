from dataclasses import dataclass
import cv2
import numpy as np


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
    inside = (
        np.isfinite(xy).all(axis=1)
        & (xy[:, 0] >= 0)
        & (xy[:, 0] < w)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < h)
    )
    safe = np.where(inside[:, None], xy, 0.0)
    px = np.clip(np.rint(safe[:, 0]), 0, w - 1).astype(np.int64)
    py = np.clip(np.rint(safe[:, 1]), 0, h - 1).astype(np.int64)
    return inside & (mask[py, px] > 0)
