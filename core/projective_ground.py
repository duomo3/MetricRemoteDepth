import cv2
import numpy as np


def warp_points(points, homography):
    points = np.asarray(points, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, homography).reshape(-1, 2)


def fit_projective(a, b, config):
    if len(a) < 20:
        raise ValueError("too_few_projective_correspondences")
    cv2.setRNGSeed(config.seed)
    h, selected = cv2.findHomography(
        a, b, cv2.RANSAC, config.ransac_px, maxIters=3000, confidence=0.995
    )
    if h is None or selected is None or not np.isfinite(h).all():
        raise ValueError("projective_ransac_failed")
    selected = selected.ravel().astype(bool)
    if selected.sum() < 12:
        raise ValueError("too_few_projective_inliers")
    h, _ = cv2.findHomography(a[selected], b[selected], 0)
    if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-12:
        raise ValueError("degenerate_projective_transform")
    inverse = np.linalg.inv(h)
    residual = np.maximum(
        np.linalg.norm(warp_points(a, h) - b, axis=1),
        np.linalg.norm(warp_points(b, inverse) - a, axis=1),
    )
    selected = np.isfinite(residual) & (residual <= config.ransac_px)
    return h, selected, residual
