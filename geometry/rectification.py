"""Repair empty OpenCV alpha=1 canvases using only estimated image/GPS geometry.

When the rectified optical axes shift the valid image entirely outside OpenCV's
returned canvas, fit a common virtual intrinsic to both transformed footprints.
No depth labels, physical surface prior, target pixels or recorded pose is used.
"""
import cv2
import numpy as np
from core.nadir_depth import (
    stereo_geometry as original_stereo_geometry,
    opencv_intrinsic,
)
from core import dense_depth as dense_module


def _map_fractions(maps, size):
    w, h = size
    return [
        float(
            (
                (mx >= 0)
                & (my >= 0)
                & (mx < w - 1)
                & (my < h - 1)
                & np.isfinite(mx)
                & np.isfinite(my)
            ).mean()
        )
        for mx, my in maps
    ]


def supported_stereo_geometry(camera, reference, size, background_xyz, config=None):
    geometry = original_stereo_geometry(camera, reference, size, background_xyz, config)
    fractions = _map_fractions(geometry["maps"], size)
    diagnostic = dict(
        adapter="geometry_canvas_fit_v1",
        original_alpha=1.0,
        original_map_valid_fractions=fractions,
        canvas_refit=False,
    )
    # Valid historical G1 canvases are returned without numerical changes.
    if min(fractions) >= 0.01:
        geometry["canvas_diagnostic"] = diagnostic
        return geometry
    w, h = size
    corners = np.array(
        [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], float
    )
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
    focal = float(
        min(
            (w - 1 - 2 * margin) / (hi[0] - lo[0]),
            (h - 1 - 2 * margin) / (hi[1] - lo[1]),
        )
    )
    principal = np.array([(w - 1) / 2, (h - 1) / 2]) - focal * (lo + hi) / 2
    pa = geometry["pa"].copy()
    pb = geometry["pb"].copy()
    scale = focal / pa[0, 0]
    for p in (pa, pb):
        p[0, 0] = p[1, 1] = focal
        p[:2, 2] = principal
        p[:2, 3] *= scale
    maps = [
        cv2.initUndistortRectifyMap(
            opencv_intrinsic(cam, size), None, r, p[:, :3], size, cv2.CV_32FC1
        )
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
        disparity_bounds=np.sort(
            baseline_focal / np.array([geometry["near"], geometry["far"]])
        ),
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


def pair_depth_dense_adapted(
    matcher, target_gray, reference_gray, camera, reference, background_xyz
):
    original = dense_module.stereo_geometry
    captured = {}

    def geometry_hook(*args, **kwargs):
        value = supported_stereo_geometry(*args, **kwargs)
        captured.update(value["canvas_diagnostic"])
        return value

    dense_module.stereo_geometry = geometry_hook
    try:
        depth, confidence, diagnostic = dense_module.pair_depth_dense(
            matcher, target_gray, reference_gray, camera, reference, background_xyz
        )
        diagnostic["rectification_canvas"] = captured
        return depth, confidence, diagnostic
    finally:
        dense_module.stereo_geometry = original
