import cv2
import numpy as np
import torch.nn.functional as F


def hybrid_similarity(raw, warped, ncc, pool):
    """0.60 ZNCC + 0.25 signed Census agreement + 0.15 gradient cosine.

    Census uses the eight neighbours of a 3x3 neighbourhood; scores are pooled
    over the same stereo window. All three terms lie in [-1,1]. Border support
    is handled by the caller. This computes image evidence, never depth priors.
    """

    def neighbours(v):
        p = F.pad(v[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        h, w = v.shape
        return [
            p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            for dy, dx in [
                (-1, -1),
                (-1, 0),
                (-1, 1),
                (0, -1),
                (0, 1),
                (1, -1),
                (1, 0),
                (1, 1),
            ]
        ]

    an = neighbours(raw)
    bn = neighbours(warped)
    agreement = sum(((a > raw) == (b > warped)).float() for a, b in zip(an, bn)) / 8
    census = 2 * pool(agreement) - 1
    ax, ay = (an[4] - an[3]) * 0.5, (an[6] - an[1]) * 0.5
    bx, by = (bn[4] - bn[3]) * 0.5, (bn[6] - bn[1]) * 0.5
    dot = pool(ax * bx + ay * by)
    norm = (
        (pool(ax.square() + ay.square()) * pool(bx.square() + by.square()))
        .clamp_min(1e-8)
        .sqrt()
    )
    gradient = (dot / norm).clamp(-1, 1)
    return 0.60 * ncc.clamp(-1, 1) + 0.25 * census + 0.15 * gradient


def guidance_in_rectified_grid(
    flow, certainty, target_camera, reference_camera, geometry, size, min_certainty=0.5
):
    """Map normalized learned image correspondence into rectified disparity.

    Learned flow is interpolated as a SEARCH candidate, not accepted depth.
    Final native-image stereo NCC, uniqueness and bidirectional checks remain.
    """
    from .nadir_depth import opencv_intrinsic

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
    valid = (
        (quality >= min_certainty) & np.isfinite(disparity) & np.isfinite(perpendicular)
    )
    valid &= (
        (mx >= 0)
        & (mx < w - 1)
        & (my >= 0)
        & (my < h - 1)
        & (abs(perpendicular) <= 4.0)
    )
    valid &= (
        (pixels[..., 0] >= 0)
        & (pixels[..., 0] < w - 1)
        & (pixels[..., 1] >= 0)
        & (pixels[..., 1] < h - 1)
    )
    result = np.where(valid, disparity, np.nan).astype("f4")
    return result.T if axis else result
