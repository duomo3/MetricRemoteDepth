"""Original image/GPS epipole-Procrustes rotation seed over available edges.

Only unavailable edges are omitted. All epipole, sign, cheirality and rotation
math is copied verbatim; complete edge sets reproduce the left initializer.
"""
import cv2, numpy as np


def common_rotation_seed(centres, pairs, focal, width=6016, height=4016):
    k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    local_steps = []
    world_steps = []
    norm = np.array(
        [[1 / width, 0, -0.5], [0, 1 / width, -height / (2 * width)], [0, 0, 1.0]]
    )
    for i in range(len(centres) - 1):
        if (i, i + 1) not in pairs:
            continue
        a, b = pairs[i, i + 1]
        ha = np.c_[a, np.ones(len(a))]
        hb = np.c_[b, np.ones(len(b))]
        normals = np.cross(ha @ norm.T, hb @ norm.T)
        length = np.linalg.norm(normals, axis=1)
        normals = normals[length > 1e-12] / length[length > 1e-12, None]
        if len(normals) < 8:
            raise ValueError("insufficient_image_epipole_constraints")
        _, _, vt = np.linalg.svd(normals, full_matrices=False)
        e = vt[-1]
        e = np.linalg.solve(norm, [*e])
        direction = np.linalg.solve(k, e)
        direction /= np.linalg.norm(direction)
        a_norm = np.linalg.solve(k, ha.T)[:2]
        b_norm = np.linalg.solve(k, hb.T)[:2]
        best = None
        for sign in [-1.0, 1.0]:
            candidate = sign * direction
            h = cv2.triangulatePoints(
                np.c_[np.eye(3), np.zeros(3)],
                np.c_[np.eye(3), -candidate],
                a_norm,
                b_norm,
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                xyz = (h[:3] / h[3]).T
            count = int(
                (
                    np.isfinite(xyz).all(1)
                    & (xyz[:, 2] > 0)
                    & ((xyz - candidate)[:, 2] > 0)
                ).sum()
            )
            if best is None or count > best[0]:
                best = (count, candidate)
        step = centres[i + 1] - centres[i]
        local_steps.append(best[1] * np.linalg.norm(step))
        world_steps.append(step)
    if not local_steps:
        raise ValueError("no_verified_adjacent_edges_for_strip_orientation")
    u, _, vt = np.linalg.svd(np.asarray(world_steps).T @ np.asarray(local_steps))
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    return u @ np.diag(sign) @ vt
