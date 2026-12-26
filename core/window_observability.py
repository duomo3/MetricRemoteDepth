import numpy as np
from scipy.spatial.transform import Rotation
from dataclasses import replace


def camera_rank(cameras, background, relative_threshold=1e-7):
    p = np.asarray(background["points"], float)
    point_ids = np.asarray(background["point_ids"], int)
    view_ids = np.asarray(background["view_ids"], int)
    pixels = np.asarray(background["pixels"], float)
    active = np.asarray(background["inliers"], bool)
    n = len(cameras)
    blocks = []
    eps = 1e-5
    for point in np.unique(point_ids[active]):
        at = np.flatnonzero(active & (point_ids == point))
        views = view_ids[at]
        if len(at) < 2:
            continue
        x = p[point]
        jx = []
        jc = np.zeros((2 * len(at), 3 * n + 1))
        for k, v in enumerate(views):
            cam = cameras[v]
            q = cam.rotation @ np.diag([1.0, -1.0, -1.0])
            local = (x - cam.centre) @ q
            if local[2] <= 0:
                raise ValueError("invalid_observability_background")
            fx, fy = cam.fx, cam.fy
            z = local[2]
            dp = (
                np.array(
                    [
                        [fx / z, 0, -fx * local[0] / z**2],
                        [0, fy / z, -fy * local[1] / z**2],
                    ]
                )
                @ q.T
            )
            jx.append(dp)
            for axis in range(3):
                delta = np.eye(3)[axis] * eps
                a = replace(
                    cam, rotation=Rotation.from_rotvec(delta).as_matrix() @ cam.rotation
                )
                b = replace(
                    cam,
                    rotation=Rotation.from_rotvec(-delta).as_matrix() @ cam.rotation,
                )
                jc[2 * k : 2 * k + 2, 3 * v + axis] = (
                    a.project([x])[0][0] - b.project([x])[0][0]
                ) / (2 * eps)
            jc[2 * k : 2 * k + 2, -1] = [fx * local[0] / z, fy * local[1] / z]
        jx = np.vstack(jx)
        blocks.append(jc - jx @ np.linalg.lstsq(jx, jc, rcond=1e-10)[0])
    if not blocks:
        raise ValueError("no_background_for_observability")
    j = np.vstack(blocks)
    s = np.linalg.svd(j, compute_uv=False)
    focal = (
        j[:, -1]
        - j[:, :-1] @ np.linalg.lstsq(j[:, :-1], j[:, -1], rcond=relative_threshold)[0]
    )
    strength = float(np.linalg.norm(focal))
    rank = int((s > s[0] * relative_threshold).sum())
    return dict(
        data_only_camera_rank=rank,
        camera_parameter_count=3 * n + 1,
        data_only_camera_full_rank=rank == 3 * n + 1,
        relative_threshold=relative_threshold,
        smallest_to_largest_singular=float(s[-1] / s[0]),
        singular_values=s.tolist(),
        conditional_focal_pixel_information_norm=strength,
        linearized_log_f_sigma_at_one_pixel=1 / strength if strength > 1e-10 else None,
        priors_included=False,
        calibrated_covariance=False,
        local_rank_is_not_global_uniqueness=True,
        rotation_units="radians",
        focal_parameter="log_f",
        image_units="native pixels",
    )
