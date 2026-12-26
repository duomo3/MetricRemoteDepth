from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation
from .gps_threeview import skew
from .position_window import camera_list
from .position_window_unregularized import (
    GPSOnlyConfig,
    CameraSolveRejected,
    pair_observations,
    image_gps_initialization,
    _positive_focal,
)
from .target_quality import ray_solution


@dataclass(frozen=True)
class ImageRegularizedConfig:
    focal_start_width_ratios: tuple = (0.35, 0.7, 1.4, 2.8, 5.6)
    initializer_max_nfev: int = 100
    initializer_points_per_pair: int = 120
    max_nfev: int = 180
    focal_log_sigma: float = 0.05
    global_rotation_sigma_deg: float = 2.0
    frame_correction_sigma_deg: float = 0.5
    correction_smooth_sigma_deg: float = 0.2
    rank_relative_threshold: float = 1e-7


def _common_rotation_seed(centres, pairs, focal, width=6016, height=4016):
    k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    local_steps = []
    world_steps = []
    norm = np.array(
        [[1 / width, 0, -0.5], [0, 1 / width, -height / (2 * width)], [0, 0, 1.0]]
    )
    for i in range(len(centres) - 1):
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
    u, _, vt = np.linalg.svd(np.asarray(world_steps).T @ np.asarray(local_steps))
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    return u @ np.diag(sign) @ vt


def initialize_from_images(centres, tracks, config=None):
    """Try common *unknown* rotation seeds; fall back when images reject it."""
    cfg = config or ImageRegularizedConfig()
    centres = np.asarray(centres, float)
    n = len(centres)
    pairs = pair_observations(tracks, cfg.initializer_points_per_pair)
    spans = np.linalg.svd(centres - centres.mean(0), compute_uv=False)
    if spans[0] <= 1e-9 or spans[1] <= spans[0] * 1e-8:
        raise CameraSolveRejected(
            "GPS_centres_collinear_world_rotation_unobservable",
            dict(GPS_centre_singular_values=spans.tolist()),
        )
    if any((i, i + 1) not in pairs for i in range(n - 1)):
        raise ValueError("too_few_initializer_pair_tracks")
    packed = [
        (i, j, np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))])
        for (i, j), (a, b) in pairs.items()
    ]
    trials = []
    eligible = []
    for ratio in cfg.focal_start_width_ratios:
        trial = dict(start_focal_width_ratio=ratio)
        try:
            q0 = _common_rotation_seed(centres, pairs, 6016 * ratio)

            def unpack(x):
                return Rotation.from_rotvec(x[:3]).as_matrix() @ q0, _positive_focal(
                    x[3]
                )

            def residual(x):
                q, f = unpack(x)
                inv = np.array(
                    [[1 / f, 0, -3008 / f], [0, 1 / f, -2008 / f], [0, 0, 1.0]]
                )
                result = []
                for i, j, a, b in packed:
                    matrix = inv.T @ q.T @ skew(centres[i] - centres[j]) @ q @ inv
                    matrix /= max(np.linalg.norm(matrix), 1e-30)
                    lb = a @ matrix.T
                    la = b @ matrix
                    denominator = np.sqrt(
                        np.sum(lb[:, :2] ** 2 + la[:, :2] ** 2, axis=1)
                    )
                    result.append(
                        np.sum(b * lb, axis=1) / np.maximum(denominator, 1e-20)
                    )
                return np.concatenate(result)

            fit = least_squares(
                residual,
                np.r_[np.zeros(3), np.log(6016 * ratio)],
                loss="soft_l1",
                f_scale=1.5,
                x_scale="jac",
                max_nfev=cfg.initializer_max_nfev,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-8,
            )
            q, f = unpack(fit.x)
            cams = camera_list(centres, np.repeat(q[None], n, axis=0), f)
            from .oblique_geometry import triangulate_background

            counts = []
            total = 0
            for i in range(n - 1):
                a, b = pairs[i, i + 1]
                _, keep, _ = triangulate_background(cams[i], cams[i + 1], a, b)
                counts.append(int(keep.sum()))
                total += len(keep)
            error = residual(fit.x)
            singular = np.linalg.svd(fit.jac, compute_uv=False)
            rank = int((singular > singular[0] * cfg.rank_relative_threshold).sum())
            valid = bool(
                rank == 4
                and min(counts) >= 25
                and sum(counts) >= 0.5 * total
                and np.median(abs(error)) <= 1.5
            )
            trial.update(
                status="valid" if valid else "rejected",
                cost=float(fit.cost),
                median_sampson_px=float(np.median(abs(error))),
                positive_geometry_per_edge=counts,
                estimated_focal_px=f,
                rank=rank,
                nfev=int(fit.nfev),
                optimizer_success=bool(fit.success),
            )
            if valid:
                eligible.append((float(fit.cost), q, f))
        except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
            trial.update(status="rejected", reason=str(error))
        trials.append(trial)
    diag = dict(
        anchors_from="current-window image correspondences and GPS only",
        recorded_attitude_used=False,
        numerical_K_supplied=False,
        absolute_down_direction_used=False,
        historical_camera_initializers_read=False,
        common_unknown_rotation_trials=trials,
    )
    if eligible:
        _, q, f = min(eligible, key=lambda t: t[0])
        diag["selected_initializer"] = "image_GPS_common_unknown_rotation"
        return np.repeat(q[None], n, axis=0), f, diag
    r, f, fallback = image_gps_initialization(
        centres,
        tracks,
        config=GPSOnlyConfig(
            focal_start_width_ratios=cfg.focal_start_width_ratios,
            initializer_max_nfev=cfg.initializer_max_nfev,
            initializer_points_per_pair=cfg.initializer_points_per_pair,
        ),
    )
    diag.update(
        selected_initializer="image_GPS_independent_pose_chain", fallback=fallback
    )
    return r, f, diag


def _bundle_adjust_soft(centres, tracks, q0, f0, cfg):
    centres = np.asarray(centres, float)
    n = len(centres)
    anchor = n // 2
    if n < 5 or np.shape(q0) != (n, 3, 3):
        raise ValueError("invalid_image_anchored_window")
    cams = camera_list(centres, q0, f0)
    accepted = []
    xyz = []
    for views, pixels in tracks:
        try:
            x, _ = ray_solution([cams[v] for v in views], pixels)
            errors = [
                np.linalg.norm(cams[v].project([x])[0][0] - p)
                for v, p in zip(views, pixels)
            ]
            if (
                any(cams[v].project([x])[1][0] <= 0 for v in views)
                or max(errors) > 12
                or max(np.linalg.norm(x - centres[views], axis=1)) > 2000
            ):
                continue
            accepted.append((views, pixels))
            xyz.append(x)
        except (ValueError, np.linalg.LinAlgError):
            continue
    if len(xyz) < 25:
        raise ValueError("too_few_initialized_window_tracks")
    indices = [i for i in range(n) if i != anchor]
    offsets = {i: 3 + 3 * j for j, i in enumerate(indices)}
    findex = 3 + 3 * len(indices)
    ncam = findex + 1
    point_ids = np.concatenate(
        [np.full(len(v), i, int) for i, (v, p) in enumerate(accepted)]
    )
    view_ids = np.concatenate([v for v, p in accepted])
    measured = np.concatenate([p for v, p in accepted])
    initial = np.r_[np.zeros(ncam), np.asarray(xyz).ravel()]

    def unpack(x):
        global_rotation = Rotation.from_rotvec(x[:3]).as_matrix()
        corrections = np.repeat(np.eye(3)[None], n, axis=0)
        for i, offset in offsets.items():
            corrections[i] = Rotation.from_rotvec(x[offset : offset + 3]).as_matrix()
        r = global_rotation @ corrections @ q0
        return r, f0 * _positive_focal(x[findex]), x[ncam:].reshape(-1, 3)

    def corrections(x):
        delta = np.repeat(np.eye(3)[None], n, axis=0)
        for i, offset in offsets.items():
            delta[i] = Rotation.from_rotvec(x[offset : offset + 3]).as_matrix()
        return delta

    def project(x):
        r, f, p = unpack(x)
        local = np.einsum("ni,nij->nj", p[point_ids] - centres[view_ids], r[view_ids])
        depth = local[:, 2]
        safe = np.where(abs(depth) > 1e-6, depth, 1e-6)
        predicted = local[:, :2] / safe[:, None] * f + [3008.0, 2008.0]
        return predicted, depth

    def priors(x):
        r, f, p = unpack(x)
        residual = [
            x[:3] / np.deg2rad(cfg.global_rotation_sigma_deg),
            np.array([x[findex] / cfg.focal_log_sigma]),
        ]
        for offset in offsets.values():
            residual.append(
                x[offset : offset + 3] / np.deg2rad(cfg.frame_correction_sigma_deg)
            )
        delta = corrections(x)
        smooth = Rotation.from_matrix(
            delta[1:] @ delta[:-1].transpose(0, 2, 1)
        ).as_rotvec()
        residual.append(smooth.ravel() / np.deg2rad(cfg.correction_smooth_sigma_deg))
        return np.concatenate(residual)

    active = np.ones(len(measured), bool)

    def fun(x):
        return np.r_[(project(x)[0] - measured)[active].ravel(), priors(x)]

    def sparsity():
        use = np.flatnonzero(active)
        prior_count = len(priors(initial))
        s = lil_matrix((2 * len(use) + prior_count, len(initial)), dtype=int)
        for k, obs in enumerate(use):
            columns = [0, 1, 2, findex]
            if view_ids[obs] in offsets:
                columns += list(
                    range(offsets[view_ids[obs]], offsets[view_ids[obs]] + 3)
                )
            columns += list(
                range(ncam + 3 * point_ids[obs], ncam + 3 * point_ids[obs] + 3)
            )
            s[2 * k : 2 * k + 2, columns] = 1
        s[2 * len(use) :, :ncam] = 1
        return s.tocsr()

    fits = []
    x = initial
    for iteration in range(2):
        fit = least_squares(
            fun,
            x,
            jac_sparsity=sparsity(),
            method="trf",
            tr_solver="lsmr",
            x_scale="jac",
            loss="soft_l1",
            f_scale=1.5,
            max_nfev=cfg.max_nfev,
            ftol=1e-5,
            xtol=1e-6,
            gtol=1e-5,
        )
        x = fit.x
        fits.append(
            dict(success=bool(fit.success), nfev=int(fit.nfev), cost=float(fit.cost))
        )
        predicted, depth = project(x)
        error = np.linalg.norm(predicted - measured, axis=1)
        active = np.isfinite(error) & (error <= 3) & (depth > 0)
        for p in range(len(xyz)):
            at = np.flatnonzero((point_ids == p) & active)
            if len(at) < 2:
                active[at] = False
    r, f, p = unpack(x)
    predicted, depth = project(x)
    error = np.linalg.norm(predicted - measured, axis=1)
    cams = camera_list(centres, r, f)
    # Final calibrated epipolar, range, positive depth, parallax and reprojection checks.
    from .epipolar_target import fundamental_matrix
    from .twoframe_gps_only import sampson

    for index in range(len(xyz)):
        at = np.flatnonzero((point_ids == index) & active)
        if len(at) < 2:
            continue
        good = True
        angles = []
        for a, b in combinations(at, 2):
            i, j = view_ids[a], view_ids[b]
            good &= bool(
                sampson(fundamental_matrix(cams[i], cams[j]), measured[a], measured[b])[
                    0
                ]
                <= 1.5
            )
            d0, d1 = cams[i].rays([measured[a]])[0], cams[j].rays([measured[b]])[0]
            angles.append(float(np.degrees(np.arccos(np.clip(d0 @ d1, -1, 1)))))
        good &= (
            max(angles) >= 0.5
            and max(np.linalg.norm(p[index] - centres[view_ids[at]], axis=1)) <= 2000
        )
        if not good:
            active[at] = False
    surviving = np.unique(point_ids[active])
    edge_counts = []
    for i in range(n - 1):
        a = set(point_ids[active & (view_ids == i)])
        b = set(point_ids[active & (view_ids == i + 1)])
        edge_counts.append(len(a & b))
    if len(surviving) < 25 or active.mean() < 0.5 or min(edge_counts) < 25:
        raise ValueError("insufficient_final_window_geometry")
    # A converged regularized fit does not imply data-only observability.
    diagnostics = dict(
        frames=n,
        orientation="independent_with_image_anchors",
        initial_tracks=len(xyz),
        accepted_tracks=len(surviving),
        accepted_observations=int(active.sum()),
        total_observations=len(active),
        edge_inliers=edge_counts,
        estimated_focal_px=float(f),
        initial_image_derived_focal_px=float(f0),
        accepted_reprojection_median_px=float(np.median(error[active])),
        accepted_reprojection_p90_px=float(np.quantile(error[active], 0.9)),
        fits=fits,
        max_frame_residual_rotation_deg=float(
            max([np.linalg.norm(x[o : o + 3]) for o in offsets.values()], default=0)
            * 180
            / np.pi
        ),
        camera_centres_fixed=True,
        priors_are_image_derived=True,
        regularization_enabled=True,
        prior_residual_count=len(priors(x)),
        prior_strengths_are_preset=True,
        rotation_bounds_used=False,
        focal_bounds_around_initial_used=False,
        absolute_down_direction_used=False,
        smoothing="image-relative rotation corrections",
        calibrated_covariance_available=False,
    )
    return (
        cams,
        diagnostics,
        dict(
            points=p,
            point_ids=point_ids,
            view_ids=view_ids,
            pixels=measured,
            inliers=active,
        ),
    )
