from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .position_window import camera_list
from .gps_threeview import skew


@dataclass(frozen=True)
class GPSOnlyConfig:
    focal_start_width_ratios: tuple = (0.35, 0.7, 1.4, 2.8, 5.6)
    initializer_max_nfev: int = 100
    max_nfev: int = 180
    initializer_points_per_pair: int = 120
    rank_relative_threshold: float = 1e-7
    centre_rank_relative_threshold: float = 1e-8


class CameraSolveRejected(ValueError):
    def __init__(self, reason, diagnostics):
        super().__init__(reason)
        self.diagnostics = diagnostics


def pair_observations(tracks, limit=120):
    pairs = {}
    for views, pixels in tracks:
        for a, b in combinations(range(len(views)), 2):
            key = (int(views[a]), int(views[b]))
            pairs.setdefault(key, []).append((pixels[a], pixels[b]))
    result = {}
    for key, points in pairs.items():
        if len(points) < 8:
            continue
        p = np.asarray(points, float)
        ids = np.linspace(0, len(p) - 1, min(limit, len(p)), dtype=int)
        result[key] = (p[ids, 0], p[ids, 1])
    return result


def _positive_focal(log_f):
    # Numerical safety is not a physical focal interval or initial-value bound.
    if not np.isfinite(log_f) or abs(log_f) > 40:
        raise ValueError("focal_numerical_overflow")
    return float(np.exp(log_f))


def _image_pose_chain(centres, pairs, focal, image_size):
    width, height = image_size
    k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    rotations = [np.eye(3)]
    local_centres = [np.zeros(3)]
    counts = []
    for i in range(len(centres) - 1):
        if (i, i + 1) not in pairs:
            raise ValueError("missing_initializer_edge")
        a, b = pairs[i, i + 1]
        f, _ = cv2.findFundamentalMat(a, b, cv2.FM_8POINT)
        if f is None or f.shape != (3, 3):
            raise ValueError("initializer_image_F_failed")
        u, s, vt = np.linalg.svd(k.T @ f @ k)
        essential = u @ np.diag([(s[0] + s[1]) / 2] * 2 + [0.0]) @ vt
        count, r, t, _ = cv2.recoverPose(essential, a, b, k)
        if count < 8:
            raise ValueError("initializer_pose_cheirality_failed")
        q = rotations[-1]
        length = np.linalg.norm(centres[i + 1] - centres[i])
        local_centres.append(local_centres[-1] - q @ r.T @ t[:, 0] * length)
        rotations.append(q @ r.T)
        counts.append(int(count))
    local_centres = np.asarray(local_centres)
    # Proper rotation from all GPS centres: never a world-up/mirror choice.
    a = local_centres - local_centres.mean(0)
    b = centres - centres.mean(0)
    u, _, vt = np.linalg.svd(b.T @ a)
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    align = u @ np.diag(sign) @ vt
    return np.stack([align @ q for q in rotations]), counts


def image_gps_initialization(centres, tracks, image_size=(6016, 4016), config=None):
    cfg = config or GPSOnlyConfig()
    centres = np.asarray(centres, float)
    n = len(centres)
    width, height = image_size
    if n < 5 or centres.shape != (n, 3) or not np.isfinite(centres).all():
        raise ValueError("invalid_GPS_only_window")
    spans = np.linalg.svd(centres - centres.mean(0), compute_uv=False)
    base = dict(
        initialization="image_F_pose_chain_then_GPS_epipolar_refinement",
        external_camera_initializers_read=False,
        recorded_attitude_used=False,
        downward_direction_used=False,
        shared_orientation_assumed=False,
        numerical_K_supplied=False,
        BA_prior_residuals=0,
        GPS_centre_singular_values=spans.tolist(),
        trials=[],
    )
    if spans[0] <= 1e-9 or spans[1] <= spans[0] * cfg.centre_rank_relative_threshold:
        raise CameraSolveRejected(
            "GPS_centres_collinear_world_rotation_unobservable", base
        )
    pairs = pair_observations(tracks, cfg.initializer_points_per_pair)
    if any((i, i + 1) not in pairs for i in range(n - 1)):
        raise CameraSolveRejected("too_few_initializer_pair_tracks", base)
    packed = []
    for (i, j), (a, b) in pairs.items():
        packed.append((i, j, np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]))
    candidates = []
    for ratio in cfg.focal_start_width_ratios:
        trial = dict(start_focal_width_ratio=ratio)
        try:
            initial, counts = _image_pose_chain(
                centres, pairs, width * ratio, image_size
            )

            def unpack(x):
                return Rotation.from_rotvec(
                    x[:-1].reshape(n, 3)
                ).as_matrix() @ initial, _positive_focal(x[-1])

            def residual(x):
                rotations, f = unpack(x)
                inv = np.array(
                    [
                        [1 / f, 0, -width / (2 * f)],
                        [0, 1 / f, -height / (2 * f)],
                        [0, 0, 1.0],
                    ]
                )
                values = []
                for i, j, a, b in packed:
                    matrix = (
                        inv.T
                        @ rotations[j].T
                        @ skew(centres[i] - centres[j])
                        @ rotations[i]
                        @ inv
                    )
                    matrix /= max(np.linalg.norm(matrix), 1e-30)
                    lb = a @ matrix.T
                    la = b @ matrix
                    denom = np.sqrt(np.sum(lb[:, :2] ** 2 + la[:, :2] ** 2, axis=1))
                    values.append(np.sum(b * lb, axis=1) / np.maximum(denom, 1e-20))
                return np.concatenate(values)

            fit = least_squares(
                residual,
                np.r_[np.zeros(3 * n), np.log(width * ratio)],
                loss="soft_l1",
                f_scale=1.5,
                x_scale="jac",
                max_nfev=cfg.initializer_max_nfev,
                ftol=1e-7,
                xtol=1e-8,
                gtol=1e-7,
            )
            r, f = unpack(fit.x)
            error = residual(fit.x)
            cams = camera_list(centres, r, f, *image_size)
            valid = 0
            total = 0
            from .oblique_geometry import triangulate_background

            for i in range(n - 1):
                a, b = pairs[i, i + 1]
                _, mask, _ = triangulate_background(cams[i], cams[i + 1], a, b)
                valid += int(mask.sum())
                total += len(mask)
            singular = np.linalg.svd(fit.jac, compute_uv=False)
            rank = int((singular > singular[0] * cfg.rank_relative_threshold).sum())
            trial.update(
                status="solved",
                nfev=int(fit.nfev),
                optimizer_success=bool(fit.success),
                median_sampson_px=float(np.median(abs(error))),
                cost=float(fit.cost),
                valid_pair_points=valid,
                total_pair_points=total,
                epipolar_data_rank=rank,
                camera_parameter_count=3 * n + 1,
                estimated_focal_px=f,
                cheirality_seed_counts=counts,
            )
            # Select by image fit/cheirality only; no focal/direction preference.
            if valid >= 25 and valid >= 0.5 * total:
                candidates.append((float(fit.cost), r, f, trial))
        except (
            ValueError,
            cv2.error,
            np.linalg.LinAlgError,
            FloatingPointError,
        ) as error:
            trial.update(status="rejected", reason=str(error))
        base["trials"].append(trial)
    if not candidates:
        raise CameraSolveRejected(
            "no_valid_unrestricted_image_GPS_initialization", base
        )
    _, r, f, best = min(candidates, key=lambda x: x[0])
    base.update(selected_trial=best, number_of_valid_starts=len(candidates))
    return r, f, base
