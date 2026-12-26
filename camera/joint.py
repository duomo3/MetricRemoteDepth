"""One unknown focal for all frames, unique poses, no cross-strip smoothing."""
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation
from core.position_window import WindowConfig, tracks_from_edges, camera_list
from core.position_window_image_regularized import ImageRegularizedConfig
from core.target_quality import ray_solution
from core.window_observability import camera_rank
from .common import *


def pose_seeds():
    """Only fresh multi-start window estimates from this new experiment."""
    table = frames()
    options = {fid: [] for fid in table.frame_id}
    focals = []
    windows = json.loads((OUT / "inputs/windows.json").read_text())
    for w in windows:
        work = OUT / "multistart" / f"window_{w['window']:02d}"
        verified(work, "camera_predictions.commit.json")
        row = json.loads((work / "result.json").read_text())
        if row["status"] != "success":
            continue
        ids, cams = load_cameras(work / "cameras.npz")
        with np.load(work / "initial.npz", allow_pickle=False) as z:
            focals.append(float(z["f"]))
        for k, (fid, c) in enumerate(zip(ids, cams)):
            options[fid].append(
                (abs(k - 3), row["reprojection_median_px"], c.rotation @ AXIS)
            )
    missing = [fid for fid, a in options.items() if not a]
    # Every strip orientation is re-estimated below at the shared focal. Frames
    # outside successful windows do not borrow poses from another view: their
    # temporary placeholder is overwritten by that image/GPS strip estimate.
    if not focals:
        raise ValueError("no_successful_image_GPS_focal_initializers")
    q = np.stack(
        [
            sorted(options[fid], key=lambda x: (x[0], x[1]))[0][2]
            if options[fid]
            else np.eye(3)
            for fid in table.frame_id
        ]
    )
    anchor = float(np.exp(np.median(np.log(focals))))
    # Re-estimate orientations at the pooled focal, instead of combining poses
    # that were each optimized at a different, sometimes pathological focal.
    from .partial import common_rotation_seed as _common_rotation_seed
    from core.position_window_unregularized import pair_observations
    from core.gps_threeview import skew

    stats = []
    index = {fid: i for i, fid in enumerate(table.frame_id)}
    for run, g in table.groupby("run_id", sort=True):
        ids = g.frame_id.tolist()
        edges = []
        for j in range(len(ids) - 1):
            with np.load(
                OUT / "inputs" / run.replace(":", "_") / f"edge_{j:02d}.npz",
                allow_pickle=False,
            ) as z:
                edges.append((j, j + 1, z["a"].copy(), z["b"].copy()))
        tracks = tracks_from_edges(
            edges, WindowConfig(max_tracks=640, max_observations=3200)
        )
        pairs = pair_observations(tracks, 120)
        gps = g[["camera_e_m", "camera_n_m", "camera_u_m"]].to_numpy(float)
        seed = _common_rotation_seed(gps, pairs, anchor)
        inv = np.array(
            [
                [1 / anchor, 0, -3008 / anchor],
                [0, 1 / anchor, -2008 / anchor],
                [0, 0, 1.0],
            ]
        )

        def residual(x):
            r = Rotation.from_rotvec(x).as_matrix() @ seed
            values = []
            for (i, j), (a, b) in pairs.items():
                f = inv.T @ r.T @ skew(gps[i] - gps[j]) @ r @ inv
                f /= max(np.linalg.norm(f), 1e-30)
                a = np.c_[a, np.ones(len(a))]
                b = np.c_[b, np.ones(len(b))]
                lb = a @ f.T
                la = b @ f
                values.append(
                    (b * lb).sum(1)
                    / np.maximum(
                        np.sqrt((lb[:, :2] ** 2 + la[:, :2] ** 2).sum(1)), 1e-20
                    )
                )
            return np.concatenate(values)

        fit = least_squares(
            residual,
            np.zeros(3),
            loss="soft_l1",
            f_scale=1.5,
            x_scale="jac",
            max_nfev=100,
        )
        r = Rotation.from_rotvec(fit.x).as_matrix() @ seed
        for fid in ids:
            q[index[fid]] = r
        stats.append(
            dict(
                run_id=run,
                focal_fixed_to_image_GPS_pool_px=anchor,
                median_sampson_px=float(np.median(abs(residual(fit.x)))),
                nfev=int(fit.nfev),
            )
        )
    return (
        q,
        anchor,
        dict(
            image_GPS_focal_seeds_px=focals,
            log_median_focal_anchor_px=anchor,
            orientations_reestimated_at_shared_image_focal=stats,
            pose_selection="nearest window centre; image reprojection tie-break",
            historical_or_official_cameras_read=False,
            frames_without_window_seed=missing,
        ),
    )


def build_tracks():
    table = frames()
    lookup = {fid: i for i, fid in enumerate(table.frame_id)}
    all_tracks = []
    stats = []
    for run, g in table.groupby("run_id", sort=True):
        edges = []
        ids = g.frame_id.tolist()
        for i in range(len(ids) - 1):
            with np.load(
                OUT / "inputs" / run.replace(":", "_") / f"edge_{i:02d}.npz",
                allow_pickle=False,
            ) as z:
                x, y = z["a"].copy(), z["b"].copy()
            edges.append((i, i + 1, x, y))
        cfg = WindowConfig(max_tracks=640, max_observations=3200)
        tracks = tracks_from_edges(edges, cfg)
        for v, p in tracks:
            all_tracks.append((np.asarray([lookup[ids[i]] for i in v]), p))
        stats.append(
            dict(
                run_id=run,
                tracks=len(tracks),
                observations=sum(len(v) for v, p in tracks),
                multiview_tracks=sum(len(v) >= 3 for v, p in tracks),
                length_histogram={
                    str(k): sum(len(v) == k for v, p in tracks)
                    for k in range(2, len(ids) + 1)
                },
            )
        )
    return all_tracks, stats


def solve(gps, tracks, q0, f0, runs, max_nfev=180):
    """Same three paper regularizers, six global orientations, one shared focal."""
    cfg = ImageRegularizedConfig()
    gps = np.asarray(gps, float)
    n = len(gps)
    groups = [np.flatnonzero(np.asarray(runs) == s) for s in dict.fromkeys(runs)]
    g_of = {int(i): g for g, ids in enumerate(groups) for i in ids}
    anchors = {int(ids[len(ids) // 2]) for ids in groups}
    offsets = {
        i: 3 * len(groups) + 3 * k
        for k, i in enumerate(i for i in range(n) if i not in anchors)
    }
    fidx = 3 * n
    ncam = fidx + 1
    cams = camera_list(gps, q0, f0)
    xyz = []
    accepted = []
    for v, p in tracks:
        try:
            x, _ = ray_solution([cams[i] for i in v], p)
            errors = [
                np.linalg.norm(cams[i].project([x])[0][0] - a) for i, a in zip(v, p)
            ]
            if (
                any(cams[i].project([x])[1][0] <= 0 for i in v)
                or max(errors) > 12
                or max(np.linalg.norm(x - gps[v], axis=1)) > 2000
            ):
                continue
            accepted.append((v, p))
            xyz.append(x)
        except (ValueError, np.linalg.LinAlgError):
            continue
    if len(xyz) < 25:
        raise ValueError("too_few_joint_initial_points")
    point_ids = np.concatenate(
        [np.full(len(v), k, int) for k, (v, p) in enumerate(accepted)]
    )
    view_ids = np.concatenate([v for v, p in accepted])
    measured = np.concatenate([p for v, p in accepted])
    initial = np.r_[np.zeros(ncam), np.asarray(xyz).ravel()]
    active = np.ones(len(measured), bool)

    def unpack(x):
        rotations = Rotation.from_rotvec(
            x[: 3 * len(groups)].reshape(-1, 3)
        ).as_matrix()
        delta = np.repeat(np.eye(3)[None], n, axis=0)
        for i, o in offsets.items():
            delta[i] = Rotation.from_rotvec(x[o : o + 3]).as_matrix()
        q = np.stack([rotations[g_of[i]] @ delta[i] @ q0[i] for i in range(n)])
        f = f0 * np.exp(np.clip(x[fidx], -40, 40))
        return q, f, x[ncam:].reshape(-1, 3), delta

    def project(x):
        q, f, p, _ = unpack(x)
        local = np.einsum("ni,nij->nj", p[point_ids] - gps[view_ids], q[view_ids])
        z = local[:, 2]
        safe = np.where(abs(z) > 1e-6, z, 1e-6)
        return local[:, :2] / safe[:, None] * f + [3008, 2008], z

    def priors(x):
        _, _, _, d = unpack(x)
        parts = [
            x[: 3 * len(groups)] / np.deg2rad(cfg.global_rotation_sigma_deg),
            np.asarray([x[fidx] / cfg.focal_log_sigma]),
        ]
        for o in offsets.values():
            parts.append(x[o : o + 3] / np.deg2rad(cfg.frame_correction_sigma_deg))
        for ids in groups:
            smooth = Rotation.from_matrix(
                d[ids[1:]] @ d[ids[:-1]].transpose(0, 2, 1)
            ).as_rotvec()
            parts.append(smooth.ravel() / np.deg2rad(cfg.correction_smooth_sigma_deg))
        return np.concatenate(parts)

    def fun(x):
        return np.r_[(project(x)[0] - measured)[active].ravel(), priors(x)]

    def sparse():
        use = np.flatnonzero(active)
        s = lil_matrix(
            (2 * len(use) + len(priors(initial)), len(initial)), dtype=np.int8
        )
        for k, j in enumerate(use):
            v = int(view_ids[j])
            g = g_of[v]
            cols = list(range(3 * g, 3 * g + 3)) + [fidx]
            if v in offsets:
                cols += list(range(offsets[v], offsets[v] + 3))
            cols += list(range(ncam + 3 * point_ids[j], ncam + 3 * point_ids[j] + 3))
            s[2 * k : 2 * k + 2, cols] = 1
        s[2 * len(use) :, :ncam] = 1
        return s.tocsr()

    fits = []
    x = initial
    for iteration in range(2):
        fit = least_squares(
            fun,
            x,
            jac_sparsity=sparse(),
            method="trf",
            tr_solver="lsmr",
            x_scale="jac",
            loss="soft_l1",
            f_scale=1.5,
            max_nfev=max_nfev,
            ftol=1e-5,
            xtol=1e-6,
            gtol=1e-5,
        )
        x = fit.x
        pred, z = project(x)
        e = np.linalg.norm(pred - measured, axis=1)
        active = np.isfinite(e) & (e <= 3) & (z > 0)
        counts = np.bincount(point_ids[active], minlength=len(xyz))
        active &= counts[point_ids] >= 2
        fits.append(
            dict(
                success=bool(fit.success),
                nfev=int(fit.nfev),
                cost=float(fit.cost),
                active_observations=int(active.sum()),
            )
        )
    q, f, p, _ = unpack(x)
    cams = camera_list(gps, q, f)
    pred, z = project(x)
    error = np.linalg.norm(pred - measured, axis=1)
    # Apply the same image-geometry limits; rank is diagnostic, not an accuracy claim.
    from core.epipolar_target import fundamental_matrix
    from core.twoframe_gps_only import sampson
    from itertools import combinations

    for k in np.unique(point_ids[active]):
        at = np.flatnonzero(active & (point_ids == k))
        angles = []
        good = True
        for a, b in combinations(at, 2):
            i, j = view_ids[a], view_ids[b]
            good &= bool(
                sampson(fundamental_matrix(cams[i], cams[j]), measured[a], measured[b])[
                    0
                ]
                <= 1.5
            )
            da, db = cams[i].rays([measured[a]])[0], cams[j].rays([measured[b]])[0]
            angles.append(float(np.degrees(np.arccos(np.clip(da @ db, -1, 1)))))
        good &= bool(
            angles
            and max(angles) >= 0.5
            and max(np.linalg.norm(p[k] - gps[view_ids[at]], axis=1)) <= 2000
        )
        if not good:
            active[at] = False
    bg = dict(
        points=p,
        point_ids=point_ids,
        view_ids=view_ids,
        pixels=measured,
        inliers=active,
    )
    d = dict(
        shared_focal_px=float(f),
        image_GPS_focal_anchor_px=float(f0),
        frames=n,
        independent_strip_groups=len(groups),
        accepted_points=int(len(np.unique(point_ids[active]))),
        accepted_observations=int(active.sum()),
        initial_points=len(xyz),
        reprojection_median_px=float(np.median(error[active])),
        fits=fits,
        config=asdict(cfg),
        GPS_centres_fixed=True,
        priors_enabled=["focal", "orientation", "correction_smoothness"],
        cross_strip_smoothing=False,
        per_frame_poses_shared_across_overlapping_windows=True,
        global_focal_assumption="same physical camera within the selected view, unchanged zoom and pixel dimensions across all images",
    )
    return cams, bg, d


def run(kind="joint_ground"):
    out = OUT / kind
    out.mkdir(parents=True, exist_ok=True)
    if (out / "camera_predictions.commit.json").exists():
        return verified(out, "camera_predictions.commit.json")
    with inference_only(OUT):
        table = frames()
        q, f, init = pose_seeds()
        tracks, stats = build_tracks()
        tick = time.perf_counter()
        gps = table[["camera_e_m", "camera_n_m", "camera_u_m"]].to_numpy(float)
        cams, bg, d = solve(gps, tracks, q, f, table.run_id.tolist())
        rank = camera_rank(cams, bg)
        d["observability"] = rank
        d["wall_s"] = time.perf_counter() - tick
        save_cameras(out / "cameras.npz", table.frame_id.tolist(), cams)
        np.savez_compressed(out / "initial.npz", q=q, f=f)
        np.savez_compressed(out / "background.npz", **bg)
        save_tracks(out / "tracks.npz", tracks)
        write(out / "diagnostics.json", d)
        write(out / "seed.json", init)
        write(out / "track_statistics.json", stats)
        write(
            out / "source_sha256.json",
            source_hashes([__file__, Path(__file__).with_name("common.py")]),
        )
        seal(out, "camera_predictions.commit.json")
        print(kind, json.dumps(d), flush=True)
    return sha(out / "camera_predictions.commit.json")
