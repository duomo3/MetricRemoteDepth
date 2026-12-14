"""Seven-frame initialization and batch bundle adjustment with fixed GPS centres."""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .frontend import edges
from .geometry import (
    Camera,
    WindowConfig,
    camera_list,
    camera_rank,
    fundamental_matrix,
    ray_solution,
    sampson,
    skew,
    tracks_from_edges,
)
from .initialization import (
    ImageRegularizedConfig,
    _bundle_adjust_soft,
    common_rotation_seed,
    initialize_from_images,
    pair_observations,
)
from .io import BASE, inference_only, seal, sha, source_hashes, window_plan, write
from .io import frames as all_frames
from .io import verify as verified

VIEW = os.environ.get("MRD_VIEW")
OUT = BASE / "cameras" / "shared" / str(VIEW)


def frames():
    table = all_frames()
    return table[table.camera_id.eq(VIEW)]


def save_cameras(path, ids, cams, **extra):
    np.savez_compressed(
        path,
        frame_ids=np.asarray(ids),
        centres=np.stack([c.centre for c in cams]),
        rotations=np.stack([c.rotation for c in cams]),
        focal=np.asarray([c.fx for c in cams]),
        principal_point=np.asarray([[c.cx, c.cy] for c in cams]),
        **extra,
    )


def load_cameras(path):
    with np.load(path, allow_pickle=False) as z:
        ids = z["frame_ids"].tolist()
        cams = [
            Camera(c, r, float(f), float(f), *pp, 6016, 4016)
            for c, r, f, pp in zip(z["centres"], z["rotations"], z["focal"], z["principal_point"])
        ]
    return ids, cams


def save_tracks(path, tracks):
    lengths = np.asarray([len(v) for v, p in tracks], int)
    np.savez_compressed(
        path,
        lengths=lengths,
        view_ids=np.concatenate([v for v, p in tracks]),
        pixels=np.concatenate([p for v, p in tracks]),
    )


def triangulate(a, b, pa, pb):
    da, db = a.rays(pa), b.rays(pb)
    dot = np.clip((da * db).sum(1), -1, 1)
    den = 1 - dot * dot
    delta = b.centre - a.centre
    u = da @ delta
    v = db @ delta
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = (u - dot * v) / den
        tb = (dot * u - v) / den
        xa = a.centre + ta[:, None] * da
        xb = b.centre + tb[:, None] * db
        x = (xa + xb) * 0.5
    qa, za = a.project(x)
    qb, zb = b.project(x)
    error = np.maximum(np.linalg.norm(qa - pa, axis=1), np.linalg.norm(qb - pb, axis=1))
    angle = np.degrees(np.arccos(dot))
    good = (
        np.isfinite(x).all(1)
        & (ta > 0)
        & (tb > 0)
        & (za > 0)
        & (zb > 0)
        & (ta < 2000)
        & (tb < 2000)
        & (angle >= 0.5)
        & (error <= 3.0)
    )
    return x, za, zb, good, error, angle, np.linalg.norm(xa - xb, axis=1)


def validation(q, f, gps, tracks):
    """Held-out tracks, never depth GT. Penalize failed cheirality explicitly."""
    cams = camera_list(gps, q, f)
    pairs = pair_observations(tracks, 120)
    errors = []
    kept = 0
    total = 0
    for (i, j), (a, b) in pairs.items():
        errors.extend(np.abs(sampson(fundamental_matrix(cams[i], cams[j]), a, b)).tolist())
        _, _, _, good, _, _, _ = triangulate(cams[i], cams[j], a, b)
        kept += int(good.sum())
        total += len(good)
    if not errors or not total:
        return 1e12, dict(reason="no_held_out_pairs")
    med = float(np.median(errors))
    ratio = kept / total
    return med + 3 * (1 - ratio), dict(
        sampson_median_px=med, geometric_valid_fraction=ratio, pair_points=total
    )


def prepare():
    out = OUT / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "inputs.commit.json").exists():
        return verified(out, "inputs.commit.json")
    with inference_only(OUT):
        table = frames()
        windows, assignment = window_plan(table)
        table.to_csv(out / "frames.csv", index=False)
        write(out / "windows.json", windows)
        pd.DataFrame(assignment).to_csv(out / "frame_windows.csv", index=False)
        edge, inputs = edges(VIEW)
        rows = []
        for run, g in table.groupby("run_id", sort=True):
            ids = g.frame_id.tolist()
            directory = out / run.replace(":", "_")
            directory.mkdir(exist_ok=True)
            for i, (a, b) in enumerate(zip(ids[:-1], ids[1:])):
                try:
                    x, y, d = edge(a, b)
                    d = dict(status="success", reason="", **d)
                except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError) as error:
                    x = np.empty((0, 2))
                    y = np.empty((0, 2))
                    d = dict(status="rejected", reason=str(error), accepted_points=0)
                np.savez_compressed(directory / f"edge_{i:02d}.npz", a=x, b=y)
                rows.append(dict(run_id=run, index=i, a=a, b=b, **d))
        pd.DataFrame(rows).to_csv(out / "edges.csv", index=False)
        write(out / "input_sha256.json", inputs)
        write(
            out / "protocol.json",
            dict(
                view=VIEW,
                frames=60,
                external_inputs=["images", "GPS centres"],
                camera_model=["centred principal point", "square pixels", "zero distortion", "unknown focal"],
                calibration_read=False,
                recorded_attitude_read=False,
                depth_GT_read=False,
                frontend="SHA-verified frozen paper LoFTR/SegFormer/FB points",
                source_sha256=source_hashes(),
            ),
        )
        seal(out, "inputs.commit.json")


def window_tracks(w):
    table = frames().set_index("frame_id")
    ids = w["frame_ids"]
    indices = table.loc[ids, "index_in_run"].to_numpy(int)
    edges = []
    root = OUT / "inputs" / w["run_id"].replace(":", "_")
    for i, idx in enumerate(indices[:-1]):
        with np.load(root / f"edge_{idx:02d}.npz", allow_pickle=False) as z:
            edges.append((i, i + 1, z["a"], z["b"]))
    return tracks_from_edges(edges), table.loc[ids, ["camera_e_m", "camera_n_m", "camera_u_m"]].to_numpy(
        float
    )


def run_window(number):
    kind = "multistart"
    w = json.loads((OUT / "inputs/windows.json").read_text())[number - 1]
    work = OUT / kind / f"window_{number:02d}"
    work.mkdir(parents=True, exist_ok=True)
    if (work / "camera_predictions.commit.json").exists():
        return verified(work, "camera_predictions.commit.json")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    start = time.perf_counter()
    cfg = ImageRegularizedConfig()
    with inference_only(OUT):
        tracks, gps = window_tracks(w)
        save_tracks(work / "tracks.npz", tracks)
        trials = []
        row = dict(window=number, run_id=w["run_id"], kind=kind, status="rejected", reason="")
        try:
            order = np.random.default_rng(4200 + number).permutation(len(tracks))
            n = max(8, len(order) // 5)
            held = [tracks[i] for i in order[:n]]
            training = [tracks[i] for i in order[n:]]
            candidates = []
            for ratio in cfg.focal_start_width_ratios:
                trial = dict(start_width_ratio=ratio)
                try:
                    q0, f0, d = initialize_from_images(
                        gps, training, replace(cfg, focal_start_width_ratios=(ratio,))
                    )
                    score, vd = validation(q0, f0, gps, held)
                    trial.update(
                        status="success",
                        validation_score=score,
                        estimated_focal_px=f0,
                        validation=vd,
                        initialization=d,
                    )
                    candidates.append((score, q0, f0, d))
                except (ValueError, cv2.error, np.linalg.LinAlgError) as e:
                    trial.update(status="rejected", reason=str(e))
                trials.append(trial)
            if not candidates:
                raise ValueError("all_validation_initializers_failed")
            score, q, f, init = min(candidates, key=lambda t: t[0])
            init = dict(
                selected=init,
                validation_score=score,
                withheld_tracks=len(held),
                training_tracks=len(training),
                refit_uses_all_tracks=True,
            )
            np.savez_compressed(work / "initial.npz", q=q, f=f)
            cams, d, bg = _bundle_adjust_soft(gps, tracks, q, f, cfg)
            rank = camera_rank(cams, bg, relative_threshold=cfg.rank_relative_threshold)
            if not rank["data_only_camera_full_rank"]:
                raise ValueError("camera_rank_deficient")
            save_cameras(work / "cameras.npz", w["frame_ids"], cams)
            np.savez_compressed(work / "background.npz", **bg)
            write(
                work / "diagnostics.json", dict(initialization=init, BA=d, observability=rank, trials=trials)
            )
            row.update(
                status="success",
                focal_px=float(cams[0].fx),
                initial_focal_px=float(f),
                reprojection_median_px=d["accepted_reprojection_median_px"],
                accepted_tracks=d["accepted_tracks"],
            )
        except (ValueError, cv2.error, np.linalg.LinAlgError) as e:
            row["reason"] = str(e)
            write(work / "failure.json", dict(reason=str(e), trials=trials))
        row["wall_s"] = time.perf_counter() - start
        write(work / "result.json", row)
        write(
            work / "config.json",
            dict(
                config=asdict(cfg),
                source_sha256=source_hashes(),
                inputs_commit_sha256=sha(OUT / "inputs/inputs.commit.json"),
            ),
        )
        seal(work, "camera_predictions.commit.json")
        print(json.dumps(row), flush=True)
    return sha(work / "camera_predictions.commit.json")


def pose_seeds():
    """Pool validated focal seeds and re-estimate all strip orientations at the pooled focal."""
    table = frames()
    focals = []
    windows = json.loads((OUT / "inputs/windows.json").read_text())
    for w in windows:
        work = OUT / "multistart" / f"window_{w['window']:02d}"
        verified(work, "camera_predictions.commit.json")
        row = json.loads((work / "result.json").read_text())
        if row["status"] != "success":
            continue
        with np.load(work / "initial.npz", allow_pickle=False) as z:
            focals.append(float(z["f"]))
    if not focals:
        raise ValueError("no_successful_image_GPS_focal_initializers")
    q = np.empty((len(table), 3, 3), dtype=float)
    anchor = float(np.exp(np.median(np.log(focals))))
    # Re-estimate orientations at the pooled focal, instead of combining poses
    # that were each optimized at a different, sometimes pathological focal.

    stats = []
    index = {fid: i for i, fid in enumerate(table.frame_id)}
    for run, g in table.groupby("run_id", sort=True):
        ids = g.frame_id.tolist()
        tracks = strip_tracks(run, len(ids))
        pairs = pair_observations(tracks, 120)
        gps = g[["camera_e_m", "camera_n_m", "camera_u_m"]].to_numpy(float)
        seed = common_rotation_seed(gps, pairs, anchor)
        inv = np.array([[1 / anchor, 0, -3008 / anchor], [0, 1 / anchor, -2008 / anchor], [0, 0, 1.0]])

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
                    (b * lb).sum(1) / np.maximum(np.sqrt((lb[:, :2] ** 2 + la[:, :2] ** 2).sum(1)), 1e-20)
                )
            return np.concatenate(values)

        fit = least_squares(residual, np.zeros(3), loss="soft_l1", f_scale=1.5, x_scale="jac", max_nfev=100)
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
            historical_or_official_cameras_read=False,
        ),
    )


def strip_tracks(run, length):
    root = OUT / "inputs" / run.replace(":", "_")
    edges = []
    for i in range(length - 1):
        with np.load(root / f"edge_{i:02d}.npz", allow_pickle=False) as z:
            edges.append((i, i + 1, z["a"], z["b"]))
    return tracks_from_edges(edges, WindowConfig(max_tracks=640, max_observations=3200))


def build_tracks():
    table = frames()
    lookup = {fid: i for i, fid in enumerate(table.frame_id)}
    all_tracks = []
    stats = []
    for run, g in table.groupby("run_id", sort=True):
        ids = g.frame_id.tolist()
        tracks = strip_tracks(run, len(ids))
        for v, p in tracks:
            all_tracks.append((np.asarray([lookup[ids[i]] for i in v]), p))
        stats.append(
            dict(
                run_id=run,
                tracks=len(tracks),
                observations=sum(len(v) for v, p in tracks),
                multiview_tracks=sum(len(v) >= 3 for v, p in tracks),
                length_histogram={str(k): sum(len(v) == k for v, p in tracks) for k in range(2, 11)},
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
    offsets = {i: 3 * len(groups) + 3 * k for k, i in enumerate(i for i in range(n) if i not in anchors)}
    fidx = 3 * n
    ncam = fidx + 1
    cams = camera_list(gps, q0, f0)
    xyz = []
    accepted = []
    for v, p in tracks:
        try:
            x, _ = ray_solution([cams[i] for i in v], p)
            errors = [np.linalg.norm(cams[i].project([x])[0][0] - a) for i, a in zip(v, p)]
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
    point_ids = np.concatenate([np.full(len(v), k, int) for k, (v, p) in enumerate(accepted)])
    view_ids = np.concatenate([v for v, p in accepted])
    measured = np.concatenate([p for v, p in accepted])
    initial = np.r_[np.zeros(ncam), np.asarray(xyz).ravel()]
    active = np.ones(len(measured), bool)

    def unpack(x):
        rotations = Rotation.from_rotvec(x[: 3 * len(groups)].reshape(-1, 3)).as_matrix()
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
            smooth = Rotation.from_matrix(d[ids[1:]] @ d[ids[:-1]].transpose(0, 2, 1)).as_rotvec()
            parts.append(smooth.ravel() / np.deg2rad(cfg.correction_smooth_sigma_deg))
        return np.concatenate(parts)

    def fun(x):
        return np.r_[(project(x)[0] - measured)[active].ravel(), priors(x)]

    def sparse():
        use = np.flatnonzero(active)
        s = lil_matrix((2 * len(use) + len(priors(initial)), len(initial)), dtype=np.int8)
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
    from itertools import combinations

    for k in np.unique(point_ids[active]):
        at = np.flatnonzero(active & (point_ids == k))
        angles = []
        good = True
        for a, b in combinations(at, 2):
            i, j = view_ids[a], view_ids[b]
            good &= bool(sampson(fundamental_matrix(cams[i], cams[j]), measured[a], measured[b])[0] <= 1.5)
            da, db = cams[i].rays([measured[a]])[0], cams[j].rays([measured[b]])[0]
            angles.append(float(np.degrees(np.arccos(np.clip(da @ db, -1, 1)))))
        good &= bool(
            angles and max(angles) >= 0.5 and max(np.linalg.norm(p[k] - gps[view_ids[at]], axis=1)) <= 2000
        )
        if not good:
            active[at] = False
    bg = dict(points=p, point_ids=point_ids, view_ids=view_ids, pixels=measured, inliers=active)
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
        global_focal_assumption="same physical camera within the selected view, unchanged zoom and pixel dimensions across all 60 images",
    )
    return cams, bg, d


def solve_shared(kind="joint_shared"):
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
        write(out / "source_sha256.json", source_hashes())
        seal(out, "camera_predictions.commit.json")
        print(kind, json.dumps(d), flush=True)
    return sha(out / "camera_predictions.commit.json")


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    prepare()
    windows = json.loads((OUT / "inputs/windows.json").read_text())
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(run_window, [w["window"] for w in windows]))
    out = OUT / "joint_shared"
    try:
        solve_shared("joint_shared")
    except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
        # Observable-data failures stay explicit; no measured focal, down prior,
        # foreign-view camera, depth model or official pose fallback is allowed.
        out.mkdir(parents=True, exist_ok=True)
        if (out / "camera_predictions.commit.json").exists():
            raise
        for name in ["cameras.npz", "background.npz"]:
            if (out / name).exists():
                raise
        write(out / "failure.json", dict(status="rejected", reason=str(error), view=VIEW))
        write(
            out / "protocol.json",
            dict(
                GT_accessed=False,
                external_inputs=["images", "3D GPS"],
                failure_policy="reject geometric predictions; no foreign or oracle initializer",
                source_sha256=source_hashes(),
            ),
        )
        seal(out, "camera_predictions.commit.json")
