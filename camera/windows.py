"""Multi-start validation; no historical camera reads."""
import argparse, json, time
from dataclasses import replace, asdict
from pathlib import Path
import cv2, numpy as np
from core.position_window import tracks_from_edges, camera_list
from core.position_window_image_regularized import (
    ImageRegularizedConfig,
    initialize_from_images,
    _bundle_adjust_soft,
)
from core.window_observability import camera_rank
from core.position_window_unregularized import pair_observations
from core.gps_threeview import skew
from .common import *


def validation(q, f, gps, tracks):
    """Held-out tracks, never depth GT. Penalize failed cheirality explicitly."""
    cams = camera_list(gps, q, f)
    pairs = pair_observations(tracks, 120)
    errors = []
    kept = 0
    total = 0
    from core.epipolar_target import fundamental_matrix
    from core.twoframe_gps_only import sampson

    for (i, j), (a, b) in pairs.items():
        errors.extend(
            np.abs(sampson(fundamental_matrix(cams[i], cams[j]), a, b)).tolist()
        )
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
        edge, inputs = frontend()
        rows = []
        for run, g in table.groupby("run_id", sort=True):
            ids = g.frame_id.tolist()
            directory = out / run.replace(":", "_")
            directory.mkdir(exist_ok=True)
            for i, (a, b) in enumerate(zip(ids[:-1], ids[1:])):
                try:
                    x, y, h, d = edge(a, b)
                    d = dict(status="success", reason="", **d)
                except (
                    ValueError,
                    KeyError,
                    cv2.error,
                    np.linalg.LinAlgError,
                ) as error:
                    x = np.empty((0, 2))
                    y = np.empty((0, 2))
                    h = None
                    d = dict(status="rejected", reason=str(error), accepted_points=0)
                np.savez_compressed(
                    directory / f"edge_{i:02d}.npz",
                    a=x,
                    b=y,
                    H=h if h is not None else np.eye(3),
                    has_H=h is not None,
                )
                rows.append(dict(run_id=run, index=i, a=a, b=b, **d))
        pd.DataFrame(rows).to_csv(out / "edges.csv", index=False)
        write(out / "input_sha256.json", inputs)
        write(
            out / "protocol.json",
            dict(
                view=VIEW,
                frames=len(table),
                external_inputs=["images", "GPS centres"],
                camera_model=[
                    "centred principal point",
                    "square pixels",
                    "zero distortion",
                    "unknown focal",
                ],
                calibration_read=False,
                recorded_attitude_read=False,
                depth_GT_read=False,
                frontend="current RGB LoFTR/SegFormer/FB points",
                source_sha256=source_hashes(
                    [__file__, Path(__file__).with_name("common.py")]
                ),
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
    return tracks_from_edges(edges), table.loc[
        ids, ["camera_e_m", "camera_n_m", "camera_u_m"]
    ].to_numpy(float)


def run_window(number, kind):
    prepare()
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
        row = dict(
            window=number, run_id=w["run_id"], kind=kind, status="rejected", reason=""
        )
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
                work / "diagnostics.json",
                dict(initialization=init, BA=d, observability=rank, trials=trials),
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
                source_sha256=source_hashes(
                    [__file__, Path(__file__).with_name("common.py")]
                ),
                inputs_commit_sha256=sha(OUT / "inputs/inputs.commit.json"),
            ),
        )
        seal(work, "camera_predictions.commit.json")
        print(json.dumps(row), flush=True)
    return sha(work / "camera_predictions.commit.json")
