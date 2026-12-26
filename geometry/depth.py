"""Full-image geometry with shared cameras, native RoMa and NCC."""
import argparse, time, sys
from dataclasses import asdict
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from core.dense_depth import BeamStereo, DenseDepthConfig, fuse_consensus
from .rectification import pair_depth_dense_adapted
from .common import *


def run_strip(tag, device="cuda", frame_id=None):
    prepare()
    cache = OUT / "matches" / tag
    cache_commit = verified(cache, "image_matches.commit.json")
    index = pd.read_csv(cache / "pairs.csv").set_index(
        ["target_frame_id", "reference_frame_id"]
    )
    if not index.height.eq(2008).all() or not index.width.eq(3008).all():
        raise ValueError("Native whole-frame correspondences required")
    cfg = DenseDepthConfig()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    matcher = BeamStereo(device, cfg)
    table = frames()
    table = table[table.run_id.str.replace(":", "_", regex=False).eq(tag)]
    if frame_id:
        table = table[table.frame_id.eq(frame_id)]
    source = source_hashes()
    with inference_only(OUT), prediction_inputs_only():
        for row in table.itertuples():
            fid = row.frame_id
            name = fid.split(":")[-1]
            rgb = image(fid)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            for variant in VARIANTS:
                out = OUT / "geometry" / variant / name
                out.mkdir(parents=True, exist_ok=True)
                if (out / "depth_predictions.commit.json").exists():
                    verified(out, "depth_predictions.commit.json")
                    continue
                start = time.perf_counter()
                window, ids = window_for(fid)
                current = ids.index(fid)
                cams = None
                refs = select_references(current, len(ids), 4)
                depth = np.full((2008, 3008), np.nan, "f4")
                confidence = np.zeros_like(depth)
                support = np.zeros(depth.shape, "u1")
                record = dict(
                    frame_id=fid,
                    variant=variant,
                    status="rejected",
                    reason="",
                    window=window,
                    reference_frame_ids=[ids[i] for i in refs],
                )
                pair_diags = []
                pair_inputs = {}
                try:
                    cams, background, ids, current, window = cameras_for(fid, variant)
                    depths = []
                    scores = []
                    for ref in refs:
                        refid = ids[ref]
                        entry = index.loc[(fid, refid)]
                        path = cache / entry.matches_file
                        digest = sha(path)
                        expected = json.loads(
                            (cache / "image_matches.commit.json").read_text()
                        )["files_sha256"][entry.matches_file]
                        if digest != expected:
                            raise ValueError("RoMa pair SHA mismatch")
                        pair_inputs[str(path)] = digest
                        with np.load(path, allow_pickle=False) as z:
                            arrays = {k: z[k].copy() for k in z.files}
                        if bool(entry.reverse_directions):
                            arrays = {
                                k.replace("forward", "REVERSE")
                                .replace("reverse", "forward")
                                .replace("REVERSE", "reverse"): v
                                for k, v in arrays.items()
                            }
                        if arrays["forward_flow"].shape != (2008, 3008, 2):
                            raise ValueError("RoMa field was resized")
                        matcher.learned_pair = arrays
                        tick = time.perf_counter()
                        d, c, diag = pair_depth_dense_adapted(
                            matcher,
                            gray,
                            cv2.cvtColor(image(refid), cv2.COLOR_RGB2GRAY),
                            cams[current],
                            cams[ref],
                            background,
                        )
                        torch.cuda.synchronize() if device == "cuda" else None
                        pair_diags.append(
                            dict(
                                reference=refid,
                                wall_s=time.perf_counter() - tick,
                                **diag
                            )
                        )
                        depths.append(d)
                        scores.append(c)
                    depth, confidence, support = fuse_consensus(depths, scores, cfg)
                    keep = (support >= 1) & np.isfinite(depth) & (depth > 0)
                    depth[~keep] = np.nan
                    confidence[~keep] = 0
                    support[~keep] = 0
                    record.update(
                        status="success" if keep.any() else "rejected",
                        reason="" if keep.any() else "no_verified_depth",
                    )
                except (
                    ValueError,
                    KeyError,
                    cv2.error,
                    np.linalg.LinAlgError,
                ) as error:
                    # Match the original G1 whole-frame failure policy; no hidden
                    # per-reference recovery or threshold relaxation is introduced.
                    record["reason"] = str(error)
                valid = np.isfinite(depth) & (depth > 0)
                savez(
                    out / "geometry.npz",
                    depth_optical_m=depth,
                    valid_mask=valid,
                    confidence=confidence.astype("f2"),
                    reference_count=support,
                    depth_source=valid.astype("u1"),
                )
                record.update(
                    valid_pixels=int(valid.sum()),
                    total_pixels=depth.size,
                    coverage=float(valid.mean()),
                    wall_s=time.perf_counter() - start,
                    focal_native_px=float(cams[current].fx)
                    if cams is not None
                    else None,
                )
                write(out / "frame_result.json", record)
                write(out / "pair_diagnostics.json", pair_diags)
                write(
                    out / "protocol.json",
                    dict(
                        GT_accessed=False,
                        depth_GT_used=False,
                        external_inputs=["images", "3D GPS"],
                        camera_stage_commit_sha256=sha(
                            OUT / "camera/joint_shared/camera_predictions.commit.json"
                        ),
                        matcher_cache_commit_sha256=cache_commit,
                        correspondence_sha256=pair_inputs,
                        variant=variant,
                        depth_config=asdict(cfg),
                        max_references=4,
                        minimum_reference_support=1,
                        image_size=[3008, 2008],
                        matcher_native_size=[3008, 2008],
                        extra_image_resize=False,
                        correspondence="full-frame RoMa, only bottom8/right16 padding; image-only candidates",
                        matching="unchanged established G1 NCC, uniqueness, LR and strict-majority depth consensus",
                        background_search_bounds="current camera-stage estimated XYZ, restricted to the same seven-frame window",
                        no_depth_model_in_geometric_stage=True,
                        optical_depth_definition="positive camera Z, metres",
                        source_sha256=source,
                    ),
                )
                for p, h in source.items():
                    if sha(p) != h:
                        raise ValueError(
                            "Inference source changed during geometry: " + p
                        )
                seal(out, "depth_predictions.commit.json")
                print(json.dumps(record), flush=True)
                matcher.learned_pair = None
                torch.cuda.empty_cache() if device == "cuda" else None
    return True
