"""Frozen GeoDA: independent new alignment, hole-only correction, bitwise anchors."""
import argparse, time, shutil
from dataclasses import asdict
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from .alignment import align, AlignmentConfig
from .local import local_complete, LocalConfig
from geometry.common import *
import sys
import torch.nn.functional as F


@lru_cache(maxsize=1)
def load_prior():
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "third_party/DepthAnythingV2")
    )
    from depth_anything_v2.dpt import DepthAnythingV2
    from depth_anything_v2.util.transform import Resize, NormalizeImage, PrepareForNet

    weight = Path(torch.hub.get_dir()) / "depth_anything_v2_vitl.pth"
    if (
        sha(weight)
        != "a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345"
    ):
        raise ValueError("Expected frozen DA2-Large checkpoint")
    model = DepthAnythingV2(
        encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024]
    )
    model.load_state_dict(
        torch.load(weight, map_location="cpu", weights_only=True), strict=True
    )
    model.eval().requires_grad_(False).cuda()
    transforms = [
        Resize(
            518,
            518,
            resize_target=False,
            keep_aspect_ratio=True,
            ensure_multiple_of=14,
            resize_method="lower_bound",
            image_interpolation_method=cv2.INTER_CUBIC,
        ),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ]
    return model, transforms


@torch.inference_mode()
def prior(fid):
    model, transforms = load_prior()
    sample = {"image": image(fid) / 255.0}
    for tr in transforms:
        sample = tr(sample)
    q = model(torch.from_numpy(sample["image"]).unsqueeze(0).cuda())
    q = (
        F.interpolate(
            q[:, None], size=(2008, 3008), mode="bilinear", align_corners=True
        )[0, 0]
        .cpu()
        .numpy()
    )
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite DA2 prediction")
    return q.astype("f4")


def run_strip(tag, device="cuda", frame_id=None):
    table = frames()
    table = table[table.run_id.str.replace(":", "_", regex=False).eq(tag)]
    if frame_id:
        table = table[table.frame_id.eq(frame_id)]
    cfg = LocalConfig()
    global_cfg = AlignmentConfig()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    sources = source_hashes()
    with prediction_inputs_only():
        for row in table.itertuples():
            name = row.frame_id.split(":")[-1]
            q = None
            rgb = None
            for variant in VARIANTS:
                out = OUT / "completion" / variant / name
                out.mkdir(parents=True, exist_ok=True)
                if (out / "completion_predictions.commit.json").exists():
                    verified(out, "completion_predictions.commit.json")
                    continue
                geometry = OUT / "geometry" / variant / name
                gc = verified(geometry, "depth_predictions.commit.json")
                with np.load(geometry / "geometry.npz", allow_pickle=False) as z:
                    d = z["depth_optical_m"].copy()
                    quality = z["confidence"].astype("f4")
                    count = z["reference_count"].copy()
                observed = np.isfinite(d) & (d > 0)
                start = time.perf_counter()
                reason = ""
                diag = {}
                global_s = local_s = 0.0
                if observed.any():
                    if q is None:
                        q = prior(row.frame_id)
                        rgb = image(row.frame_id)
                    try:
                        t = time.perf_counter()
                        base, _, _, gd = align(
                            q, d, quality, count, variant="G11", config=global_cfg
                        )
                        global_s = time.perf_counter() - t
                        savez(out / "global_metric.npz", depth_optical_m=base)
                        t = time.perf_counter()
                        product, diag = local_complete(
                            base, d, quality, count, rgb, device=device, config=cfg
                        )
                        torch.cuda.synchronize() if device == "cuda" else None
                        local_s = time.perf_counter() - t
                        diag["global_alignment"] = gd
                    except ValueError as error:
                        reason = str(error)
                        product = dict(
                            depth_optical_m=d,
                            valid_mask=observed,
                            depth_source=observed.astype("u1"),
                        )
                        diag = dict(fallback="geometry_only", reason=reason)
                else:
                    reason = "no_geometric_anchors"
                    product = dict(
                        depth_optical_m=d,
                        valid_mask=observed,
                        depth_source=observed.astype("u1"),
                    )
                output = product["depth_optical_m"]
                if not np.array_equal(
                    output[observed].view("u4"), d[observed].view("u4")
                ):
                    raise AssertionError("MetricRemote Depth changed a geometric anchor")
                if not np.all(product["depth_source"][observed] == 1):
                    raise AssertionError("Geometric provenance changed")
                savez(out / "depth.npz", **product)
                write(out / "diagnostics.json", diag)
                write(
                    out / "frame_result.json",
                    dict(
                        frame_id=row.frame_id,
                        variant=variant,
                        status="success" if not reason else "geometry_only_fallback",
                        reason=reason,
                        valid_pixels=int(np.isfinite(output).sum()),
                        total_pixels=d.size,
                        coverage=float(np.isfinite(output).mean()),
                        original_geometry_pixels=int(observed.sum()),
                        changed_geometry_pixels=0,
                        global_alignment_s=global_s,
                        local_solver_s=local_s,
                        wall_s=time.perf_counter() - start,
                    ),
                )
                write(
                    out / "protocol.json",
                    dict(
                        GT_accessed=False,
                        method="MetricRemote Depth",
                        completion_core="frozen GeoDA G11-2",
                        variant=variant,
                        geometric_commit_sha256=gc,
                        global_config=asdict(global_cfg),
                        local_config=asdict(cfg),
                        original_geometry_preserved_bitwise=True,
                        relative_DA2_prior_reused=False,
                        new_metric_alignment=True,
                        input_geometry="this experiment image/GPS geometry; no GT anchors",
                        source_sha256=sources,
                        provenance={
                            "1": "geometric triangulation",
                            "3": "weak-support model fallback",
                            "4": "locally corrected model holes",
                        },
                        timing="global metric alignment plus local propagation; image-only DA2 forward excluded",
                    ),
                )
                for p, h in sources.items():
                    if sha(p) != h:
                        raise ValueError("Completion source changed: " + p)
                seal(out, "completion_predictions.commit.json")
                print(name, variant, "MetricRemote Depth", reason or "success", flush=True)
                torch.cuda.empty_cache() if device == "cuda" else None
