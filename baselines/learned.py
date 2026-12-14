"""Frozen monocular and GPS-aligned models. Run python -m baselines.learned METHOD.

Place upstream checkouts in MRD_ASSETS/sources using these directory names
    UniDepth 8d8cfe4, Metric3D eb5b6fa, MoGe 74fbce0, utils3d 3fab839,
    AerialMetric_code 9bfbf3b, Depth-Anything-3 3d835ec, vggt e30224e.
Use each project's inference dependencies and official weights. Under
MRD_ASSETS/weights use the checkpoint directories in METHODS. da3_multi
requires DA3-LARGE-1.1. da3_metric uses DA3METRIC-LARGE.
"""

import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from mrd.io import (
    BASE,
    SHAPE,
    SOURCES,
    WEIGHTS,
    frames,
    name,
    no_depth_GT,
    rgb,
    save,
    seal,
    sha,
    verify,
    windows,
    write,
)

from .common import save_depth, similarity

METHODS = {
    "unidepth_v2": dict(label="UniDepth V2", images=1, K=True, GPS=False, R=False, checkpoint="unidepth_v2"),
    "metric3d_v2": dict(label="Metric3D V2", images=1, K=True, GPS=False, R=False, checkpoint="metric3d_v2"),
    "da3_metric": dict(label="DA3-Metric", images=1, K=True, GPS=False, R=False, checkpoint="da3_metric"),
    "moge2": dict(label="MoGe2", images=1, K=True, GPS=False, R=False, checkpoint="moge2"),
    "moge2_aerial": dict(
        label="MoGe2-Aerial", images=1, K=True, GPS=False, R=False, checkpoint="moge2_aerial"
    ),
    "vggt_position": dict(
        label="VGGT + Position Alignment", images=7, K=False, GPS=True, R=False, checkpoint="vggt"
    ),
    "da3_large11_position": dict(
        label="DA3-LARGE-1.1 + Position Alignment",
        images=7,
        K=False,
        GPS=True,
        R=False,
        checkpoint="da3_multi",
    ),
}


def intrinsic(view):
    # Documented Blender width-fit pinhole camera, NOT a separately supplied exact K file.
    # Half-size images use pixel-index coordinates; original pixel-centre convention is .5.
    focal_mm = 35.0 if view == "nadir" else 70.0
    f = focal_mm * 6016 / 35.9 / 2
    return np.array([[f, 0, 1503.5], [0, f, 1003.5], [0, 0, 1]], dtype="f4")


def resize_depth(d):
    d = np.asarray(d, dtype="f4").squeeze()
    if d.ndim != 2:
        raise ValueError("Depth must be two-dimensional")
    good = np.isfinite(d) & (d > 0)
    if d.shape != SHAPE:
        weight = cv2.resize(good.astype("f4"), SHAPE[::-1], interpolation=cv2.INTER_LINEAR)
        value = cv2.resize(np.where(good, d, 0), SHAPE[::-1], interpolation=cv2.INTER_LINEAR)
        d = np.where(weight > 0.999, value / weight.clip(0.00001), np.nan)
    return np.where(np.isfinite(d) & (d > 0), d, np.nan).astype("f4")


def result_dir(method, fid):
    return BASE / "predictions" / method / name(fid)


def save_result(method, row, depth, seconds, diagnostics):
    save_depth(method, row, resize_depth(depth), seconds, diagnostics, documented_K=METHODS[method]["K"])


def ready():
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this benchmark")


def load(method):
    """Each process imports exactly one upstream family; checkpoint strictness is audited."""
    start = time.perf_counter()
    info = {}
    if method == "unidepth_v2":
        sys.path.insert(0, str(SOURCES / "UniDepth"))
        from unidepth.models import UniDepthV2

        model = UniDepthV2.from_pretrained(str(WEIGHTS / "unidepth_v2"), strict=True).cuda().eval()
        model.resolution_level = 9

        def predict(images, K):
            tensor = torch.from_numpy(images[0].copy()).permute(2, 0, 1).cuda()
            result = model.infer(tensor, camera=torch.from_numpy(K.copy())[None].cuda())
            return result["depth"][0, 0].float().cpu().numpy(), dict(resolution_level=9)
    elif method == "metric3d_v2":
        model = torch.hub.load(
            str(SOURCES / "Metric3D"), "metric3d_vit_large", source="local", pretrain=False
        )
        checkpoint = torch.load(WEIGHTS / "metric3d_v2/model.pth", map_location="cpu", weights_only=False)
        mismatch = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        # The released checkpoint omits DINO's training-only mask token. Official hub
        # loading uses strict=False; no masked tokens are ever supplied in inference.
        allowed = {"depth_model.encoder.mask_token"}
        if set(mismatch.missing_keys) - allowed or mismatch.unexpected_keys:
            raise ValueError("Metric3D incomplete checkpoint: " + str(mismatch))
        info["checkpoint_missing_unused_parameters"] = mismatch.missing_keys
        info["checkpoint_missing_parameter_reason"] = (
            "released model omits training-only mask_token; unmasked inference does not read it"
        )
        model = model.cuda().eval()

        def predict(images, K):
            image = images[0]
            h, w = image.shape[:2]
            ih, iw = 616, 1064
            scale = min(ih / h, iw / w)
            small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
            ph, pw = ih - small.shape[0], iw - small.shape[1]
            top, left = ph // 2, pw // 2
            small = cv2.copyMakeBorder(
                small, top, ph - top, left, pw - left, cv2.BORDER_CONSTANT, value=[123.675, 116.28, 103.53]
            )
            tensor = torch.from_numpy(small.transpose(2, 0, 1).copy()).float().cuda()
            tensor = (
                tensor - torch.tensor([123.675, 116.28, 103.53], device="cuda")[:, None, None]
            ) / torch.tensor([58.395, 57.12, 57.375], device="cuda")[:, None, None]
            raw, _, _ = model.inference({"input": tensor[None]})
            d = raw.squeeze()[top : ih - (ph - top), left : iw - (pw - left)]
            d = F.interpolate(d[None, None], (h, w), mode="bilinear", align_corners=False)[0, 0]
            d = d * (float(K[0, 0]) * scale / 1000.0)
            # Official metric transform only. Do not clip predictions to an evaluation depth cap.
            return d.float().cpu().numpy(), dict(
                network_shape=[ih, iw],
                canonical_focal_px=1000.0,
                focal_resized_px=float(K[0, 0] * scale),
                posthoc_depth_clipping=False,
            )
    elif method in ("moge2", "moge2_aerial"):
        sys.path[:0] = [
            str(SOURCES / "utils3d"),
            str(SOURCES / ("MoGe" if method == "moge2" else "AerialMetric_code/MoGe")),
        ]
        if method == "moge2":
            from moge.model.v2 import MoGeModel

            checkpoint = torch.load(WEIGHTS / "moge2/model.pt", map_location="cpu", weights_only=True)
            model = MoGeModel(**checkpoint["model_config"])
            model.load_state_dict(checkpoint["model"], strict=True)
            del checkpoint
            model = model.cuda().eval()
        else:
            from moge.scripts.a_infer_lora96_norm import MogeLoRAEngine

            engine = MogeLoRAEngine(
                str(WEIGHTS / "moge2_aerial/model.pt"),
                device="cuda",
                fp16=False,
                lora_rank=96,
                intrinsics_mode="load",
                apply_mask=True,
            )
            model = engine.model

        def predict(images, K):
            x = torch.from_numpy(images[0].copy()).permute(2, 0, 1).float().cuda() / 255.0
            fov = float(np.degrees(2 * np.arctan(images[0].shape[1] / (2 * float(K[0, 0])))))
            result = model.infer(x, resolution_level=9, fov_x=fov, apply_mask=True)
            return result["depth"].float().cpu().numpy(), dict(
                resolution_level=9, fov_x_from_documented_K_deg=fov
            )
    elif method in ("da3_metric", "da3_large11_position"):
        sys.path.insert(0, str(SOURCES / "Depth-Anything-3/src"))
        from depth_anything_3.api import DepthAnything3

        key = "da3_metric" if method == "da3_metric" else "da3_multi"
        if (
            method == "da3_large11_position"
            and sha(WEIGHTS / key / "model.safetensors")
            != "739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64"
        ):
            raise ValueError("Expected DA3-LARGE-1.1")
        model = DepthAnything3.from_pretrained(str(WEIGHTS / key), strict=True).cuda().eval()

        def predict(images, K):
            if method == "da3_metric":
                # DA3-Metric's raw output is canonical depth. Scale by K AFTER its exact resize.
                imgs, ex, intr = model._preprocess_inputs(images, None, K[None], 504, "upper_bound_resize")
                x, _, kin = model._prepare_model_inputs(imgs, None, intr)
                output = model.forward(x, intrinsics=kin, export_feat_layers=[])
                from depth_anything_3.utils.alignment import apply_metric_scaling

                d = apply_metric_scaling(output.depth, kin)[0, 0].float().cpu().numpy()
                return d, dict(
                    processed_shape=list(imgs.shape[-2:]),
                    metric_scale="processed mean focal / 300",
                    K_processed=intr[0].tolist(),
                )
            prediction = model.inference(
                images,
                intrinsics=None,
                extrinsics=None,
                align_to_input_ext_scale=False,
                process_res=504,
                process_res_method="upper_bound_resize",
                ref_view_strategy="first",
                export_dir=None,
            )
            extr = np.asarray(prediction.extrinsics, dtype=float)
            rotations = extr[:, :3, :3]
            translations = extr[:, :3, 3]
            centres = -np.einsum("nji,nj->ni", rotations, translations)
            return np.asarray(prediction.depth, dtype="f4"), dict(
                centres=centres,
                extrinsics=extr,
                intrinsics=np.asarray(prediction.intrinsics),
                processed_shape=list(prediction.depth.shape[-2:]),
            )
    elif method == "vggt_position":
        sys.path.insert(0, str(SOURCES / "vggt"))
        from safetensors.torch import load_file
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        model = VGGT()
        model.load_state_dict(load_file(str(WEIGHTS / "vggt/model.safetensors")), strict=True)
        model = model.cuda().eval()

        def predict(images, K):
            # Same landscape resize as the official crop-mode loader: 518 x round(H/W*518/14)*14.
            # These landscape inputs require no centre crop, so the whole image is retained.
            from PIL import Image

            h = round(images[0].shape[0] * (518 / images[0].shape[1]) / 14) * 14
            x = torch.stack(
                [
                    torch.from_numpy(
                        np.asarray(Image.fromarray(im).resize((518, h), Image.Resampling.BICUBIC)).copy()
                    )
                    .permute(2, 0, 1)
                    .float()
                    / 255.0
                    for im in images
                ]
            ).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(x)
            extr, intr = pose_encoding_to_extri_intri(result["pose_enc"], x.shape[-2:])
            extr = extr[0].float().cpu().numpy()
            intr = intr[0].float().cpu().numpy()
            centres = -np.einsum("nji,nj->ni", extr[:, :3, :3], extr[:, :3, 3])
            d = result["depth"][0, ..., 0].float().cpu().numpy()
            return d, dict(centres=centres, extrinsics=extr, intrinsics=intr, processed_shape=[h, 518])
    else:
        raise ValueError(method)
    model.requires_grad_(False)
    info.update(
        cold_model_load_s=time.perf_counter() - start,
        method=method,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        frozen=True,
        network="official released architecture/weights",
        model_files={
            str(p.relative_to(WEIGHTS)): sha(p)
            for p in (WEIGHTS / METHODS[method]["checkpoint"]).iterdir()
            if p.is_file()
        },
    )
    return predict, info


def run(method, smoke=False):
    ready()
    predict, model_info = load(method)
    out = BASE / ("smoke" if smoke else "predictions") / method
    out.mkdir(parents=True, exist_ok=True)
    write(out / "model_info.json", model_info)
    table = frames()
    records = []
    start = time.perf_counter()
    lookup = table.set_index("frame_id", drop=False)
    with no_depth_GT(), torch.inference_mode():
        if method in ("vggt_position", "da3_large11_position"):
            from functools import lru_cache

            @lru_cache(maxsize=14 if method == "da3_large11_position" else 0)
            def picture(fid):
                return rgb(lookup.loc[fid])

            plan = windows()[:1] if smoke else windows()
            for w in plan:
                unit = out / "windows" / f"{w['window']:03d}"
                targets = [lookup.loc[fid] for fid in w["target_frames"]]
                if not smoke and all(
                    (result_dir(method, row.frame_id) / "predictions.commit.json").exists() for row in targets
                ):
                    for row in targets:
                        verify(result_dir(method, row.frame_id))
                    continue
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                tick = time.perf_counter()
                pictures = [picture(fid) for fid in w["frame_ids"]]
                depths, diag = predict(pictures, None)
                gps = lookup.loc[w["frame_ids"], ["camera_e_m", "camera_n_m", "camera_u_m"]].to_numpy(float)
                try:
                    scale, rot, translation, alignment = similarity(diag["centres"], gps)
                    depths = depths * scale
                    alignment["status"] = "success"
                except ValueError as error:
                    depths = np.full_like(depths, np.nan)
                    rot = np.eye(3)
                    translation = np.zeros(3)
                    alignment = dict(status="rejected", reason=str(error), depth_scale_from_GPS_only=True)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                unit.mkdir(parents=True, exist_ok=True)
                save(
                    unit / "predicted_cameras.npz",
                    centres=diag.pop("centres"),
                    extrinsics=diag.pop("extrinsics"),
                    intrinsics=diag.pop("intrinsics"),
                    GPS_centres=gps,
                    alignment_rotation=rot,
                    alignment_translation=translation,
                )
                write(
                    unit / "record.json",
                    dict(
                        window=w,
                        alignment=alignment,
                        compute_s=seconds,
                        amortized_per_target_s=seconds / len(targets),
                        peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
                        **diag,
                    ),
                )
                seal(unit)
                for row in targets:
                    d = depths[w["frame_ids"].index(row.frame_id)]
                    if smoke:
                        save(out / (name(row.frame_id) + ".npz"), depth_optical_m=resize_depth(d))
                    else:
                        save_result(
                            method,
                            row,
                            d,
                            seconds / len(targets),
                            dict(window=w["window"], alignment=alignment, **diag),
                        )
                print("WINDOW", method, w["window"], alignment, flush=True)
        else:
            rows = list(table.itertuples())
            rows = rows[:1] if smoke else rows
            for row in rows:
                root = result_dir(method, row.frame_id)
                if not smoke and (root / "predictions.commit.json").exists():
                    verify(root)
                    continue
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                tick = time.perf_counter()
                image = rgb(row)
                d, diag = predict([image], intrinsic(row.camera_id))
                torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                diag.update(
                    peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
                    GT_rotation_used=False,
                    K_kind="document-constructed",
                    GT_depth_scale_alignment=False,
                )
                if smoke:
                    save(out / (name(row.frame_id) + ".npz"), depth_optical_m=resize_depth(d))
                else:
                    save_result(method, row, d, seconds, diag)
                records.append(dict(frame_id=row.frame_id, compute_s=seconds, **diag))
                torch.cuda.empty_cache()
    if smoke:
        write(
            out / "success.json",
            dict(method=method, wall_s=time.perf_counter() - start, model_info=model_info, records=records),
        )
        print("SMOKE_OK", method, flush=True)
    else:
        write(
            out / "complete.json",
            dict(method=method, frames=300, wall_s=time.perf_counter() - start, model_info=model_info),
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=list(METHODS))
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    run(a.method, a.smoke)
