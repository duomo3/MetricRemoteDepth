"""Official MVSFormer++ backbone/head and official dynamic depth filtering."""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from mrd.io import (
    BASE,
    SHAPE,
    SOURCES,
    VIEWS,
    WEIGHTS,
    name,
    no_depth_GT,
    now,
    save,
    sha,
    verify,
    windows,
    write,
)
from mrd.io import frames as table

from .common import colmap, save_depth
from .workspace import make, prepare_fixed


def checkpoint():
    folder = WEIGHTS / "MVSFormerPlusPlus"
    return folder / "tnt_ckpt/model_best.pth"


def load():
    import torch

    fraction = float(os.environ.get("MRD_CUDA_MEMORY_FRACTION", "0.62"))
    torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    repo = SOURCES / "MVSFormerPlusPlus"
    sys.path.insert(0, str(repo))
    # Trust only the explicitly supplied official checkpoint; its SHA is recorded.
    path = checkpoint()
    obj = torch.load(path, map_location="cpu", weights_only=False)
    config_file = path.parent / "config.json"
    config = json.loads(config_file.read_text()) if config_file.exists() else obj.get("config")
    if config is not None and hasattr(config, "config"):
        config = config.config
    if config is None:
        config = json.loads((repo / "config/mvsformer++.json").read_text())
    config = copy.deepcopy(dict(config))
    config["arch"]["args"]["vit_path"] = ""
    from models.networks.DINOv2_mvsformer_model import DINOv2MVSNet

    model = DINOv2MVSNet(config["arch"]["args"])
    state = obj["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items() if "pe_dict" not in k}
    model.load_state_dict(state, strict=True)
    model = model.eval().requires_grad_(False).cuda()
    from misc import fusion

    info = dict(
        checkpoint=str(path),
        checkpoint_sha256=sha(path),
        strict=True,
        CUDA_allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "default"),
        CUDA_memory_fraction=fraction,
        config=config,
        network="official unchanged MVSFormer++ architecture and released parameters",
        RGB_size=[3008, 2008],
        network_size=[3008, 2048],
        padding="40 rows at bottom, normalized RGB zero",
        depth_planes=192,
        temperatures=[5, 5, 5, 1],
        filter="official misc.fusion dynamic filter; confidence>.5, dist_base4, rel_diff_base1300",
        cameras="COLMAP pixel-centre convention retained as in official colmap2mvsnet.py",
        depth_range="estimated sparse points only, 1/99 percentiles expanded by .8/1.2, never GT",
        no_training_or_GT_alignment=True,
    )
    return model, fusion, info


def run(mode, view, window_id=None, smoke=False):
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(4)
    torch.manual_seed(42)
    cv2.setNumThreads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, fusion, info = load()
    label = "colmap_position_mvsformerpp" if mode == "colmap" else "fixed_camera_mvsformerpp"
    write(BASE / "models" / label / "model_info.json", info)
    data = table().set_index("frame_id", drop=False)
    source = (
        (BASE / "smoke/cameras" / view if smoke else BASE / "cameras/colmap" / view)
        if mode == "colmap"
        else prepare_fixed(view)
    )
    verify(source, "camera_predictions.commit.json")
    cameras = {
        c["frame_id"]: c for c in json.loads((source / "estimated_cameras.json").read_text())["cameras"]
    }
    plan = [w for w in windows() if w["view"] == view and (window_id is None or w["window"] == window_id)]
    if smoke:
        plan = plan[:1]
    cm = colmap()
    by_stem = {name(fid): c for fid, c in cameras.items()}
    for w in plan:
        targets = [data.loc[f] for f in w["target_frames"]]
        if not smoke and all(
            (BASE / "predictions" / label / name(r.frame_id) / "predictions.commit.json").exists()
            for r in targets
        ):
            for row in targets:
                verify(BASE / "predictions" / label / name(row.frame_id))
            continue
        components = {}
        for row in targets:
            if row.frame_id not in cameras:
                dest = BASE / "smoke/predictions" / label / name(row.frame_id) if smoke else None
                save_depth(
                    label,
                    row,
                    np.full(SHAPE, np.nan, "f4"),
                    0.0,
                    dict(reason="camera_not_registered_or_unverified"),
                    dest,
                )
            else:
                components.setdefault(cameras[row.frame_id]["component"], []).append(row)
        for component, rows in components.items():
            try:
                root = make(mode, view, w, component, smoke)
            except ValueError as error:
                if str(error) != "fewer_than_three_registered_window_cameras":
                    raise
                for row in rows:
                    dest = BASE / "smoke/predictions" / label / name(row.frame_id) if smoke else None
                    save_depth(
                        label,
                        row,
                        np.full(SHAPE, np.nan, "f4"),
                        0.0,
                        dict(reason=str(error), window=w["window"]),
                        dest,
                    )
                continue
            out = root / "mvsformer"
            out.mkdir(exist_ok=True)
            proto = json.loads((root / "protocol.json").read_text())
            refs = proto["references"]
            names = proto["registered_images"]
            rec = cm.Reconstruction(root / "dense/sparse")
            cam = {}
            for iid in rec.reg_image_ids():
                im = rec.images[iid]
                x = np.zeros((2, 4, 4), dtype="f4")
                x[0] = np.eye(4)
                x[0, :3] = im.cam_from_world().matrix()
                x[1, :3, :3] = rec.cameras[im.camera_id].calibration_matrix()
                cam[im.name] = x
            tick = time.perf_counter()
            with no_depth_GT(), torch.inference_mode():
                if not (out / "native_stage.commit.json").exists():
                    raw = out / "raw"
                    raw.mkdir(exist_ok=True)
                    for n in names:
                        p = raw / (Path(n).stem + ".npz")
                        if p.exists():
                            continue
                        chosen = [n, *refs[n]]
                        while len(chosen) < 5:
                            chosen.append(chosen[-1])
                        images = []
                        projections = []
                        for c in chosen:
                            image = cv2.cvtColor(
                                cv2.imread(str(root / "dense/images" / c)), cv2.COLOR_BGR2RGB
                            )
                            tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float().cuda() / 255.0
                            tensor = (
                                tensor - tensor.new_tensor([0.485, 0.456, 0.406])[:, None, None]
                            ) / tensor.new_tensor([0.229, 0.224, 0.225])[:, None, None]
                            tensor = F.pad(tensor, (0, 0, 0, 40), value=0.0)
                            images.append(tensor)
                            projections.append(cam[c])
                        im = torch.stack(images)[None]
                        base = np.stack(projections)
                        proj = {}
                        for stage, scale in enumerate([1 / 8, 1 / 4, 1 / 2, 1], 1):
                            x = base.copy()
                            x[:, 1, :2] *= scale
                            proj[f"stage{stage}"] = torch.from_numpy(x[None]).cuda()
                        camera_record = by_stem[Path(n).stem]
                        lo, hi = camera_record["depth_min_m"], camera_record["depth_max_m"]
                        if not 0 < lo < hi:
                            raise ValueError("Invalid image-derived depth search range")
                        values = torch.linspace(lo, hi, 192, device="cuda")[None]
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        torch.cuda.reset_peak_memory_stats()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            result = model(im, proj, values, tmp=[5.0, 5.0, 5.0, 1.0])
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - start
                        d = result["refined_depth"][0, :2008, :3008].float().cpu().numpy()
                        confidence = result["photometric_confidence"][0, :2008, :3008].float().cpu().numpy()
                        save(p, depth_optical_m=d, confidence=confidence)
                        write(
                            p.with_suffix(".json"),
                            dict(
                                image=n,
                                model_s=elapsed,
                                depth_min_m=lo,
                                depth_max_m=hi,
                                peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
                                references=chosen[1:],
                            ),
                        )
                        del im, images, proj, result
                        torch.cuda.empty_cache()
                    files = {str(p.relative_to(out)): sha(p) for p in raw.glob("*") if p.is_file()}
                    write(
                        out / "native_stage.commit.json",
                        dict(
                            created_at_utc=now(),
                            depth_GT_accessed=False,
                            files_sha256=files,
                            wall_s=time.perf_counter() - tick,
                            model_info=info,
                            source_sha256=sha(__file__),
                            workspace_sha256=sha(root / "workspace.commit.json"),
                        ),
                    )
                stage = json.loads((out / "native_stage.commit.json").read_text())
                for row in rows:
                    n = name(row.frame_id) + ".png"
                    neighbors = refs[n]
                    ds = []
                    for c in [n, *neighbors]:
                        p = out / "raw" / (Path(c).stem + ".npz")
                        if sha(p) != stage["files_sha256"][str(p.relative_to(out))]:
                            raise ValueError("MVSFormer raw depth changed")
                        with np.load(p, allow_pickle=False) as z:
                            ds.append((z["depth_optical_m"].copy(), z["confidence"].copy()))
                    ref = torch.as_tensor(ds[0][0][None, None], device="cuda")
                    src = torch.as_tensor(np.stack([d for d, c in ds[1:]])[None, :, None], device="cuda")
                    refcam = torch.as_tensor(cam[n][None], device="cuda")
                    srccam = torch.as_tensor(np.stack([cam[c] for c in neighbors])[None], device="cuda")
                    reproj = fusion.get_reproj_dynamic(ref, src, refcam, srccam)
                    masks, mask = fusion.vis_filter_dynamic(ref, reproj, dist_base=4, rel_diff_base=1300)
                    reproj_depth = reproj[:, :, -1].clone()
                    reproj_depth[~mask.squeeze(2)] = 0
                    count = mask.sum(dim=1)
                    counts = masks.sum(dim=1)
                    averaged = (reproj_depth.sum(dim=1, keepdim=True) + ref) / (count + 1)
                    good = count >= len(neighbors) + 1
                    for i in range(2, len(neighbors) + 1):
                        good |= counts[:, i - 2 : i - 1] >= i
                    good &= torch.as_tensor(ds[0][1][None, None] > 0.5, device="cuda")
                    final = torch.where(good, averaged, float("nan"))[0, 0].float().cpu().numpy()
                    dest = BASE / "smoke/predictions" / label / name(row.frame_id) if smoke else None
                    save_depth(
                        label,
                        row,
                        final,
                        stage["wall_s"] / len(rows),
                        dict(
                            window=w["window"],
                            camera_mode=mode,
                            native_stage=str(out),
                            native_stage_sha256=sha(out / "native_stage.commit.json"),
                            filter="official dynamic depth averaging and acceptance",
                        ),
                        dest,
                    )
                    del ref, src, refcam, srccam, reproj, masks, mask, averaged
                    torch.cuda.empty_cache()
            print("MVSFORMER_WINDOW_COMPLETE", mode, view, w["window"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["colmap", "fixed"])
    p.add_argument("view", choices=VIEWS)
    p.add_argument("--window", type=int)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.mode, a.view, a.window, a.smoke)
