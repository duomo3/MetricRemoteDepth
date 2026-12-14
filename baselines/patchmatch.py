"""Official CUDA PatchMatch with native photometric/geometric filtering."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mrd.io import (
    BASE,
    SHAPE,
    VIEWS,
    name,
    no_depth_GT,
    now,
    sha,
    verify,
    windows,
    write,
)
from mrd.io import frames as table

from .common import colmap, save_depth
from .workspace import make


def sparse_range(cm, dense, options):
    rec = cm.Reconstruction(dense / "sparse")
    ranges = []
    support = {}
    for iid in rec.reg_image_ids():
        image = rec.images[iid]
        values = []
        pose = image.cam_from_world()
        for obs in image.points2D:
            if obs.has_point3D():
                depth = float((pose * rec.points3D[obs.point3D_id].xyz)[2])
                if np.isfinite(depth) and depth > 0:
                    values.append(depth)
        values = sorted(values)
        support[image.name] = len(values)
        if values:
            # Same discrete 1/99 percentiles and .75/1.25 expansion as COLMAP4.2.1.
            ranges.append((values[int(len(values) * 0.01)] * 0.75, values[int(len(values) * 0.99)] * 1.25))
    unsupported = [n for n, count in support.items() if not count]
    if unsupported and not ranges:
        raise RuntimeError("No image/GPS sparse evidence for search range")
    if unsupported:
        options.depth_min = min(x[0] for x in ranges)
        options.depth_max = max(x[1] for x in ranges)


def read_depth(path):
    with Path(path).open("rb") as f:
        head = bytearray()
        while head.count(b"&") < 3:
            x = f.read(1)
            if not x:
                raise ValueError("Invalid COLMAP depth header")
            head.extend(x)
        w, h, c = map(int, head.decode().split("&")[:3])
        d = np.fromfile(f, dtype="f4").reshape((w, h, c), order="F").transpose(1, 0, 2).squeeze()
    return d


def run(mode, view, window_id=None, smoke=False, native_batch=False):
    cm = colmap()
    data = table().set_index("frame_id", drop=False)
    plan = [w for w in windows() if w["view"] == view and (window_id is None or w["window"] == window_id)]
    if smoke:
        plan = plan[:1]
    label = "colmap_position_patchmatch" if mode == "colmap" else "fixed_camera_patchmatch_range_fallback_v2"
    if native_batch:
        if mode != "colmap":
            raise ValueError("Native batch requires COLMAP cameras")
        selected = data[data.camera_id.eq(view)]
        ids = selected.frame_id.tolist()
        plan = [dict(window=0, view=view, frame_ids=ids, target_frames=ids, run_id="same-view full batch")]
        label = "colmap_position_patchmatch_native60"
    for w in plan:
        targets = [data.loc[f] for f in w["target_frames"]]
        expected = [
            BASE / ("smoke/predictions" if smoke else "predictions") / label / name(r.frame_id)
            for r in targets
        ]
        if all((p / "predictions.commit.json").exists() for p in expected):
            for p in expected:
                verify(p)
            continue
        source = (
            (BASE / "smoke/cameras" / view if smoke else BASE / "cameras/colmap" / view)
            if mode == "colmap"
            else BASE / "cameras/fixed_metricremote" / view
        )
        if mode == "fixed":
            from .workspace import prepare_fixed

            prepare_fixed(view)
        verify(source, "camera_predictions.commit.json")
        cameras = {
            c["frame_id"]: c for c in json.loads((source / "estimated_cameras.json").read_text())["cameras"]
        }
        by_component = {}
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
                continue
            by_component.setdefault(cameras[row.frame_id]["component"], []).append(row)
        for component, rows in by_component.items():
            tick = time.perf_counter()
            try:
                root = make(mode, view, w, component, smoke, native=native_batch)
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
            dense = root / "dense"
            out = root / "patchmatch"
            out.mkdir(exist_ok=True)
            if not (out / "native_stage.commit.json").exists():
                options = cm.PatchMatchOptions()
                options.max_image_size = 3008
                options.gpu_index = "0"
                options.num_threads = 4
                options.cache_size = 4.0
                options.geom_consistency = True
                if mode == "fixed":
                    sparse_range(cm, dense, options)
                with no_depth_GT():
                    cm.patch_match_stereo(dense, options=options)
                files = {
                    str(p.relative_to(root)): sha(p)
                    for p in (dense / "stereo/depth_maps").glob("*.geometric.bin")
                }
                write(
                    out / "native_stage.commit.json",
                    dict(
                        created_at_utc=now(),
                        depth_GT_accessed=False,
                        files_sha256=files,
                        workspace_sha256=sha(root / "workspace.commit.json"),
                        options=options.todict(),
                        wall_s=time.perf_counter() - tick,
                        source_sha256=sha(__file__),
                        CUDA=True,
                    ),
                )
            stage = json.loads((out / "native_stage.commit.json").read_text())
            for row in rows:
                p = dense / "stereo/depth_maps" / (name(row.frame_id) + ".png.geometric.bin")
                if sha(p) != stage["files_sha256"][str(p.relative_to(root))]:
                    raise ValueError("Raw depth changed")
                d = read_depth(p)
                dest = BASE / "smoke/predictions" / label / name(row.frame_id) if smoke else None
                save_depth(
                    label,
                    row,
                    d,
                    stage["wall_s"] / len(rows),
                    dict(
                        window=w["window"],
                        camera_mode=mode,
                        native_stage=str(out),
                        native_stage_sha256=sha(out / "native_stage.commit.json"),
                        all_registered_window_maps_computed_for_native_consistency=True,
                    ),
                    dest,
                )
            print("PATCHMATCH_WINDOW_COMPLETE", mode, view, w["window"], stage["wall_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["colmap", "fixed"])
    p.add_argument("view", choices=VIEWS)
    p.add_argument("--window", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--native-batch", action="store_true")
    a = p.parse_args()
    run(a.mode, a.view, a.window, a.smoke, a.native_batch)
