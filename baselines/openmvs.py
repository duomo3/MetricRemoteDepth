"""Official OpenMVS v2.4.0 dense depths from sealed estimated cameras."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from mrd.io import BASE, SHAPE, SOURCES, VIEWS, name, now, sha, verify, windows, write
from mrd.io import frames as table

from .common import save_depth
from .workspace import make, prepare_fixed


def command(binary, args):
    return [binary, *map(str, args)]


def run(mode, view, window_id=None, smoke=False):
    data = table().set_index("frame_id", drop=False)
    plan = [w for w in windows() if w["view"] == view and (window_id is None or w["window"] == window_id)]
    if smoke:
        plan = plan[:1]
    label = (
        "colmap_position_openmvs_sparseinit_v2" if mode == "colmap" else "fixed_camera_openmvs_sparseinit_v2"
    )
    source = (
        (BASE / "smoke/cameras" / view if smoke else BASE / "cameras/colmap" / view)
        if mode == "colmap"
        else prepare_fixed(view)
    )
    verify(source, "camera_predictions.commit.json")
    cameras = {
        c["frame_id"]: c for c in json.loads((source / "estimated_cameras.json").read_text())["cameras"]
    }
    sys.path.insert(0, str(SOURCES / "OpenMVS/scripts/python"))
    from MvsUtils import loadDMAP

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
            dense = root / "dense"
            out = root / "openmvs_sparseinit_v2"
            out.mkdir(exist_ok=True)
            tick = time.perf_counter()
            if not (out / "native_stage.commit.json").exists():
                # OpenMVS2.4 skips SelectNeighborViews (which also populates
                # sparse depth points) when neighbors are preloaded. Import
                # only cameras/tracks/images, without COLMAP's stereo config,
                # and let native view selection collect sparse observations.
                # Native selection remains limited to this seven-frame subset.
                import_root = out / "colmap_sparse_input"
                (import_root / "sparse").mkdir(parents=True, exist_ok=True)
                for p in (dense / "sparse").glob("*"):
                    if p.is_file():
                        shutil.copy2(p, import_root / "sparse" / p.name)
                importer = command(
                    "InterfaceCOLMAP",
                    [
                        "-i",
                        import_root,
                        "-o",
                        out / "scene.mvs",
                        "--image-folder",
                        dense / "images",
                        "-w",
                        out,
                        "--archive-type",
                        "2",
                    ],
                )
                estimate = command(
                    "DensifyPointCloud",
                    [
                        "-i",
                        out / "scene.mvs",
                        "-o",
                        out / "scene_dense.mvs",
                        "-w",
                        out,
                        "--archive-type",
                        "2",
                        "--max-threads",
                        "12",
                        "--resolution-level",
                        "0",
                        "--max-resolution",
                        "3008",
                        "--number-views",
                        "4",
                        "--number-views-fuse",
                        "2",
                        "--fusion-mode",
                        "1",
                    ],
                )
                with (out / "import.log").open("w") as f:
                    subprocess.run(importer, stdout=f, stderr=subprocess.STDOUT, check=True, cwd=out)
                with (out / "estimate.log").open("w") as f:
                    subprocess.run(estimate, stdout=f, stderr=subprocess.STDOUT, check=True, cwd=out)
                paths = sorted(out.glob("*.dmap"))
                by_name = {}
                for p in paths:
                    raw = loadDMAP(str(p))
                    if raw is None:
                        raise ValueError("Invalid native DMAP")
                    if raw["depth_map"].shape != SHAPE:
                        raise ValueError("OpenMVS changed the native pixel grid")
                    if np.isclose(raw["depth_min"], 0.1) and np.isclose(raw["depth_max"], 100.0):
                        raise ValueError("OpenMVS default depth range: sparse initialization failed")
                    by_name[Path(raw["file_name"]).name] = p.name
                write(out / "depth_index.json", by_name)
                files = [
                    *paths,
                    out / "depth_index.json",
                    out / "import.log",
                    out / "estimate.log",
                    out / "scene.mvs",
                ]
                write(
                    out / "native_stage.commit.json",
                    dict(
                        created_at_utc=now(),
                        depth_GT_accessed=False,
                        files_sha256={p.name: sha(p) for p in files},
                        wall_s=time.perf_counter() - tick,
                        workspace_sha256=sha(root / "workspace.commit.json"),
                        source_sha256=sha(__file__),
                        importer_command=importer,
                        depth_command=estimate,
                        hardware="CPU, 12 threads; official Linux release has no CUDA option",
                        native_depth_map_with_geometric_iterations=True,
                        extra_completion=False,
                        native_maps_computed=len(by_name),
                        reference_selection="native sparse-point-based selection, up to4 within same seven-frame subset",
                        depth_initialization="native estimated sparse points; no preloaded neighbors; never GT",
                        fixes_invalid_variant="original preloaded-neighbor variant skipped sparse-point collection and used default0.1..100m; retained for diagnostics only",
                    ),
                )
            stage = json.loads((out / "native_stage.commit.json").read_text())
            index = json.loads((out / "depth_index.json").read_text())
            for row in rows:
                if name(row.frame_id) + ".png" not in index:
                    dest = BASE / "smoke/predictions" / label / name(row.frame_id) if smoke else None
                    save_depth(
                        label,
                        row,
                        np.full(SHAPE, np.nan, "f4"),
                        stage["wall_s"] / len(rows),
                        dict(
                            reason="native_OpenMVS_reference_selection_produced_no_depth_map",
                            window=w["window"],
                            camera_mode=mode,
                            native_stage=str(out),
                            native_stage_sha256=sha(out / "native_stage.commit.json"),
                        ),
                        dest,
                    )
                    continue
                p = out / index[name(row.frame_id) + ".png"]
                if sha(p) != stage["files_sha256"][p.name]:
                    raise ValueError("Native depth changed")
                raw = loadDMAP(str(p))
                dest = BASE / "smoke/predictions" / label / name(row.frame_id) if smoke else None
                save_depth(
                    label,
                    row,
                    raw["depth_map"],
                    stage["wall_s"] / len(rows),
                    dict(
                        window=w["window"],
                        camera_mode=mode,
                        native_stage=str(out),
                        native_stage_sha256=sha(out / "native_stage.commit.json"),
                        raw_dmap_sha256=sha(p),
                        depth_source="native OpenMVS DMAP, not mesh rendering",
                        CPU_threads=12,
                    ),
                    dest,
                )
            print("OPENMVS_WINDOW_COMPLETE", mode, view, w["window"], stage["wall_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["colmap", "fixed"])
    p.add_argument("view", choices=VIEWS)
    p.add_argument("--window", type=int)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.mode, a.view, a.window, a.smoke)
