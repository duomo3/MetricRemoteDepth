import builtins
import hashlib
import json
import os
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

BASE = Path(os.environ.get("MRD_WORK", "work")).resolve()
ASSETS = Path(os.environ.get("MRD_ASSETS", "assets")).resolve()
SOURCES = ASSETS / "sources"
WEIGHTS = ASSETS / "weights"
VIEWS = ("nadir", "left", "right", "forward", "backward")
SHAPE = (2008, 3008)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False, default=str))
    tmp.replace(p)


def save(p, **arrays):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for k, v in arrays.items():
            with z.open(k + ".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asarray(v), allow_pickle=False)
    tmp.replace(p)


def seal(folder, filename="predictions.commit.json", **extra):
    folder = Path(folder)
    files = {
        str(p.relative_to(folder)): sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and not p.name.endswith((".commit.json", ".tmp"))
    }
    record = dict(created_at_utc=now(), depth_GT_accessed=False, files_sha256=files)
    record.update(extra)
    write(folder / filename, record)
    return sha(folder / filename)


def verify(folder, filename="predictions.commit.json"):
    folder = Path(folder).resolve()
    cp = folder / filename
    record = json.loads(cp.read_text())
    if record.get("depth_GT_accessed") is not False or not record.get("files_sha256"):
        raise RuntimeError("Invalid inference seal")
    for rel, h in record["files_sha256"].items():
        p = (folder / rel).resolve()
        p.relative_to(folder)
        if sha(p) != h:
            raise RuntimeError("SHA mismatch: " + str(p))
    return sha(cp)


def frames():
    verify(BASE / "inputs", "inputs.commit.json")
    return pd.read_csv(BASE / "inputs/frames.csv", keep_default_na=False)


def windows():
    return json.loads((BASE / "inputs/windows.json").read_text())


def name(fid):
    return fid.split(":")[-1]


def rgb(row):
    p = Path(row.image_path)
    if sha(p) != row.image_sha256:
        raise ValueError("RGB identity mismatch: " + str(p))
    bgr = cv2.imread(str(p))
    if bgr is None or bgr.shape[:2] != (4016, 6016):
        raise ValueError("Unexpected original image")
    return cv2.cvtColor(cv2.resize(bgr, (3008, 2008), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


@contextmanager
def no_depth_GT():
    old, oldpath = builtins.open, Path.open

    def check(p, mode):
        if not isinstance(p, (str, Path)) or any(x in str(mode) for x in "wax"):
            return
        q = Path(p)
        if (
            q.suffix.lower() in (".exr", ".obj", ".blend", ".fbx", ".ply")
            or any(x in q.parts for x in ("sealed_gt", "labels_20261204", "evaluation", "3D"))
            or q.name in ("targets.csv", "cameras.csv", "camera_observations.csv")
        ):
            raise AssertionError("Forbidden inference input: " + str(p))

    def op(p, mode="r", *a, **k):
        check(p, mode)
        return old(p, mode, *a, **k)

    def pp(p, mode="r", *a, **k):
        check(p, mode)
        return oldpath(p, mode, *a, **k)

    try:
        builtins.open, Path.open = op, pp
        yield
    finally:
        builtins.open, Path.open = old, oldpath


def prediction_guard(path):
    if isinstance(path, (str, Path)):
        p = Path(path)
        if "sealed_gt" in p.parts or p.name in [
            "target_positions.csv",
            "gcp_list.csv",
            "cameras.csv",
            "evaluation.json",
            "per_sample_errors.csv",
            "height_evaluation.json",
        ]:
            raise AssertionError("GT/recorded pose file forbidden in prediction")


@contextmanager
def inference_only(output_dir=None):
    original, original_path = builtins.open, Path.open

    def check(path, mode):
        prediction_guard(path)
        if isinstance(path, (str, Path)) and not any(x in str(mode) for x in ["w", "a", "x"]):
            p = Path(path)
            new_output_camera = (
                p.name == "cameras.npz"
                and output_dir is not None
                and p.resolve().is_relative_to(Path(output_dir).resolve())
            )
            new_output_cloud = (
                p.suffix.lower() == ".ply"
                and output_dir is not None
                and p.resolve().is_relative_to(Path(output_dir).resolve())
            )
            if (
                "errors" in p.parts
                or "results" in p.parts
                or p.name.endswith("_errors.csv")
                or p.name
                in [
                    "calibration.json",
                    "targets.csv",
                    "camera_observations.csv",
                    "cameras.csv",
                    "cameras.tsv",
                ]
                or (
                    p.suffix.lower() in [".exr", ".obj", ".blend", ".fbx", ".glb", ".ply", ".safetensors"]
                    and not new_output_cloud
                )
                or any(part in p.parts for part in ["sealed_gt", "3D"])
                or (p.name == "cameras.npz" and not new_output_camera)
            ):
                raise AssertionError("Historical camera/GT/evaluation forbidden in depth inference")

    def guarded(path, mode="r", *a, **k):
        check(path, mode)
        return original(path, mode, *a, **k)

    def guarded_path(path, mode="r", *a, **k):
        check(path, mode)
        return original_path(path, mode, *a, **k)

    try:
        builtins.open, Path.open = guarded, guarded_path
        yield
    finally:
        builtins.open, Path.open = original, original_path


def select_references(current, total, maximum):
    """Alternate nearest left/right frames, allowing strip boundary fallbacks."""
    result = []
    for offset in range(1, total):
        for index in [current - offset, current + offset]:
            if 0 <= index < total:
                result.append(index)
    return result[:maximum]


def window_plan(table):
    """Paper's clamped centred window; every pixel/frame replaces a target."""
    windows = {}
    rows = []
    for (camera, run), group in table.groupby(["camera_id", "run_id"], sort=True):
        ids = group.sort_values("index_in_run").frame_id.tolist()
        for index, fid in enumerate(ids):
            start = max(0, min(index - 7 // 2, len(ids) - 7))
            key = tuple(ids[start : start + 7])
            if len(key) != 7:
                raise ValueError("Fewer than seven same-strip frames")
            if key not in windows:
                windows[key] = dict(
                    window=len(windows) + 1, view=camera, run_id=run, frame_ids=list(key), target_frames=[]
                )
            windows[key]["target_frames"].append(fid)
            rows.append(dict(frame_id=fid, camera_id=camera, run_id=run, window=windows[key]["window"]))
    return list(windows.values()), rows


def prepare(manifest):
    columns = [
        "frame_id",
        "camera_id",
        "run_id",
        "index_in_run",
        "image_path",
        "image_sha256",
        "camera_e_m",
        "camera_n_m",
        "camera_u_m",
    ]
    table = pd.read_csv(manifest, usecols=columns)
    table = table[table.camera_id.isin(VIEWS)].sort_values(["camera_id", "run_id", "index_in_run"]).copy()
    if (
        len(table) != 300
        or table.frame_id.duplicated().any()
        or not table.groupby("camera_id").size().eq(60).all()
    ):
        raise ValueError("Expected 60 unique frames for each of five views")
    if not np.isfinite(table[columns[-3:]].to_numpy(float)).all():
        raise ValueError("Invalid camera position")
    import re

    for key in ("frame_id", "run_id"):
        if not all(re.fullmatch(r"[a-zA-Z0-9_-]+(?::[a-zA-Z0-9_-]+)*", v) for v in table[key]):
            raise ValueError("Unsafe input ID")
    if table.frame_id.map(name).duplicated().any():
        raise ValueError("Duplicate output names")
    for _, group in table.groupby(["camera_id", "run_id"]):
        if group.index_in_run.tolist() != list(range(10)):
            raise ValueError("Expected ten ordered frames per strip")
    table.image_path = table.image_path.map(lambda p: str((manifest.parent / p).resolve()))
    for row in table.itertuples():
        if sha(row.image_path) != row.image_sha256:
            raise ValueError("Image mismatch: " + row.frame_id)
    out = BASE / "inputs"
    out.mkdir(parents=True, exist_ok=False)
    table.to_csv(out / "frames.csv", index=False)
    write(out / "windows.json", window_plan(table)[0])
    seal(out, "inputs.commit.json")


def source_hashes():
    return {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
