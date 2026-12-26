from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, zipfile
import numpy as np


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(p, value):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str))
    tmp.replace(p)


def seal(folder, name="completion_predictions.commit.json", **metadata):
    folder = Path(folder)
    files = {
        str(p.relative_to(folder)): sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != name and not p.name.endswith(".tmp")
    }
    write(
        folder / name,
        dict(GT_accessed=False, files_sha256=files, created_at_utc=now(), **metadata),
    )
    return sha(folder / name)


def verified(folder, name="completion_predictions.commit.json"):
    folder = Path(folder).resolve()
    cp = folder / name
    value = json.loads(cp.read_text())
    for rel, h in value["files_sha256"].items():
        p = (folder / rel).resolve()
        if not p.is_relative_to(folder) or sha(p) != h:
            raise ValueError("Commit mismatch: " + str(p))
    return sha(cp)


def savez(path, **arrays):
    """Float32 depth unchanged; fast lossless compression for native-size maps."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as z:
        for key, array in arrays.items():
            with z.open(key + ".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asarray(array), allow_pickle=False)
    tmp.replace(path)


import builtins, os, cv2, pandas as pd
from contextlib import contextmanager

BASE = Path(os.environ.get("MRD_OUTPUT", "."))


def frames():
    return pd.read_csv(BASE / "frames.csv")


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
        if isinstance(path, (str, Path)) and not any(
            x in str(mode) for x in ["w", "a", "x"]
        ):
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
                    p.suffix.lower()
                    in [
                        ".exr",
                        ".obj",
                        ".blend",
                        ".fbx",
                        ".glb",
                        ".ply",
                        ".safetensors",
                    ]
                    and not new_output_cloud
                )
                or any(part in p.parts for part in ["sealed_gt", "3D"])
                or (p.name == "cameras.npz" and not new_output_camera)
            ):
                raise AssertionError(
                    "Historical camera/GT/evaluation forbidden in depth inference"
                )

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


@contextmanager
def prediction_inputs_only():
    old, old_path, old_imread = builtins.open, Path.open, cv2.imread

    def check(path, mode="r"):
        if not isinstance(path, (str, Path)) or any(c in str(mode) for c in "wax"):
            return
        p = Path(path)
        if (
            p.suffix.lower() in [".exr", ".obj", ".blend", ".fbx", ".glb"]
            or any(c in p.parts for c in ["sealed_gt", "labels_20261204"])
            or p.name in ["target_positions.csv", "cameras.csv"]
        ):
            raise AssertionError(
                "Evaluation input forbidden in global alignment: " + str(p)
            )

    def guarded(path, mode="r", *a, **kw):
        check(path, mode)
        return old(path, mode, *a, **kw)

    def guarded_path(path, mode="r", *a, **kw):
        check(path, mode)
        return old_path(path, mode, *a, **kw)

    def guarded_image(path, *a, **kw):
        check(path)
        return old_imread(path, *a, **kw)

    try:
        builtins.open, Path.open, cv2.imread = guarded, guarded_path, guarded_image
        yield
    finally:
        builtins.open, Path.open, cv2.imread = old, old_path, old_imread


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
                    window=len(windows) + 1,
                    camera_id=camera,
                    run_id=run,
                    frame_ids=list(key),
                    target_frames=[],
                )
            windows[key]["target_frames"].append(fid)
            rows.append(
                dict(
                    frame_id=fid,
                    camera_id=camera,
                    run_id=run,
                    window=windows[key]["window"],
                )
            )
    return list(windows.values()), rows
