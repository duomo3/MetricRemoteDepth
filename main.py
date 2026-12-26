"""MetricRemote Depth. One physical camera per invocation."""
import argparse, os, sys, subprocess, json
from pathlib import Path
import pandas as pd
import numpy as np
from utils import sha, verified, write, prediction_guard

ROOT = Path(__file__).resolve().parent
GPS = ["camera_e_m", "camera_n_m", "camera_u_m"]
VIEWS = ("nadir", "left", "right", "forward", "backward")


def manifest(path, view):
    table = pd.read_csv(path, dtype={"run_id": str}, keep_default_na=False)
    required = {"image_path", "run_id", "index_in_run", *GPS}
    if set(table.columns) != required or table.empty:
        raise ValueError("Use only these CSV columns: " + ", ".join(sorted(required)))
    if table.run_id.eq("").any() or not np.isfinite(table[GPS].to_numpy(float)).all():
        raise ValueError("Invalid strip or ENU coordinates")
    table["index_in_run"] = pd.to_numeric(table.index_in_run)
    table = table.sort_values(["run_id", "index_in_run"]).reset_index(drop=True)
    table["strip_name"] = table.run_id
    table["camera_id"] = view
    for i, (_, g) in enumerate(table.groupby("strip_name", sort=True)):
        if (
            len(g) < 7
            or not g.index_in_run.is_unique
            or not np.isfinite(g.index_in_run).all()
        ):
            raise ValueError("Each strip needs at least seven uniquely ordered frames")
        table.loc[g.index, "run_id"] = f"s{i:04d}"
        table.loc[g.index, "index_in_run"] = np.arange(len(g))
    table["frame_id"] = [f"f{i:06d}" for i in range(len(table))]
    paths = [(path.parent / p).resolve(strict=True) for p in table.image_path]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate image")
    for p in paths:
        prediction_guard(p)
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
            raise ValueError(p)
    table["image_path"] = list(map(str, paths))
    table["image_sha256"] = [sha(p) for p in paths]
    table["image_width"] = 6016
    table["image_height"] = 4016
    return table


def worker(stage, tag, frame):
    from utils import frames, BASE
    import torch

    weights = Path(os.environ["MRD_WEIGHTS"])
    torch.hub.set_dir(str(weights))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if stage == "frontend":
        from models.frontend import generate

        generate(
            frames(), os.environ["MRD_VIEW"], weights / "segformer", BASE / "features"
        )
    elif stage == "camera":
        from camera.solve import run

        run()
    elif stage == "matching":
        from geometry.matching import run

        f = frames()
        run(tag, [frame] if frame else f[f.run_id == tag].frame_id.tolist())
    elif stage == "geometry":
        from geometry.depth import run_strip

        run_strip(tag, frame_id=frame or None)
    elif stage == "completion":
        from completion.run import run_strip

        run_strip(tag, frame_id=frame or None)


def main():
    if not __debug__:
        raise RuntimeError("Validation requires Python without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--view", choices=VIEWS, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--frame",
        type=int,
        help="Only predict this zero-based sorted row. Solve cameras using the full batch.",
    )
    args = p.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError("Choose a fresh output directory")
    table = manifest(args.csv.resolve(strict=True), args.view)
    if args.frame is not None and args.frame not in table.index:
        raise ValueError("Frame outside batch")
    selected = table if args.frame is None else table.loc[[args.frame]]
    weights = args.weights.resolve(strict=True)
    hashes = {}
    for line in (ROOT / "weights.sha256").read_text().splitlines():
        digest, name = line.split()
        if sha(weights / name) != digest:
            raise ValueError("Unexpected checkpoint: " + name)
        hashes[name] = digest
    out.mkdir(parents=True)
    table.to_csv(out / "frames.csv", index=False)
    env = dict(
        os.environ,
        MRD_OUTPUT=str(out),
        MRD_VIEW=args.view,
        MRD_WEIGHTS=str(weights),
        OPENBLAS_NUM_THREADS="2",
        OMP_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
    )

    def stage(name, tag=""):
        print("MetricRemote Depth", name, tag, flush=True)
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import main,sys;main.worker(*sys.argv[1:])",
                name,
                tag,
                "" if args.frame is None else selected.frame_id.iloc[0],
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )

    meta = dict(
        method="MetricRemote Depth",
        view=args.view,
        weights=hashes,
        frames_sha256=sha(out / "frames.csv"),
        targets=selected.frame_id.tolist(),
        GT_accessed=False,
    )
    write(out / "protocol.json", meta)
    stage("frontend")
    stage("camera")
    for tag in selected.run_id.unique():
        for name in ("matching", "geometry", "completion"):
            stage(name, tag)
    if sha(out / "frames.csv") != meta["frames_sha256"]:
        raise ValueError("Frame manifest changed")
    for row in table.itertuples():
        if sha(row.image_path) != row.image_sha256:
            raise ValueError("Image changed during prediction")
    seals = {}
    for folder, name in [
        ("geometry", "depth_predictions.commit.json"),
        ("completion", "completion_predictions.commit.json"),
    ]:
        for fid in selected.frame_id:
            directory = out / folder / "shared" / fid
            seals[str(directory.relative_to(out))] = verified(directory, name)
    write(
        out / "predictions.commit.json",
        dict(**meta, commits=seals, protocol_sha256=sha(out / "protocol.json")),
    )
    print("Verified predictions", out)


if __name__ == "__main__":
    main()
