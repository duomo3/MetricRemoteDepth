"""Compare sealed optical depths on each method's mask and on common pixels.

python -m baselines.evaluate LABEL_DIR metricremote_depth da3_metric
LABEL_DIR/manifest.csv maps frame_id to label_path and label_sha256.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mrd.io import BASE, SHAPE, frames, name, sha, verify, write


def sufficient(d, t, mask, total):
    p = d[mask].astype("f8")
    g = t[mask].astype("f8")
    e = p - g
    a = abs(e)
    n = len(e)
    ratio = np.maximum(p / g, g / p)
    return dict(
        gt_pixels=int(total),
        predicted_pixels=n,
        absolute_sum_m=float(a.sum()),
        squared_sum_m2=float((e * e).sum()),
        relative_sum=float((a / g).sum()),
        signed_sum_m=float(e.sum()),
        delta1_count=int((ratio < 1.25).sum()),
        within05_count=int((a <= 0.5).sum()),
        within1_count=int((a <= 1).sum()),
        within2_count=int((a <= 2).sum()),
    )


def metrics(s):
    n = s["predicted_pixels"]
    total = s["gt_pixels"]
    return dict(
        MAE_m=s["absolute_sum_m"] / n if n else None,
        RMSE_m=(s["squared_sum_m2"] / n) ** 0.5 if n else None,
        AbsRel_pct=100 * s["relative_sum"] / n if n else None,
        delta1_pct=100 * s["delta1_count"] / n if n else None,
        coverage_pct=100 * n / total if total else None,
        A_05m_pct=100 * s["within05_count"] / total if total else None,
        A_1m_pct=100 * s["within1_count"] / total if total else None,
        A_2m_pct=100 * s["within2_count"] / total if total else None,
        signed_bias_m=s["signed_sum_m"] / n if n else None,
    )


def evaluate(labels, methods):
    table = frames()
    roots = {m: BASE / "predictions" / m for m in methods}
    if len(roots) != len(methods) or any(Path(m).name != m or m in ("", ".", "..") for m in methods):
        raise ValueError("Supply distinct method directory names")
    commits = {}
    for method, root in roots.items():
        for fid in table.frame_id:
            folder = root / name(fid)
            commits[str(folder)] = verify(folder)
    out = BASE / "evaluation" / "_".join(methods)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "verified.json", commits)
    index = pd.read_csv(labels / "manifest.csv").set_index("frame_id", verify_integrity=True)
    rows = []
    for row in table.itertuples():
        fid = row.frame_id
        record = index.loc[fid]
        path = labels / record.label_path
        if sha(path) != record.label_sha256:
            raise ValueError("Label hash mismatch")
        with np.load(path, allow_pickle=False) as z:
            t = z["depth_optical_m"]
            valid = z["valid_mask"].astype(bool) & np.isfinite(t) & (t > 0)
        if t.shape != SHAPE:
            raise ValueError("Invalid reference grid")
        predictions = {}
        masks = {}
        common = valid.copy()
        for method, root in roots.items():
            with np.load(root / name(fid) / "depth.npz", allow_pickle=False) as z:
                d = z["depth_optical_m"]
                if d.shape != SHAPE:
                    raise ValueError("Invalid prediction grid")
                predictions[method] = d
                masks[method] = valid & np.isfinite(d) & (d > 0)
                common &= masks[method]
        for method, d in predictions.items():
            for region, mask in [("valid", masks[method]), ("common", common)]:
                rows.append(
                    dict(
                        method=method,
                        region=region,
                        view=row.camera_id,
                        frame=fid,
                        **sufficient(d, t, mask, valid.sum()),
                    )
                )
    df = pd.DataFrame(rows)
    for level, keys in [("overall", []), ("per_view", ["view"]), ("per_image", ["view", "frame"])]:
        names = ["method", "region", *keys]
        stats = df.groupby(names).sum(numeric_only=True).reset_index()
        results = pd.DataFrame([{**{k: r[k] for k in names}, **metrics(r)} for r in stats.to_dict("records")])
        results.to_csv(out / (level + ".csv"), index=False)
        if level == "overall":
            print(results.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("methods", nargs="+")
    args = parser.parse_args()
    evaluate(args.labels, args.methods)
