"""Shared GPS alignment and MVS I/O. Prepare the input manifest with python -m mrd prepare.

Run python -m baselines.sfm VIEW for COLMAP, or python -m mrd run VIEW for fixed
cameras. Then run python -m baselines.BACKEND MODE VIEW with MODE colmap or fixed
and BACKEND patchmatch, openmvs or mvsformer. Use pycolmap-cuda12 4.2.1.
Optional sources under MRD_ASSETS/sources are OpenMVS (5811720, with
InterfaceCOLMAP and DensifyPointCloud on PATH) and MVSFormerPlusPlus (bdd980c,
with model_best.pth and config.json in weights/MVSFormerPlusPlus/tnt_ckpt).
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from mrd.io import (
    BASE,
    SHAPE,
    name,
    rgb,
    save,
    seal,
    sha,
    verify,
    write,
)
from mrd.io import frames as table


def similarity(source, target):
    """Proper positive Sim(3), source -> GPS; no measured R, K, or scene points."""
    a = np.asarray(source, float)
    b = np.asarray(target, float)
    if a.shape != b.shape or len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("Invalid camera centres")
    ac = a - a.mean(0)
    bc = b - b.mean(0)
    den = (ac * ac).sum()
    if den < 1e-12 or np.linalg.norm(bc) < 1e-9:
        raise ValueError("Collapsed camera trajectory")
    u, s, vh = np.linalg.svd(ac.T @ bc)
    cor = np.ones(3)
    cor[-1] = np.linalg.det(vh.T @ u.T)
    r = vh.T @ np.diag(cor) @ u.T
    scale = float((s * cor).sum() / den)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Nonpositive position scale")
    t = b.mean(0) - scale * r @ a.mean(0)
    fit = scale * a @ r.T + t
    rank = int(np.linalg.matrix_rank(bc, tol=max(np.linalg.norm(bc), 1) * 1e-5))
    return (
        scale,
        r,
        t,
        dict(
            scale=scale,
            position_RMSE_m=float(np.sqrt(((fit - b) ** 2).sum(1).mean())),
            trajectory_rank=rank,
            rotation_fully_observable=rank >= 2,
            depth_scale_from_GPS_only=True,
            note="Collinear centres do not uniquely determine world rotation; optical depth needs only positive scale",
        ),
    )


def colmap():

    import pycolmap

    if not pycolmap.has_cuda:
        raise RuntimeError("CUDA COLMAP required")
    return pycolmap


def save_depth(method, row, d, seconds, diagnostics=None, root=None, *, documented_K=False):
    root = root or BASE / "predictions" / method / name(row.frame_id)
    if (root / "predictions.commit.json").exists():
        verify(root)
        return
    d = np.asarray(d, dtype="f4")
    good = np.isfinite(d) & (d > 0)
    if d.shape != SHAPE:
        raise ValueError("Depth output grid mismatch")
    save(root / "depth.npz", depth_optical_m=np.where(good, d, np.nan), valid_mask=good)
    write(
        root / "record.json",
        dict(
            frame_id=row.frame_id,
            view=row.camera_id,
            method=method,
            status="success" if good.any() else "rejected",
            valid_pixels=int(good.sum()),
            pixels=d.size,
            coverage=float(good.mean()),
            compute_s=seconds,
            diagnostics=diagnostics or {},
        ),
    )
    seal(
        root,
        documented_intrinsics_used=documented_K,
        GPS_used=not documented_K,
        recorded_rotation_used=False,
        source_sha256={p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    )
    print("SEALED", method, name(row.frame_id), int(good.sum()), round(seconds, 3), flush=True)


@lru_cache(maxsize=5)
def images_for(view):
    folder = BASE / "images" / view
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "images.commit.json").exists():
        verify(folder, "images.commit.json")
    else:
        for row in table().query("camera_id == @view").itertuples():
            path = folder / (name(row.frame_id) + ".png")
            if not cv2.imwrite(
                str(path), cv2.cvtColor(rgb(row), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]
            ):
                raise OSError(path)
        seal(folder, "images.commit.json")
    return folder
