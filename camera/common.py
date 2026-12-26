from utils import *
from core.oblique_geometry import Camera, ObliqueConfig
from core.projective_ground import fit_projective
from core.position_window import fit_image_f, WindowConfig
import json

OUT = BASE / "camera"
VIEW = os.environ.get("MRD_VIEW")
AXIS = np.diag([1.0, -1.0, -1.0])


def save_cameras(path, ids, cams, **extra):
    np.savez_compressed(
        path,
        frame_ids=np.asarray(ids),
        centres=np.stack([c.centre for c in cams]),
        rotations=np.stack([c.rotation for c in cams]),
        focal=np.asarray([c.fx for c in cams]),
        principal_point=np.asarray([[c.cx, c.cy] for c in cams]),
        **extra
    )


def load_cameras(path):
    with np.load(path, allow_pickle=False) as z:
        ids = z["frame_ids"].tolist()
        cams = [
            Camera(c, r, float(f), float(f), *pp, 6016, 4016)
            for c, r, f, pp in zip(
                z["centres"], z["rotations"], z["focal"], z["principal_point"]
            )
        ]
    return ids, cams


def save_tracks(path, tracks):
    lengths = np.asarray([len(v) for v, p in tracks], int)
    np.savez_compressed(
        path,
        lengths=lengths,
        view_ids=np.concatenate([v for v, p in tracks]),
        pixels=np.concatenate([p for v, p in tracks]),
    )


def source_hashes(paths):
    return {str(Path(p).resolve()): sha(p) for p in paths}


def triangulate(a, b, pa, pb):
    da, db = a.rays(pa), b.rays(pb)
    dot = np.clip((da * db).sum(1), -1, 1)
    den = 1 - dot * dot
    delta = b.centre - a.centre
    u = da @ delta
    v = db @ delta
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = (u - dot * v) / den
        tb = (dot * u - v) / den
        xa = a.centre + ta[:, None] * da
        xb = b.centre + tb[:, None] * db
        x = (xa + xb) * 0.5
    qa, za = a.project(x)
    qb, zb = b.project(x)
    error = np.maximum(np.linalg.norm(qa - pa, axis=1), np.linalg.norm(qb - pb, axis=1))
    angle = np.degrees(np.arccos(dot))
    good = (
        np.isfinite(x).all(1)
        & (ta > 0)
        & (tb > 0)
        & (za > 0)
        & (zb > 0)
        & (ta < 2000)
        & (tb < 2000)
        & (angle >= 0.5)
        & (error <= 3.0)
    )
    return x, za, zb, good, error, angle, np.linalg.norm(xa - xb, axis=1)


def spatial_selection(points, limit):
    if len(points) <= limit:
        return np.arange(len(points))
    cells = np.floor(np.asarray(points) / np.array([6016 / 16, 4016 / 12])).astype(int)
    groups = {}
    for i, cell in enumerate(cells):
        groups.setdefault(tuple(cell), []).append(i)
    result = []
    for depth in range(max(map(len, groups.values()))):
        for ids in groups.values():
            if depth < len(ids):
                result.append(ids[depth])
            if len(result) >= limit:
                return np.asarray(result)
    return np.asarray(result)


def frontend():
    cache = BASE / "features"
    inputs = {"features": verified(cache, "frontend.commit.json")}

    def edge(a, b):
        p = cache / (a + ".npz")
        with np.load(p, allow_pickle=False) as z:
            x, y = z["reference_xy"], z["target_xy"]
        if len(x) < 8:
            raise ValueError("insufficient tracks")
        h = None
        try:
            h, hs, _ = fit_projective(x, y, ObliqueConfig())
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            hs = np.zeros(len(x), bool)
        _, keep = fit_image_f(x, y)
        selected = np.flatnonzero(keep)
        selected = selected[
            spatial_selection(y[selected], WindowConfig().max_pair_points)
        ]
        coverage = min(
            cv2.contourArea(cv2.convexHull(np.asarray(p, dtype="f4"))) / (6016 * 4016)
            for p in [x[selected], y[selected]]
        )
        return (
            x[selected] + 0.5,
            y[selected] + 0.5,
            h,
            dict(
                ratio=float(keep.mean()),
                coverage=float(coverage),
                raw_points=len(x),
                accepted_points=len(selected),
                H_points=int(hs.sum()),
            ),
        )

    return edge, inputs
