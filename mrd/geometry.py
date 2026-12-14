from collections import defaultdict
from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ObliqueConfig:
    seed: int = 42
    min_baseline_m: float = 1.5
    max_baseline_m: float = 120.0
    min_tracks: int = 25
    min_inlier_ratio: float = 0.5
    ransac_px: float = 3.0
    fb_px: float = 1.5
    min_parallax_deg: float = 0.5
    max_reprojection_px: float = 3.0
    max_range_m: float = 2000.0

    def __post_init__(self):
        values = asdict(self)
        if any(not np.isfinite(v) for v in values.values()):
            raise ValueError("Nonfinite oblique configuration")
        if (
            self.min_tracks < 4
            or not 0 < self.min_inlier_ratio <= 1
            or not 0 < self.min_parallax_deg < 90
            or not 0 < self.min_baseline_m < self.max_baseline_m
            or any(values[k] <= 0 for k in values if k != "seed")
        ):
            raise ValueError("Invalid oblique configuration")


@dataclass(frozen=True)
class Camera:
    centre: np.ndarray
    rotation: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self):
        if (
            np.shape(self.centre) != (3,)
            or np.shape(self.rotation) != (3, 3)
            or not np.isfinite(self.centre).all()
            or not np.isfinite(self.rotation).all()
            or not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all()
            or min(self.fx, self.fy, self.width, self.height) <= 0
            or not 0 <= self.cx <= self.width
            or not 0 <= self.cy <= self.height
            or not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(self.rotation), 1.0, atol=1e-6)
        ):
            raise ValueError("Invalid calibrated camera")

    def rays(self, pixels):
        xy = np.asarray(pixels, dtype=float).reshape(-1, 2)
        if not np.isfinite(xy).all():
            raise ValueError("Nonfinite ray pixel")
        local = np.column_stack(
            ((xy[:, 0] - self.cx) / self.fx, -(xy[:, 1] - self.cy) / self.fy, -np.ones(len(xy)))
        )
        world = local @ self.rotation.T
        return world / np.linalg.norm(world, axis=1)[:, None]

    def project(self, xyz):
        local = (np.asarray(xyz, float).reshape(-1, 3) - self.centre) @ self.rotation
        depth = -local[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels = np.column_stack(
                (self.cx + self.fx * local[:, 0] / depth, self.cy - self.fy * local[:, 1] / depth)
            )
        return pixels, depth


def triangulate_background(camera0, camera1, pixels0, pixels1, config=None):
    """Closest points on calibrated rays, with cheirality/parallax/reprojection gates."""
    config = config or ObliqueConfig()
    a, b = np.asarray(pixels0, float).reshape(-1, 2), np.asarray(pixels1, float).reshape(-1, 2)
    if a.shape != b.shape:
        raise ValueError("Correspondence shape mismatch")
    d0, d1 = camera0.rays(a), camera1.rays(b)
    baseline = camera1.centre - camera0.centre
    cosine = np.clip(np.sum(d0 * d1, axis=1), -1.0, 1.0)
    denom = 1 - cosine**2
    u, v = d0 @ baseline, d1 @ baseline
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = (u - cosine * v) / denom, (cosine * u - v) / denom
        p0 = camera0.centre + t0[:, None] * d0
        p1 = camera1.centre + t1[:, None] * d1
        xyz = (p0 + p1) / 2
    pred0, z0 = camera0.project(xyz)
    pred1, z1 = camera1.project(xyz)
    reprojection = np.maximum(np.linalg.norm(pred0 - a, axis=1), np.linalg.norm(pred1 - b, axis=1))
    parallax = np.rad2deg(np.arccos(cosine))
    keep = (
        np.isfinite(xyz).all(axis=1)
        & (z0 > 0)
        & (z1 > 0)
        & (t0 > 0)
        & (t1 > 0)
        & (t0 <= config.max_range_m)
        & (t1 <= config.max_range_m)
        & (parallax >= config.min_parallax_deg)
        & (reprojection <= config.max_reprojection_px)
    )
    return (
        xyz,
        keep,
        dict(parallax_deg=parallax, reprojection_px=reprojection, ray_gap_m=np.linalg.norm(p0 - p1, axis=1)),
    )


def skew(t):
    x, y, z = np.asarray(t, float)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def sampson(f, reference, current):
    a, b = np.atleast_2d(reference), np.atleast_2d(current)
    a, b = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]
    la, lb = b @ f.T, a @ f
    return abs(np.sum(a * la, axis=1)) / np.maximum(
        np.sqrt(np.sum(la[:, :2] ** 2 + lb[:, :2] ** 2, axis=1)), 1e-15
    )


def fundamental_matrix(reference, current):
    """Calibrated CURRENT->REFERENCE F, for the project's edge-origin K."""
    axis = np.diag([1.0, -1.0, -1.0])
    r0, r1 = axis @ reference.rotation.T, axis @ current.rotation.T
    r = r0 @ r1.T
    t = r0 @ (current.centre - reference.centre)
    if np.linalg.norm(t) < 1e-8:
        raise ValueError("epipolar_degenerate_baseline")
    cross = np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])

    def intrinsic(c):
        return np.array([[c.fx, 0.0, c.cx], [0.0, c.fy, c.cy], [0.0, 0.0, 1.0]])

    f = np.linalg.inv(intrinsic(reference)).T @ cross @ r @ np.linalg.inv(intrinsic(current))
    return f / np.linalg.norm(f)


def ray_solution(cameras, pixels):
    pixels = np.asarray(pixels, float)
    c = np.stack([cam.centre for cam in cameras])
    d = np.stack([cam.rays([p])[0] for cam, p in zip(cameras, pixels)])
    projectors = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
    a = projectors.sum(0)
    e = np.linalg.eigvalsh(a)
    if e[0] <= 1e-10:
        raise ValueError("target_rays_degenerate")
    x = np.linalg.solve(a, np.einsum("vij,vj->i", projectors, c))
    return x, float(e[-1] / e[0])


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


@dataclass(frozen=True)
class WindowConfig:
    max_pair_points: int = 800
    max_tracks: int = 320
    max_observations: int = 1600
    merge_px: float = 1.5


def fit_image_f(a, b):
    if len(a) < 25:
        raise ValueError("too_few_FB_tracks")
    cv2.setRNGSeed(42)
    f, mask = cv2.findFundamentalMat(
        np.asarray(a) + 0.5, np.asarray(b) + 0.5, cv2.USAC_MAGSAC, 1.5, 0.999, 10000
    )
    if f is None or f.shape != (3, 3) or mask is None:
        raise ValueError("image_F_failed")
    u, s, vt = np.linalg.svd(f)
    f = u @ np.diag([s[0], s[1], 0.0]) @ vt
    f /= np.linalg.norm(f)
    x = np.c_[a + 0.5, np.ones(len(a))]
    y = np.c_[b + 0.5, np.ones(len(b))]
    ly = x @ f.T
    lx = y @ f
    error = abs(np.sum(y * ly, axis=1)) / np.maximum(
        np.sqrt((ly[:, :2] ** 2).sum(1) + (lx[:, :2] ** 2).sum(1)), 1e-12
    )
    keep = mask.ravel().astype(bool) & (error <= 1.5)
    if keep.sum() < 25 or keep.mean() < 0.5:
        raise ValueError("insufficient_image_F_consensus")
    return f, keep


def tracks_from_edges(edges, config=None):
    """edges=(frame_i, frame_j, edge-origin pixels_i, pixels_j)."""
    cfg = config or WindowConfig()
    nodes = []
    parent = []
    per_frame = defaultdict(list)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    for i, j, a, b in edges:
        for p, q in zip(a, b):
            first = len(nodes)
            nodes.extend([(i, p), (j, q)])
            parent.extend([first, first])
            per_frame[i].append(first)
            per_frame[j].append(first + 1)
    # Join endpoints from different adjacent edges at a common frame only.
    for frame, ids in per_frame.items():
        left = [n for n in ids if n % 2 == 1]
        right = [n for n in ids if n % 2 == 0]
        if not left or not right:
            continue
        p = np.array([nodes[n][1] for n in left])
        q = np.array([nodes[n][1] for n in right])
        dist, nearest = cKDTree(q).query(p)
        _, reverse = cKDTree(p).query(q)
        for k in np.flatnonzero((dist <= cfg.merge_px) & (reverse[nearest] == np.arange(len(left)))):
            union(left[k], right[nearest[k]])
    groups = defaultdict(lambda: defaultdict(list))
    for i, (frame, p) in enumerate(nodes):
        groups[find(i)][frame].append(p)
    tracks = []
    for group in groups.values():
        views = np.array(sorted(group), int)
        pixels = np.array([np.mean(group[v], axis=0) for v in views])
        if len(views) >= 2:
            tracks.append((views, pixels))
    # Prefer multi-view tracks, but reserve spatial coverage and retain 2-view points.
    tracks.sort(key=lambda x: -len(x[0]))
    bins = defaultdict(list)
    for t in tracks:
        v, p = t
        cell = tuple(np.floor(p[len(p) // 2] / [6016 / 16, 4016 / 12]).astype(int))
        bins[(int(v[len(v) // 2]), *cell)].append(t)
    selected = []
    observations = 0
    for depth in range(max(map(len, bins.values()), default=0)):
        for values in bins.values():
            if depth >= len(values):
                continue
            t = values[depth]
            if observations + len(t[0]) > cfg.max_observations:
                continue
            selected.append(t)
            observations += len(t[0])
            if len(selected) >= cfg.max_tracks:
                return selected
    return selected


def camera_list(centres, rotations, focal, width=6016, height=4016):
    axis = np.diag([1.0, -1.0, -1.0])
    return [
        Camera(c, q @ axis, focal, focal, width / 2, height / 2, width, height)
        for c, q in zip(centres, rotations)
    ]


def camera_rank(cameras, background, relative_threshold=1e-7):
    p = np.asarray(background["points"], float)
    point_ids = np.asarray(background["point_ids"], int)
    view_ids = np.asarray(background["view_ids"], int)
    active = np.asarray(background["inliers"], bool)
    n = len(cameras)
    blocks = []
    eps = 1e-5
    for point in np.unique(point_ids[active]):
        at = np.flatnonzero(active & (point_ids == point))
        views = view_ids[at]
        if len(at) < 2:
            continue
        x = p[point]
        jx = []
        jc = np.zeros((2 * len(at), 3 * n + 1))
        for k, v in enumerate(views):
            cam = cameras[v]
            q = cam.rotation @ np.diag([1.0, -1.0, -1.0])
            local = (x - cam.centre) @ q
            if local[2] <= 0:
                raise ValueError("invalid_observability_background")
            fx, fy = cam.fx, cam.fy
            z = local[2]
            dp = np.array([[fx / z, 0, -fx * local[0] / z**2], [0, fy / z, -fy * local[1] / z**2]]) @ q.T
            jx.append(dp)
            for axis in range(3):
                delta = np.eye(3)[axis] * eps
                a = replace(cam, rotation=Rotation.from_rotvec(delta).as_matrix() @ cam.rotation)
                b = replace(cam, rotation=Rotation.from_rotvec(-delta).as_matrix() @ cam.rotation)
                jc[2 * k : 2 * k + 2, 3 * v + axis] = (a.project([x])[0][0] - b.project([x])[0][0]) / (
                    2 * eps
                )
            jc[2 * k : 2 * k + 2, -1] = [fx * local[0] / z, fy * local[1] / z]
        jx = np.vstack(jx)
        blocks.append(jc - jx @ np.linalg.lstsq(jx, jc, rcond=1e-10)[0])
    if not blocks:
        raise ValueError("no_background_for_observability")
    j = np.vstack(blocks)
    s = np.linalg.svd(j, compute_uv=False)
    focal = j[:, -1] - j[:, :-1] @ np.linalg.lstsq(j[:, :-1], j[:, -1], rcond=relative_threshold)[0]
    strength = float(np.linalg.norm(focal))
    rank = int((s > s[0] * relative_threshold).sum())
    return dict(
        data_only_camera_rank=rank,
        camera_parameter_count=3 * n + 1,
        data_only_camera_full_rank=rank == 3 * n + 1,
        relative_threshold=relative_threshold,
        smallest_to_largest_singular=float(s[-1] / s[0]),
        singular_values=s.tolist(),
        conditional_focal_pixel_information_norm=strength,
        linearized_log_f_sigma_at_one_pixel=1 / strength if strength > 1e-10 else None,
        priors_included=False,
        calibrated_covariance=False,
        local_rank_is_not_global_uniqueness=True,
        rotation_units="radians",
        focal_parameter="log_f",
        image_units="native pixels",
    )
