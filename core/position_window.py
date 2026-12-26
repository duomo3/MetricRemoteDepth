from dataclasses import dataclass
from collections import defaultdict
import cv2
import numpy as np
from scipy.spatial import cKDTree
from .oblique_geometry import Camera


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
        for k in np.flatnonzero(
            (dist <= cfg.merge_px) & (reverse[nearest] == np.arange(len(left)))
        ):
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
