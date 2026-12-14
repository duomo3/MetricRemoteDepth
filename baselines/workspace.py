"""Convert sealed estimated cameras, preserving coordinate/pixel conventions."""

import fcntl

import numpy as np

from mrd.io import BASE, name, no_depth_GT, now, sha, verify, write

from .common import colmap, images_for


def prepare_fixed(view):
    lock_dir = BASE / "locks"
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / ("fixed_camera_" + view + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _prepare_fixed(view)


def _prepare_fixed(view):
    root = BASE / "cameras/fixed_metricremote" / view
    if (root / "camera_predictions.commit.json").exists():
        verify(root, "camera_predictions.commit.json")
        return root
    parent = BASE / "cameras/shared" / view / "joint_shared"
    parent_sha = verify(parent, "camera_predictions.commit.json")
    cm = colmap()
    root.mkdir(parents=True, exist_ok=True)
    model = root / "metric_sparse/0"
    model.mkdir(parents=True, exist_ok=True)
    with no_depth_GT(), np.load(parent / "cameras.npz", allow_pickle=False) as z:
        ids = z["frame_ids"].tolist()
        centres = z["centres"].copy()
        rotations = z["rotations"].copy()
        f = z["focal"].copy() / 2.0
        pp = z["principal_point"].copy() / 2.0
    with np.load(parent / "background.npz", allow_pickle=False) as z:
        points = z["points"].copy()
        vid = z["view_ids"].copy()
        pid = z["point_ids"].copy()
        xy = z["pixels"].copy() / 2.0
        active = z["inliers"].copy()
    counts = np.bincount(vid[active], minlength=len(ids))
    accepted = set(np.flatnonzero(counts >= 25).tolist())
    active &= np.isin(vid, list(accepted))
    point_counts = np.bincount(pid[active], minlength=len(points))
    active &= point_counts[pid] >= 2
    observations = {i: [] for i in accepted}
    tracks = {}
    cameras = []
    for v, p, pt in zip(vid[active], pid[active], xy[active]):
        v, p = int(v), int(p)
        index = len(observations[v])
        observations[v].append((float(pt[0]), float(pt[1]), p + 1))
        tracks.setdefault(p, []).append((v + 1, index))
    assert np.allclose(f, f[0]) and np.allclose(pp, pp[0])
    (model / "cameras.txt").write_text(
        f"1 PINHOLE 3008 2008 {f[0]:.17g} {f[0]:.17g} {pp[0, 0]:.17g} {pp[0, 1]:.17g}\n"
    )
    lines = []
    axis = np.diag([1.0, -1.0, -1.0])
    for i in sorted(accepted):
        r = axis @ rotations[i].T
        t = -r @ centres[i]
        q = cm.Rotation3d(r).quat
        q = np.r_[q[3], q[:3]]
        lines.append(" ".join(map(str, [i + 1, *q, *t, 1, name(ids[i]) + ".png"])))
        lines.append(" ".join(str(v) for obs in observations[i] for v in obs))
        depths = (points - centres[i]) @ r[2]
        seen_points = np.unique(pid[active & (vid == i)])
        valid = (depths > 0) & np.isfinite(depths) & np.isin(np.arange(len(points)), seen_points)
        cameras.append(
            dict(
                frame_id=ids[i],
                image_name=name(ids[i]) + ".png",
                component=0,
                K_colmap=[[f[i], 0, pp[i, 0]], [0, f[i], pp[i, 1]], [0, 0, 1]],
                world_to_camera=np.column_stack([r, t]).tolist(),
                centre=centres[i].tolist(),
                depth_min_m=float(np.quantile(depths[valid], 0.01) * 0.8),
                depth_max_m=float(np.quantile(depths[valid], 0.99) * 1.2),
                verified_background_observations=int(counts[i]),
            )
        )
    (model / "images.txt").write_text("\n".join(lines) + "\n")
    lines = []
    for p, track in tracks.items():
        if len(track) < 2:
            continue
        lines.append(
            " ".join(map(str, [p + 1, *points[p], 128, 128, 128, 0, *[v for pair in track for v in pair]]))
        )
    (model / "points3D.txt").write_text("\n".join(lines) + "\n")
    rec = cm.Reconstruction(model)
    assert rec.num_reg_images() == len(accepted)
    # Reprojection equivalence checks use only the estimated background, never GT.
    max_error = 0.0
    for c in cameras:
        i = ids.index(c["frame_id"])
        r = axis @ rotations[i].T
        local = (points - centres[i]) @ rotations[i]
        z = -local[:, 2]
        # Check points actually observed by this camera. Unobserved scene
        # points can lie arbitrarily close to its camera plane and amplify
        # roundoff despite an algebraically identical coordinate transform.
        take = np.unique(pid[active & (vid == i)])
        take = take[(z[take] > 0) & np.isfinite(z[take])]
        paper = np.column_stack(
            [pp[i, 0] + f[i] * local[take, 0] / z[take], pp[i, 1] - f[i] * local[take, 1] / z[take]]
        )
        cv = (points[take] - centres[i]) @ r.T
        cv = cv[:, :2] / cv[:, 2:] * f[i] + pp[i]
        max_error = max(max_error, float(abs(cv - paper).max()))
    assert max_error < 1e-8
    write(root / "estimated_cameras.json", dict(cameras=cameras))
    write(
        root / "protocol.json",
        dict(
            mode="fixed estimated cameras from sealed MetricRemote Depth",
            parent=str(parent),
            parent_commit_sha256=parent_sha,
            official_camera_used=False,
            GT_used=False,
            GPS_centres_fixed=True,
            image_size=[3008, 2008],
            original_camera_coordinates="paper camera x/right,y/up,z/backward, native6016x4016",
            conversion="Rcv=diag(1,-1,-1) @ Rpaper.T; f,cx,cy,pixels /2; COLMAP half-pixel convention",
            reprojection_conversion_max_difference_px=max_error,
            reprojection_conversion_check="all retained observed positive-depth background points",
            frames_requiring_at_least_25_verified_observations=True,
        ),
    )
    files = {
        str(p.relative_to(root)): sha(p)
        for p in root.rglob("*")
        if p.is_file() and not p.name.endswith(".commit.json")
    }
    write(
        root / "camera_predictions.commit.json",
        dict(created_at_utc=now(), depth_GT_accessed=False, files_sha256=files),
    )
    return root


def make(mode, view, window, component=0, smoke=False, native=False):
    # CPU and GPU backends share immutable image/camera inputs. Only one may
    # construct a workspace at a time; the lock is released before dense work.
    lock_dir = BASE / "locks"
    lock_dir.mkdir(exist_ok=True)
    key = f"{mode}_{view}_{window['window']}_{component}_{smoke}_{native}"
    with (lock_dir / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _make(mode, view, window, component, smoke, native)


def _make(mode, view, window, component=0, smoke=False, native=False):
    cm = colmap()
    source = (
        (BASE / "smoke/cameras" / view if smoke else BASE / "cameras/colmap" / view)
        if mode == "colmap"
        else prepare_fixed(view)
    )
    verify(source, "camera_predictions.commit.json")
    key = f"{window['window']:03d}_{component}" if not native else f"native60_{component}"
    root = BASE / ("smoke/workspaces" if smoke else "workspaces") / mode / view / key
    if (root / "workspace.commit.json").exists():
        verify(root, "workspace.commit.json")
        return root
    root.mkdir(parents=True, exist_ok=True)
    src = source / "metric_sparse" / str(component)
    if not src.exists():
        raise ValueError("missing_camera_component")
    rec = cm.Reconstruction(src)
    wanted = {name(f) + ".png" for f in window["frame_ids"]}
    for iid in list(rec.reg_image_ids()):
        im = rec.images[iid]
        if im.name not in wanted:
            rec.deregister_frame(im.frame_id)
    if rec.num_reg_images() < 3:
        raise ValueError("fewer_than_three_registered_window_cameras")
    subset = root / "subset_sparse"
    subset.mkdir(exist_ok=True)
    rec.write(subset)
    cm.undistort_images(
        root / "dense",
        subset,
        images_for(view),
        num_patch_match_src_images=20 if native else 4,
        num_threads=4,
    )
    dense = root / "dense"
    dense_rec = cm.Reconstruction(dense / "sparse")
    names = sorted(im.name for im in dense_rec.images.values() if im.has_pose)
    if not all(n in wanted for n in names):
        raise ValueError("Reference escaped seven-frame window")
    lines = []
    references = {}
    for i, n in enumerate(names):
        refs = sorted([j for j in range(len(names)) if j != i], key=lambda j: (abs(i - j), j))[:4]
        references[n] = [names[j] for j in refs]
        lines.extend([n, ", ".join(references[n])])
    if not native:
        (dense / "stereo/patch-match.cfg").write_text("\n".join(lines) + "\n")
    # OpenMVS assigns contiguous IDs in sorted COLMAP image-ID order, not filename order.
    order = [dense_rec.images[i].name for i in sorted(dense_rec.reg_image_ids())]
    neighbors = [
        " ".join(map(str, [order.index(n), *[order.index(r) for r in references[n]]])) for n in order
    ]
    (root / "neighbors.txt").write_text("\n".join(neighbors) + "\n")
    write(
        root / "protocol.json",
        dict(
            mode=mode,
            view=view,
            window=window,
            registered_images=names,
            references=references,
            camera_source=str(source),
            camera_commit_sha256=sha(source / "camera_predictions.commit.json"),
            OpenMVS_contiguous_image_order=order,
            GT_used=False,
            native_working_size=[3008, 2008],
            depth_reference_policy="native automatic selection from same-view connected model, up to20 references"
            if native
            else "four nearest within seven-frame window",
        ),
    )
    # Depth outputs are mutable; seal only immutable camera/image workspace inputs.
    files = [
        root / "protocol.json",
        root / "neighbors.txt",
        dense / "stereo/patch-match.cfg",
        *list((dense / "sparse").glob("*")),
        *list((dense / "images").glob("*")),
    ]
    write(
        root / "workspace.commit.json",
        dict(
            created_at_utc=now(),
            depth_GT_accessed=False,
            files_sha256={str(p.relative_to(root)): sha(p) for p in files if p.is_file()},
        ),
    )
    return root
