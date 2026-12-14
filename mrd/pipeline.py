"""Full-grid stereo and hole-only completion. Camera calibration runs separately."""

import sys
from functools import lru_cache
from time import perf_counter

import cv2
import numpy as np
import torch

from .camera import load_cameras
from .completion import align, local_complete
from .io import (
    BASE,
    SHAPE,
    SOURCES,
    WEIGHTS,
    frames,
    inference_only,
    name,
    rgb,
    save,
    seal,
    select_references,
    source_hashes,
    verify,
    windows,
    write,
)
from .stereo import BeamStereo, fuse_consensus, pair_depth_dense


def plan(view):
    table = frames()
    lookup = table.set_index("frame_id")

    @lru_cache(maxsize=8)
    def image(fid):
        return rgb(lookup.loc[fid])

    jobs = {}
    for w in windows():
        if w["view"] != view:
            continue
        ids = w["frame_ids"]
        for fid in w["target_frames"]:
            refs = [ids[j] for j in select_references(ids.index(fid), 7, 4)]
            jobs[fid] = (ids, refs)
    return jobs, image


def matches(view):
    from .roma import load_roma, roma_pair

    jobs, image = plan(view)
    pairs = sorted({tuple(sorted((fid, ref))) for fid, (_, refs) in jobs.items() for ref in refs})
    model = None
    for a, b in pairs:
        out = BASE / "matches" / view / (name(a) + "__" + name(b))
        if (out / "predictions.commit.json").exists():
            verify(out)
            continue
        if model is None:
            model = load_roma()
        save(out / "matches.npz", **roma_pair(model, image(a), image(b)))
        seal(out, images=[a, b], source_sha256=source_hashes())
        print("Matched", a, b, flush=True)


def correspondences(view, fid, ref):
    a, b = sorted((fid, ref))
    folder = BASE / "matches" / view / (name(a) + "__" + name(b))
    digest = verify(folder)
    with np.load(folder / "matches.npz", allow_pickle=False) as z:

        def key(k):
            if fid == a:
                return k
            return ("reverse" if k.startswith("forward") else "forward") + "_" + k.split("_", 1)[1]

        return {key(k): z[k].copy() for k in z.files}, digest


def stereo(view):
    jobs, image = plan(view)
    root = BASE / "cameras/shared" / view / "joint_shared"
    camera_digest = verify(root, "camera_predictions.commit.json")
    matcher = BeamStereo("cuda")
    with inference_only(root):
        available = (root / "cameras.npz").exists()
        if available:
            ids, cams = load_cameras(root / "cameras.npz")
            with np.load(root / "background.npz", allow_pickle=False) as z:
                active = z["inliers"].astype(bool)
                vid = z["view_ids"]
                pid = z["point_ids"]
                points = z["points"]
        for fid, (window, refs) in jobs.items():
            out = BASE / "geometry" / name(fid)
            if (out / "predictions.commit.json").exists():
                verify(out)
                continue
            start = perf_counter()
            pairs = {}
            reason = ""
            d = np.full(SHAPE, np.nan, "f4")
            q = np.zeros(SHAPE, "f4")
            n = np.zeros(SHAPE, "u1")
            try:
                if not available:
                    raise ValueError("camera_solve_rejected")
                i = ids.index(fid)
                if np.count_nonzero(active & (vid == i)) < 25:
                    raise ValueError("insufficient_camera_observations")
                use = np.isin(vid, [ids.index(f) for f in window])
                background = points[np.bincount(pid[use], minlength=len(points)) >= 2]
                depths = []
                scores = []
                gray = cv2.cvtColor(image(fid), cv2.COLOR_RGB2GRAY)
                for ref in refs:
                    matcher.learned_pair, pairs[ref] = correspondences(view, fid, ref)
                    target = cv2.cvtColor(image(ref), cv2.COLOR_RGB2GRAY)
                    value, score, _ = pair_depth_dense(
                        matcher, gray, target, cams[i], cams[ids.index(ref)], background
                    )
                    depths.append(value)
                    scores.append(score)
                d, q, n = fuse_consensus(depths, scores, matcher.config)
            except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError) as err:
                reason = str(err)
            good = (n >= 1) & np.isfinite(d) & (d > 0)
            d[~good] = np.nan
            q[~good] = 0
            n[~good] = 0
            save(
                out / "geometry.npz",
                depth_optical_m=d,
                valid_mask=good,
                confidence=q.astype("f2"),
                reference_count=n,
            )
            seal(
                out,
                frame_id=fid,
                reason=reason,
                compute_s=perf_counter() - start,
                source_sha256=source_hashes(),
                camera_sha256=camera_digest,
                pair_sha256=pairs,
            )
            print("Geometry", fid, int(good.sum()), reason, flush=True)


@lru_cache(maxsize=1)
def load_prior():
    from .io import sha

    sys.path.insert(0, str(SOURCES / "Depth-Anything-V2"))
    from depth_anything_v2.dpt import DepthAnythingV2
    from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize

    weight = WEIGHTS / "depth_anything_v2_vitl.pth"
    if sha(weight) != "a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345":
        raise ValueError("Unexpected Depth Anything V2 Large checkpoint")
    model = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    transforms = [
        Resize(
            518,
            518,
            resize_target=False,
            keep_aspect_ratio=True,
            ensure_multiple_of=14,
            resize_method="lower_bound",
            image_interpolation_method=cv2.INTER_CUBIC,
        ),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ]
    return model.eval().requires_grad_(False).cuda(), transforms


@torch.inference_mode()
def relative_depth(image):
    model, transforms = load_prior()
    sample = {"image": image / 255.0}
    for transform in transforms:
        sample = transform(sample)
    q = model(torch.from_numpy(sample["image"]).unsqueeze(0).cuda())
    return (
        torch.nn.functional.interpolate(q[:, None], size=SHAPE, mode="bilinear", align_corners=True)[0, 0]
        .cpu()
        .numpy()
    )


def complete(view):
    jobs, image = plan(view)
    for fid in jobs:
        out = BASE / "predictions/metricremote_depth" / name(fid)
        if (out / "predictions.commit.json").exists():
            verify(out)
            continue
        root = BASE / "geometry" / name(fid)
        digest = verify(root)
        with np.load(root / "geometry.npz", allow_pickle=False) as z:
            d = z["depth_optical_m"]
            q = z["confidence"].astype("f4")
            n = z["reference_count"]
        valid = np.isfinite(d) & (d > 0)
        product = dict(depth_optical_m=d, valid_mask=valid, depth_source=valid.astype("u1"))
        start = perf_counter()
        diag = dict(reason="no_geometric_anchors")
        if valid.any():
            im = image(fid)
            prior = relative_depth(im)
            try:
                base, _, _, fit = align(prior, d, q, n)
                product, diag = local_complete(base, d, q, n, im, device="cuda")
                diag["alignment"] = fit
            except ValueError as err:
                diag = dict(reason=str(err), fallback="geometry_only")
        if (
            not np.array_equal(product["depth_optical_m"][valid].view("u4"), d[valid].view("u4"))
            or not (product["depth_source"][valid] == 1).all()
        ):
            raise AssertionError("Geometry changed")
        save(out / "depth.npz", **product)
        write(out / "record.json", dict(frame_id=fid, diagnostics=diag, compute_s=perf_counter() - start))
        seal(out, geometry_sha256=digest, source_sha256=source_hashes())
        print("Completed", fid, flush=True)
