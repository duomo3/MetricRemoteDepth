from dataclasses import dataclass, replace
from time import perf_counter

import cv2
import numpy as np
import torch

from .geometry import ObliqueConfig, WindowConfig, fit_image_f, spatial_selection
from .io import BASE, WEIGHTS, frames, name, save, seal, sha, verify, write
from .loftr import (
    LoFTRMatcher,
    fit_correspondences,
    install_streaming_loftr,
    points_in_ground,
    prepare_ground_mask,
)


@dataclass(frozen=True)
class AdaptiveKLTConfig:
    max_points: int = 1500
    min_window: int = 21
    max_window: int = 51
    max_level: int = 7
    min_level: int = 2
    min_coarse_windows: float = 2.0
    coarse_motion_window_fraction: float = 1 / 3
    phase_max_side: int = 512
    phase_min_response: float = 0.05
    phase_fallback_motion_fraction: float = 0.15
    orb_features: int = 3000
    orb_ratio: float = 0.75
    seed: int = 42


def adaptive_parameters(shape, motion_px, config=None):
    config = config or AdaptiveKLTConfig()
    h, w = shape
    if h < 3 or w < 3 or not np.isfinite(motion_px) or motion_px < 0:
        raise ValueError("Invalid image dimensions or estimated motion")
    resolution_scale = np.sqrt(float(h) * w / (1920 * 1080))
    window = int(np.clip(25 + 3 * np.ceil(np.log2(resolution_scale)), config.min_window, config.max_window))
    if window % 2 == 0:
        window = min(config.max_window, window + 1)
    desired = max(
        config.min_level,
        int(np.ceil(np.log2(max(1.0, motion_px / (window * config.coarse_motion_window_fraction))))),
    )
    limit, ch, cw = 0, h, w
    while limit < config.max_level:
        nh, nw = (ch + 1) // 2, (cw + 1) // 2
        if min(nh, nw) < config.min_coarse_windows * window:
            break
        ch, cw = nh, nw
        limit += 1
    level = min(desired, limit, config.max_level)
    return dict(
        lk_window_px=window,
        requested_max_level=desired,
        geometry_max_level=limit,
        selected_max_level=level,
        pyramid_capped=desired > level,
        estimated_motion_px=float(motion_px),
        estimated_motion_coarsest_px=float(motion_px / 2**level),
    )


def warp_points(points, homography):
    points = np.asarray(points, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, homography).reshape(-1, 2)


def fit_projective(a, b, config):
    if len(a) < 20:
        raise ValueError("too_few_projective_correspondences")
    cv2.setRNGSeed(config.seed)
    h, selected = cv2.findHomography(a, b, cv2.RANSAC, config.ransac_px, maxIters=3000, confidence=0.995)
    if h is None or selected is None or not np.isfinite(h).all():
        raise ValueError("projective_ransac_failed")
    selected = selected.ravel().astype(bool)
    if selected.sum() < 12:
        raise ValueError("too_few_projective_inliers")
    h, _ = cv2.findHomography(a[selected], b[selected], 0)
    if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-12:
        raise ValueError("degenerate_projective_transform")
    inverse = np.linalg.inv(h)
    residual = np.maximum(
        np.linalg.norm(warp_points(a, h) - b, axis=1), np.linalg.norm(warp_points(b, inverse) - a, axis=1)
    )
    selected = np.isfinite(residual) & (residual <= config.ransac_px)
    return h, selected, residual


def tiles(shape, core=768, halo=128):
    """Nonoverlapping native output cores with contextual input halos."""
    if core < 1 or halo < 0:
        raise ValueError("Invalid core/halo")
    h, w = shape
    for y in range(0, h, core):
        for x in range(0, w, core):
            y2, x2 = min(h, y + core), min(w, x + core)
            yield (y, y2, x, x2), (max(0, y - halo), min(h, y2 + halo), max(0, x - halo), min(w, x2 + halo))


def native_decision(logits, shape, confidence=0.6, allowed=(6, 11)):
    """Argmax/confidence after interpolating logits, not a resized binary mask."""
    import torch
    from torch.nn import functional as F

    full = F.interpolate(logits[None].float(), size=shape, mode="bilinear", align_corners=False)[0]
    score, label = full.softmax(0).max(0)
    keep = torch.zeros_like(label, dtype=torch.bool)
    for value in allowed:
        keep |= label == value
    return (
        (keep & (score >= confidence)).cpu().numpy().astype(np.uint8) * 255,
        label.cpu().numpy().astype(np.uint8),
    )


T = np.array([[0.5, 0.0, -0.25], [0.0, 0.5, -0.25], [0.0, 0.0, 1.0]])


class Tracker:
    def __init__(self, projective):
        self.projective = projective
        self.config = ObliqueConfig()
        self.coarse_matcher = LoFTRMatcher(weights=WEIGHTS / "loftr_outdoor.ckpt")
        install_streaming_loftr(self.coarse_matcher.model, sequential_backbone=True)

    def __call__(self, image0, image1):
        self.last_points, self.last_diagnostics = None, {}
        self.rectified_reference = None
        if image0.shape != image1.shape or any(n % 2 for n in image0.shape[:2]):
            raise ValueError("Half-size KLT needs same even native dimensions")
        h, w = image0.shape[:2]
        half_images = [
            cv2.resize(im, (w // 2, h // 2), interpolation=cv2.INTER_AREA) for im in (image0, image1)
        ]
        self.half_grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in half_images]
        native_masks = [prepare_ground_mask(m, (h, w), 3) for m in (self.mask0, self.mask1)]
        masks = [cv2.resize(m, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST) for m in native_masks]
        if any(not m.any() for m in masks):
            raise ValueError("empty_allowed_background")
        if hasattr(self.coarse_matcher, "config"):
            self.coarse_matcher.config = replace(self.coarse_matcher.config, max_side=max(h // 2, w // 2))
        start = perf_counter()
        self.coarse_matcher(*half_images, ground_mask0=masks[0], ground_mask1=masks[1], ground_erosion_px=0)
        self.last_diagnostics.update(
            coarse_loftr_s=perf_counter() - start,
            matching_width=w // 2,
            matching_height=h // 2,
            image_scale=0.5,
            **{"coarse_loftr_" + k: v for k, v in self.coarse_matcher.last_diagnostics.items()},
        )
        coarse = self.coarse_matcher.last_points
        if coarse is None:
            raise ValueError("coarse_loftr_missing")
        a, b = [(p + 0.5) * 2 - 0.5 for p in coarse[:2]]
        if self.projective:
            seed, chosen, _ = fit_projective(a, b, self.config)
            corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
            denominator = np.column_stack((corners, np.ones(4))) @ seed[2]
            warped = warp_points(corners, seed)
            if (
                not np.isfinite(warped).all()
                or np.any(abs(denominator) < 1e-8)
                or not (np.all(denominator > 0) or np.all(denominator < 0))
                or not cv2.isContourConvex(warped)
                or cv2.contourArea(warped, oriented=True) <= 0
            ):
                raise ValueError("invalid_projective_image_warp")
            if cv2.intersectConvexConvex(corners, warped)[0] / (h * w) < 0.2:
                raise ValueError("insufficient_projective_overlap")
        else:
            cv2.setRNGSeed(self.config.seed)
            motion, chosen = fit_correspondences(a, b, (h, w))
            if motion is None:
                raise ValueError("coarse_loftr_missing")
            if (
                motion.overlap_fraction < 0.65
                or abs(motion.image_rotation_rad) > 0.15
                or abs(motion.image_scale - 1) > 0.05
            ):
                raise ValueError("coarse_loftr_unstable_transform")
            seed = np.vstack((motion.affine, [0.0, 0.0, 1.0]))
        self.last_diagnostics["coarse_inlier_count"] = int(chosen.sum())
        seed_half = T @ seed @ np.linalg.inv(T)
        gray0, gray1 = self.half_grays
        p0 = cv2.goodFeaturesToTrack(
            gray0, maxCorners=1500, qualityLevel=0.008, minDistance=4.5, blockSize=3, mask=masks[0]
        )
        if p0 is None or len(p0) < self.config.min_tracks:
            raise ValueError("too_few_ground_corners")
        p0 = p0.reshape(-1, 2)
        guess = warp_points(p0, seed_half)
        visible = points_in_ground(guess, np.full(gray1.shape, 255, np.uint8))
        p0, guess = p0[visible], guess[visible]
        if len(p0) < self.config.min_tracks:
            raise ValueError("too_few_overlapping_ground_corners")
        params = adaptive_parameters(gray0.shape, float(np.median(np.linalg.norm(guess - p0, axis=1))))
        win, level = params["lk_window_px"], params["selected_max_level"]
        self.last_diagnostics.update(params, corner_count=len(p0), parameter_pixel_units="half-size pixels")
        start = perf_counter()
        p1, ok, _ = cv2.calcOpticalFlowPyrLK(
            gray0,
            gray1,
            p0.reshape(-1, 1, 2),
            guess.reshape(-1, 1, 2),
            winSize=(win, win),
            maxLevel=level,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 0.008),
        )
        if p1 is None or ok is None:
            raise ValueError("forward_lk_failed")
        p1 = p1.reshape(-1, 2)
        good = ok.ravel().astype(bool) & points_in_ground(p1, masks[1])
        p0, p1 = p0[good], p1[good]
        if len(p0) < self.config.min_tracks:
            raise ValueError("too_few_forward_ground_tracks")
        back, ok, _ = cv2.calcOpticalFlowPyrLK(
            gray1,
            gray0,
            p1.reshape(-1, 1, 2),
            warp_points(p1, np.linalg.inv(seed_half)).reshape(-1, 1, 2),
            winSize=(win, win),
            maxLevel=level,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        )
        if back is None or ok is None:
            raise ValueError("backward_lk_failed")
        error = np.linalg.norm(back.reshape(-1, 2) - p0, axis=1) * 2
        keep = ok.ravel().astype(bool) & np.isfinite(error) & (error < self.config.fb_px)
        a, b = [(p[keep] + 0.5) * 2 - 0.5 for p in (p0, p1)]
        return a, b


def segment(image, model, processor, batch_size=8):
    mask = np.zeros(image.shape[:2], np.uint8)
    allowed = (6, 11)

    areas = list(tiles(image.shape[:2]))
    for begin in range(0, len(areas), batch_size):
        batch = areas[begin : begin + batch_size]
        crops = [cv2.cvtColor(image[a:b, c:d], cv2.COLOR_BGR2RGB) for _, (a, b, c, d) in batch]
        tensor = processor(images=crops, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            logits = model(**tensor).logits
            for j, ((y, y2, x, x2), (a, b, c, d)) in enumerate(batch):
                selected, labels = native_decision(logits[j], (b - a, d - c), allowed=allowed)
                mask[y:y2, x:x2] = selected[y - a : y2 - a, x - c : x2 - c]
    return mask


def original(row):
    if sha(row.image_path) != row.image_sha256:
        raise ValueError("Image changed")
    image = cv2.imread(row.image_path)
    if image is None or image.shape[:2] != (4016, 6016):
        raise ValueError("Unexpected RGB shape")
    return image


def run(view):
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    out = BASE / "frontend" / view
    if (out / "frontend.commit.json").exists():
        return verify(out, "frontend.commit.json")
    out.mkdir(parents=True, exist_ok=True)
    model_dir = WEIGHTS / "segformer"
    processor = SegformerImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = (
        SegformerForSemanticSegmentation.from_pretrained(model_dir, local_files_only=True)
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    if {int(k) for k, v in model.config.id2label.items() if v in ("road", "sidewalk")} != {6, 11}:
        raise ValueError("Unexpected labels")
    table = frames()
    table = table[table.camera_id.eq(view)]
    for row in table.itertuples():
        mask = segment(original(row), model, processor)
        if not cv2.imwrite(str(out / (name(row.frame_id) + ".png")), mask):
            raise OSError("Failed to save mask")
    del model
    torch.cuda.empty_cache()
    tracker = Tracker(projective=view != "nadir")
    log = {}
    for _, strip in table.groupby("run_id"):
        prev = last = key = None
        for row in strip.itertuples():
            im = original(row)
            mask = cv2.imread(str(out / (name(row.frame_id) + ".png")), cv2.IMREAD_GRAYSCALE)
            if prev is not None:
                tracker.mask0, tracker.mask1 = last, mask
                try:
                    a, b = tracker(prev, im)
                    save(out / (key + ".npz"), reference_xy=a, target_xy=b)
                    log[key] = None
                except (ValueError, cv2.error, np.linalg.LinAlgError) as e:
                    log[key] = str(e)
            prev, last, key = im, mask, name(row.frame_id)
    write(out / "pairs.json", log)
    seal(out, "frontend.commit.json")


def edges(view):
    out = BASE / "frontend" / view
    digest = verify(out, "frontend.commit.json")
    import json

    log = json.loads((out / "pairs.json").read_text())

    def edge(a, b):
        key = name(a)
        if log[key] is not None:
            raise ValueError(log[key])
        with np.load(out / (key + ".npz"), allow_pickle=False) as z:
            x, y = z["reference_xy"], z["target_xy"]
        _, keep = fit_image_f(x, y)
        selected = np.flatnonzero(keep)
        selected = selected[spatial_selection(y[selected], WindowConfig().max_pair_points)]
        return x[selected] + 0.5, y[selected] + 0.5, dict(raw_points=len(x), accepted_points=len(selected))

    return edge, {"frontend": digest}
