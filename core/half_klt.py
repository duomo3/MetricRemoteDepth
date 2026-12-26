from dataclasses import replace
from time import perf_counter
import cv2
import numpy as np
from .adaptive_klt import adaptive_parameters
from .loftr_motion import LoFTRConfig, fit_correspondences
from .motion import points_in_ground, prepare_ground_mask
from .oblique_geometry import ObliqueConfig
from .projective_ground import fit_projective, warp_points

T = np.array([[0.5, 0.0, -0.25], [0.0, 0.5, -0.25], [0.0, 0.0, 1.0]])


class HalfKLTMatcher:
    def __init__(self, projective):
        self.coarse_matcher = half_loftr()
        self.config = ObliqueConfig()
        self.projective = projective

    def __call__(self, image0, image1):
        self.last_points, self.last_diagnostics = None, {}
        self.rectified_reference = None
        if image0.shape != image1.shape or any(n % 2 for n in image0.shape[:2]):
            raise ValueError("Half-size KLT needs same even native dimensions")
        h, w = image0.shape[:2]
        half_images = [
            cv2.resize(im, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            for im in (image0, image1)
        ]
        self.half_grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in half_images]
        native_masks = [
            prepare_ground_mask(m, (h, w), 3) for m in (self.mask0, self.mask1)
        ]
        masks = [
            cv2.resize(m, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
            for m in native_masks
        ]
        if any(not m.any() for m in masks):
            raise ValueError("empty_allowed_background")
        if hasattr(self.coarse_matcher, "config"):
            self.coarse_matcher.config = replace(
                self.coarse_matcher.config, max_side=max(h // 2, w // 2)
            )
        start = perf_counter()
        self.coarse_matcher(
            *half_images,
            ground_mask0=masks[0],
            ground_mask1=masks[1],
            ground_erosion_px=0
        )
        self.last_diagnostics.update(
            coarse_loftr_s=perf_counter() - start,
            matching_width=w // 2,
            matching_height=h // 2,
            image_scale=0.5,
            **{
                "coarse_loftr_" + k: v
                for k, v in self.coarse_matcher.last_diagnostics.items()
            }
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
            gray0,
            maxCorners=1500,
            qualityLevel=0.008,
            minDistance=4.5,
            blockSize=3,
            mask=masks[0],
        )
        if p0 is None or len(p0) < self.config.min_tracks:
            raise ValueError("too_few_ground_corners")
        p0 = p0.reshape(-1, 2)
        guess = warp_points(p0, seed_half)
        visible = points_in_ground(guess, np.full(gray1.shape, 255, np.uint8))
        p0, guess = p0[visible], guess[visible]
        if len(p0) < self.config.min_tracks:
            raise ValueError("too_few_overlapping_ground_corners")
        params = adaptive_parameters(
            gray0.shape, float(np.median(np.linalg.norm(guess - p0, axis=1)))
        )
        win, level = params["lk_window_px"], params["selected_max_level"]
        self.last_diagnostics.update(
            params, corner_count=len(p0), parameter_pixel_units="half-size pixels"
        )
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
        keep = (
            ok.ravel().astype(bool) & np.isfinite(error) & (error < self.config.fb_px)
        )
        a, b = [(p[keep] + 0.5) * 2 - 0.5 for p in (p0, p1)]
        self.last_points = (a, b, np.zeros(len(a), bool))
        self.last_diagnostics.update(
            fb_consistent_count=len(a),
            lk_tracking_s=perf_counter() - start,
            fb_median_native_px=float(np.median(error[keep])) if keep.any() else None,
        )
        cv2.setRNGSeed(self.config.seed)
        if self.projective:
            result, selected, residual = fit_projective(a, b, self.config)
            self.last_points = a, b, selected
            self.last_diagnostics.update(
                raw_matches=len(a),
                inlier_count=int(selected.sum()),
                inlier_ratio=float(selected.mean()),
                rmse_px=float(np.sqrt(np.mean(residual[selected] ** 2)))
                if selected.any()
                else None,
            )
            if (
                selected.sum() < self.config.min_tracks
                or selected.mean() < self.config.min_inlier_ratio
            ):
                raise ValueError("insufficient_final_projective_consensus")
        else:
            result, selected = fit_correspondences(a, b, (h, w))
            self.last_points = a, b, selected
        return result


def half_loftr(device="cuda"):
    from .loftr_guided_ground import LoFTRCoarseMatcher
    from .loftr_streaming import install_streaming_loftr

    matcher = LoFTRCoarseMatcher(device=device, config=LoFTRConfig(max_side=3008))
    install_streaming_loftr(matcher.model, sequential_backbone=True)
    return matcher
