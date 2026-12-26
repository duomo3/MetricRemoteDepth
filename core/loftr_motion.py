from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from .motion import Motion, _gray, points_in_ground, prepare_ground_mask


@dataclass(frozen=True)
class LoFTRConfig:
    max_side: int = 960
    confidence: float = 0.5
    seed: int = 42

    def __post_init__(self):
        if self.max_side < 32 or not 0 <= self.confidence <= 1:
            raise ValueError("Invalid LoFTR resolution/confidence")


def network_image(gray, max_side):
    """Resize in memory preserving aspect, then pad to stride 8; JPEG unchanged."""
    h, w = gray.shape
    ratio = min(1.0, max_side / max(h, w))
    rh, rw = max(1, round(h * ratio)), max(1, round(w * ratio))
    resized = (
        cv2.resize(gray, (rw, rh), interpolation=cv2.INTER_AREA)
        if (rh, rw) != (h, w)
        else gray
    )
    padded = cv2.copyMakeBorder(
        resized, 0, (-rh) % 8, 0, (-rw) % 8, cv2.BORDER_REPLICATE
    )
    return padded, (rw / w, rh / h), (rh, rw)


def native_points(points, scales):
    # Inverse of OpenCV's pixel-centre resize mapping, separately in x and y.
    return (
        (np.asarray(points, dtype=np.float64) + 0.5) / np.asarray(scales) - 0.5
    ).astype(np.float32)


def allowed_background(
    shape, target, box, ground, erosion, radius_ratio=0.055, padding_ratio=0.75
):
    h, w = shape
    mask = (
        np.full(shape, 255, np.uint8)
        if ground is None
        else prepare_ground_mask(ground, shape, erosion)
    )
    radius = int(min(h, w) * radius_ratio)
    if target is not None and np.isfinite(target).all():
        cv2.circle(mask, tuple(int(round(v)) for v in target), radius, 0, -1)
    if box is not None:
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("Nonfinite target bbox")
        x1, y1, x2, y2 = box
        pad = max(radius, max(x2 - x1, y2 - y1) * padding_ratio)
        cv2.rectangle(
            mask,
            (int(max(0, x1 - pad)), int(max(0, y1 - pad))),
            (int(min(w, x2 + pad)), int(min(h, y2 + pad))),
            0,
            -1,
        )
    return mask


def fit_correspondences(a, b, shape):
    """Same RANSAC/similarity settings and centre displacement as classical KLT."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if len(a) < 20:
        return None, np.zeros(len(a), bool)
    affine, inliers = cv2.estimateAffinePartial2D(
        a,
        b,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=3000,
        confidence=0.995,
        refineIters=10,
    )
    if (
        affine is None
        or inliers is None
        or not np.isfinite(affine).all()
        or np.linalg.det(affine[:, :2]) <= 0
    ):
        return None, np.zeros(len(a), bool)
    selected = inliers.ravel().astype(bool)
    if selected.sum() < 12:
        return None, selected
    residual = a @ affine[:, :2].T + affine[:, 2] - b
    rmse = float(np.sqrt(np.mean(np.sum(residual[selected] ** 2, axis=1))))
    h, w = shape
    centre = np.array([w / 2.0, h / 2.0])
    displacement = affine[:, :2] @ centre + affine[:, 2] - centre
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    warped = (corners @ affine[:, :2].T + affine[:, 2]).astype(np.float32)
    overlap = float(cv2.intersectConvexConvex(corners, warped)[0] / (w * h))
    spatial = float(cv2.contourArea(cv2.convexHull(b[selected])) / (w * h))
    a00, a10 = affine[0, 0], affine[1, 0]
    return (
        Motion(
            affine,
            displacement,
            len(a),
            int(selected.sum()),
            float(selected.mean()),
            rmse,
            float(np.arctan2(a10, a00)),
            float(np.hypot(a00, a10)),
            overlap,
            spatial,
        ),
        selected,
    )


class LoFTRMatcher:
    def __init__(self, weights=None, device="cuda", config=None, model=None):
        import torch

        self.torch = torch
        self.config = config or LoFTRConfig()
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable; select --device cpu explicitly"
            )
        started = perf_counter()
        torch.manual_seed(self.config.seed)
        # Disable TF32 for subpixel geometry reproducibility; no AMP/FP16.
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.weights_path = None
        if model is None:
            import kornia
            from kornia.feature import LoFTR

            self.weights_path = (
                Path(weights)
                if weights
                else Path(torch.hub.get_dir()) / "checkpoints/loftr_outdoor.ckpt"
            )
            if not self.weights_path.is_file():
                raise FileNotFoundError(
                    f"Frozen outdoor weights required: {self.weights_path}"
                )
            model = LoFTR(pretrained=None)
            payload = torch.load(
                self.weights_path, map_location="cpu", weights_only=True
            )
            model.load_state_dict(payload["state_dict"])
            self.kornia_version = kornia.__version__
        else:
            self.kornia_version = "injected_test_model"
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.synchronize()
        self.load_s = perf_counter() - started
        self.last_diagnostics = {}
        self.last_points = None

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def metadata(self):
        return dict(
            backend="LoFTR",
            pretrained="outdoor",
            config=asdict(self.config),
            weights_path=str(self.weights_path.resolve())
            if self.weights_path
            else None,
            weights_sha256=hashlib.sha256(self.weights_path.read_bytes()).hexdigest()
            if self.weights_path
            else None,
            parameter_count=sum(p.numel() for p in self.model.parameters()),
            training=False,
            all_parameters_frozen=all(
                not p.requires_grad for p in self.model.parameters()
            ),
            device=str(self.device),
            kornia_version=self.kornia_version,
            torch_version=self.torch.__version__,
            model_loading_s=self.load_s,
            precision="float32; TF32 disabled",
            mask_policy="Full-image encoding; confidence and both native endpoints filtered before RANSAC",
            resize_policy="In-memory aspect-preserving resize, bottom/right replicate padding to 8; half-pixel inverse to native",
            ransac_threshold_native_px=3.0,
        )

    def __call__(
        self,
        image0,
        image1,
        target0=None,
        target1=None,
        bbox0=None,
        bbox1=None,
        ground_mask0=None,
        ground_mask1=None,
        ground_erosion_px=3,
        **kwargs,
    ):
        gray0, gray1 = _gray(image0), _gray(image1)
        if gray0.shape != gray1.shape:
            raise ValueError("Image resolutions differ; refusing implicit resizing")
        if (ground_mask0 is None) != (ground_mask1 is None):
            raise ValueError("Both ground masks required; no fallback")
        masks = [
            allowed_background(gray0.shape, point, box, ground, ground_erosion_px)
            for point, box, ground in [
                (target0, bbox0, ground_mask0),
                (target1, bbox1, ground_mask1),
            ]
        ]
        self.last_diagnostics = dict(
            network_raw_matches=0,
            confidence_matches=0,
            background_matches=0,
            loftr_forward_s=0.0,
            loftr_ransac_s=0.0,
            matcher_rejection="",
        )
        self.last_points = None
        if any(not m.any() for m in masks):
            self.last_diagnostics["matcher_rejection"] = "empty_allowed_background"
            return None
        prepared = [network_image(g, self.config.max_side) for g in (gray0, gray1)]
        batch = {
            f"image{k}": self.torch.from_numpy(p[0].copy()).to(
                self.device, dtype=self.torch.float32
            )[None, None]
            / 255.0
            for k, p in enumerate(prepared)
        }
        self.synchronize()
        start = perf_counter()
        with self.torch.inference_mode():
            output = self.model(batch)
        self.synchronize()
        self.last_diagnostics["loftr_forward_s"] = perf_counter() - start
        points = [output[f"keypoints{k}"].detach().cpu().numpy() for k in (0, 1)]
        confidence = output["confidence"].detach().cpu().numpy()
        self.last_diagnostics["network_raw_matches"] = len(confidence)
        valid = np.isfinite(confidence) & (confidence >= self.config.confidence)
        self.last_diagnostics["confidence_matches"] = int(valid.sum())
        native = [native_points(p, prep[1]) for p, prep in zip(points, prepared)]
        # Reject padded and out-of-image outputs rather than clipping them in.
        for p, prep, np_, mask in zip(points, prepared, native, masks):
            rh, rw = prep[2]
            valid &= (
                np.isfinite(p).all(axis=1)
                & (p[:, 0] >= 0)
                & (p[:, 0] < rw)
                & (p[:, 1] >= 0)
                & (p[:, 1] < rh)
            )
            valid &= points_in_ground(np_, mask)
        a, b = (p[valid] for p in native)
        self.last_diagnostics["background_matches"] = len(a)
        cv2.setRNGSeed(self.config.seed)
        start = perf_counter()
        motion, selected = fit_correspondences(a, b, gray0.shape)
        self.last_diagnostics["loftr_ransac_s"] = perf_counter() - start
        self.last_points = (a, b, selected)
        if motion is None:
            self.last_diagnostics["matcher_rejection"] = (
                "too_few_background_matches" if len(a) < 20 else "ransac_failed"
            )
        return motion
