"""Two global parameters only; no geometric pixel overwrite or propagation."""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.optimize import lsq_linear
from scipy.ndimage import binary_dilation


@dataclass(frozen=True)
class AlignmentConfig:
    min_anchors: int = 500
    minimum_ncc: float = 0.90
    max_samples: int = 65536
    grid: int = 16
    holdout_modulus: int = 5
    holdout_buffer_px: int = 4
    irls_steps: int = 12
    huber_delta: float = 1.5
    inverse_noise_floor: float = 0.002
    minimum_normalized_inverse: float = 0.02
    seed: int = 2026


def anchor_partition(depth, confidence, config):
    valid = np.isfinite(depth) & (depth > 0)
    reliable = valid & np.isfinite(confidence) & (confidence >= config.minimum_ncc)
    h, w = depth.shape
    yy, xx = np.indices((h, w), dtype="i4")
    cell = (yy * config.grid // h) * config.grid + xx * config.grid // w
    withheld = (cell % config.holdout_modulus) == 0
    excluded = (
        binary_dilation(withheld, iterations=config.holdout_buffer_px)
        if config.holdout_buffer_px
        else withheld
    )
    return reliable & ~excluded, reliable & withheld, valid, cell


def sample_indices(mask, cells, config, balanced):
    ids = np.flatnonzero(mask)
    rng = np.random.default_rng(config.seed)
    if balanced:
        chosen = []
        cap = max(1, config.max_samples // config.grid**2)
        cell_values = cells.ravel()[ids]
        for c in np.unique(cell_values):
            group = ids[cell_values == c]
            if len(group) > cap:
                group = rng.choice(group, cap, replace=False)
            chosen.append(group)
        ids = np.concatenate(chosen) if chosen else np.array([], dtype="i8")
    elif len(ids) > config.max_samples:
        ids = rng.choice(ids, config.max_samples, replace=False)
    return np.sort(ids)


def align(q, geometry, confidence, reference_count=None, *, variant="G9", config=None):
    """Return a complete DA2-defined depth field calibrated to G1 observations.

    G9: unweighted least squares. G10: quality-weighted Huber IRLS using the
    same uniformly sampled observations. G11: G10 with spatially balanced samples.
    No world calibration, official depth, or target-coordinate argument exists.
    """
    config = config or AlignmentConfig()
    if variant not in ["G9", "G10", "G11"]:
        raise ValueError("Unknown global alignment variant")
    q = np.asarray(q, dtype="f4")
    geometry = np.asarray(geometry, dtype="f4")
    confidence = np.asarray(confidence, dtype="f4")
    if q.shape != geometry.shape or confidence.shape != q.shape:
        raise ValueError("Input shapes differ")
    if not np.isfinite(q).all():
        raise ValueError("Invalid relative prior")
    fit_mask, heldout, original, cells = anchor_partition(geometry, confidence, config)
    selected = sample_indices(fit_mask, cells, config, balanced=variant == "G11")
    if len(selected) < config.min_anchors:
        raise ValueError("insufficient_reliable_G1_anchors")
    x = q.ravel()[selected].astype("f8")
    span = float(np.percentile(x, 95) - np.percentile(x, 5))
    if span <= max(1.0, float(np.median(abs(x)))) * 1e-6:
        raise ValueError("relative_prior_rank_deficient")
    scale = float(np.median(geometry.ravel()[selected]))
    y = scale / geometry.ravel()[selected].astype("f8")
    # Positive slope and a positive value at the minimum score guarantee
    # positive inverse depth across the entire image without clipping depth.
    qmin = float(q.min())
    xn = (x - qmin) / span
    design = np.column_stack((xn, np.ones_like(xn)))
    if np.linalg.cond(design) > 1e6:
        raise ValueError("ill_conditioned_alignment")
    weight = np.ones_like(y)
    if variant != "G9":
        weight = np.maximum(
            0.05, np.clip((confidence.ravel()[selected] - 0.9) / 0.1, 0, 1)
        )
        if reference_count is not None:
            support = np.asarray(reference_count).ravel()[selected].astype("f8")
            weight *= np.maximum(0.05, support / (support + 1.0))
    robust = np.ones_like(y)
    rounds = 1 if variant == "G9" else config.irls_steps
    for _ in range(rounds):
        w = np.sqrt(weight * robust)
        solution = lsq_linear(
            design * w[:, None],
            y * w,
            bounds=([1e-6, config.minimum_normalized_inverse], [np.inf, np.inf]),
            tol=1e-10,
        )
        if not solution.success:
            raise ValueError("global_alignment_solver_failed")
        a, c = map(float, solution.x)
        residual = design @ solution.x - y
        sigma = max(
            config.inverse_noise_floor,
            1.4826 * float(np.median(abs(residual - np.median(residual)))),
        )
        robust = np.minimum(
            1.0, config.huber_delta * sigma / np.maximum(abs(residual), 1e-12)
        )
    if a <= 1.1e-6:
        raise ValueError("nonpositive_or_bound_limited_alignment_slope")
    inverse = (a * (q.astype("f8") - qmin) / span + c) / scale
    depth = (1.0 / inverse).astype("f4")
    if not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError("nonpositive_aligned_depth")
    hold_errors = np.abs(depth[heldout] - geometry[heldout])
    diagnostics = dict(
        variant=variant,
        config=asdict(config),
        scale_from_G1_m=scale,
        q_min=qmin,
        q_anchor_span=span,
        affine_a_inverse_m=a / (span * scale),
        affine_b_inverse_m=(c - a * qmin / span) / scale,
        design_condition_number=float(np.linalg.cond(design)),
        G1_valid_pixels=int(original.sum()),
        eligible_fit_pixels=int(fit_mask.sum()),
        fitted_anchor_count=len(selected),
        represented_cells=int(np.unique(cells.ravel()[selected]).size),
        G1_spatial_holdout_pixels=int(heldout.sum()),
        G1_holdout_MAE_m=float(hold_errors.mean()) if len(hold_errors) else None,
        G1_holdout_is_GT_accuracy=False,
        robust_inverse_residual_scale=sigma,
        fit_seed_MAE_m=float(
            np.mean(abs(depth.ravel()[selected] - geometry.ravel()[selected]))
        ),
        original_G1_values_overwritten_into_result=False,
        output_is_model_defined_everywhere=True,
        GT_used=False,
    )
    return depth, fit_mask, heldout, diagnostics
