"""Robust inverse-depth alignment and edge-aware local correction in holes."""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.ndimage import binary_dilation
from scipy.optimize import lsq_linear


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


def sample_indices(mask, cells, config):
    ids = np.flatnonzero(mask)
    rng = np.random.default_rng(config.seed)
    chosen = []
    cap = max(1, config.max_samples // config.grid**2)
    cell_values = cells.ravel()[ids]
    for c in np.unique(cell_values):
        group = ids[cell_values == c]
        if len(group) > cap:
            group = rng.choice(group, cap, replace=False)
        chosen.append(group)
    ids = np.concatenate(chosen) if chosen else np.array([], dtype="i8")
    return np.sort(ids)


def align(q, geometry, confidence, reference_count=None, *, config=None):
    """Fit relative inverse depth to spatially balanced geometric observations."""
    config = config or AlignmentConfig()
    q = np.asarray(q, dtype="f4")
    geometry = np.asarray(geometry, dtype="f4")
    confidence = np.asarray(confidence, dtype="f4")
    if q.shape != geometry.shape or confidence.shape != q.shape:
        raise ValueError("Input shapes differ")
    if not np.isfinite(q).all():
        raise ValueError("Invalid relative prior")
    fit_mask, heldout, original, cells = anchor_partition(geometry, confidence, config)
    selected = sample_indices(fit_mask, cells, config)
    if len(selected) < config.min_anchors:
        raise ValueError("insufficient_reliable_geometry_anchors")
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
    weight = np.maximum(0.05, np.clip((confidence.ravel()[selected] - 0.9) / 0.1, 0, 1))
    if reference_count is not None:
        support = np.asarray(reference_count).ravel()[selected].astype("f8")
        weight *= np.maximum(0.05, support / (support + 1.0))
    robust = np.ones_like(y)
    rounds = config.irls_steps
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
            config.inverse_noise_floor, 1.4826 * float(np.median(abs(residual - np.median(residual))))
        )
        robust = np.minimum(1.0, config.huber_delta * sigma / np.maximum(abs(residual), 1e-12))
    if a <= 1.1e-6:
        raise ValueError("nonpositive_or_bound_limited_alignment_slope")
    inverse = (a * (q.astype("f8") - qmin) / span + c) / scale
    depth = (1.0 / inverse).astype("f4")
    if not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError("nonpositive_aligned_depth")
    hold_errors = np.abs(depth[heldout] - geometry[heldout])
    diagnostics = dict(
        config=asdict(config),
        scale_from_geometry_m=scale,
        q_min=qmin,
        q_anchor_span=span,
        affine_a_inverse_m=a / (span * scale),
        affine_b_inverse_m=(c - a * qmin / span) / scale,
        design_condition_number=float(np.linalg.cond(design)),
        geometry_valid_pixels=int(original.sum()),
        eligible_fit_pixels=int(fit_mask.sum()),
        fitted_anchor_count=len(selected),
        represented_cells=int(np.unique(cells.ravel()[selected]).size),
        geometry_spatial_holdout_pixels=int(heldout.sum()),
        geometry_holdout_MAE_m=float(hold_errors.mean()) if len(hold_errors) else None,
        geometry_holdout_is_GT_accuracy=False,
        robust_inverse_residual_scale=sigma,
        fit_seed_MAE_m=float(np.mean(abs(depth.ravel()[selected] - geometry.ravel()[selected]))),
        original_geometry_values_overwritten_into_result=False,
        output_is_model_defined_everywhere=True,
        GT_used=False,
    )
    return depth, fit_mask, heldout, diagnostics


@dataclass(frozen=True)
class LocalConfig:
    minimum_ncc: float = 0.90
    color_sigma: float = 0.12
    log_depth_edge_sigma: float = 0.005
    edge_floor: float = 1e-5
    anchor_strength: float = 10.0
    global_screening: float = 0.001
    huber_log_delta: float = 0.01
    robust_rounds: int = 3
    cg_iterations: int = 1500
    cg_tolerance: float = 3e-5
    support_threshold: float = 0.1


def preserve_only(base, geometry):
    """Copy all valid geometric observations into the aligned depth field."""
    base = np.asarray(base, dtype="f4")
    geometry = np.asarray(geometry, dtype="f4")
    if base.shape != geometry.shape:
        raise ValueError("Input shapes differ")
    observed = np.isfinite(geometry) & (geometry > 0)
    depth = base.copy()
    depth[observed] = geometry[observed]
    return depth, observed


def _pcg(diagonal, horizontal, vertical, rhs, initial, config):
    """Matrix-free SPD solve; explicitly audit the final true residual."""
    degree = torch.zeros_like(rhs)
    degree[:, :-1] += horizontal
    degree[:, 1:] += horizontal
    degree[:-1, :] += vertical
    degree[1:, :] += vertical
    total = degree + diagonal

    def multiply(x):
        y = total * x
        y[:, :-1] -= horizontal * x[:, 1:]
        y[:, 1:] -= horizontal * x[:, :-1]
        y[:-1, :] -= vertical * x[1:, :]
        y[1:, :] -= vertical * x[:-1, :]
        return y

    norm = float(torch.linalg.vector_norm(rhs))
    if norm < 1e-20:
        return torch.zeros_like(rhs), dict(iterations=0, relative_residual=0.0, converged=True)
    x = initial.clone()
    r = rhs - multiply(x)
    z = r / total
    p = z.clone()
    rz = torch.sum(r * z)
    iterations = 0
    reason = "iteration_limit"
    for k in range(config.cg_iterations):
        ap = multiply(p)
        denom = torch.sum(p * ap)
        if not torch.isfinite(denom) or float(denom) <= 0:
            reason = "nonpositive_search_curvature"
            break
        alpha = rz / denom
        x += alpha * p
        r -= alpha * ap
        iterations = k + 1
        if iterations % 32 == 0:
            r = rhs - multiply(x)
        if iterations % 8 == 0 and float(torch.linalg.vector_norm(r)) <= norm * config.cg_tolerance:
            reason = "relative_residual"
            break
        z = r / total
        next_rz = torch.sum(r * z)
        p = z + (next_rz / rz) * p
        rz = next_rz
    residual = rhs - multiply(x)
    actual = float(torch.linalg.vector_norm(residual)) / norm
    return x, dict(
        iterations=iterations,
        relative_residual=actual,
        converged=bool(np.isfinite(actual) and actual <= config.cg_tolerance * 1.1),
        stop=reason,
    )


@torch.inference_mode()
def local_complete(base, geometry, confidence, reference_count, rgb, *, device="cpu", config=None):
    config = config or LocalConfig()
    base = np.asarray(base, dtype="f4")
    geometry = np.asarray(geometry, dtype="f4")
    confidence = np.asarray(confidence, dtype="f4")
    rgb = np.asarray(rgb, dtype="f4")
    if rgb.max(initial=0) > 1.5:
        rgb = rgb / 255.0
    if base.shape != geometry.shape or confidence.shape != base.shape or rgb.shape != (*base.shape, 3):
        raise ValueError("Input shapes differ")
    if not np.isfinite(base).all() or (base <= 0).any():
        raise ValueError("Aligned field must be finite positive optical depth")
    if not np.isfinite(rgb).all():
        raise ValueError("Invalid RGB guide")
    preserved, observed = preserve_only(base, geometry)
    reliable = observed & np.isfinite(confidence) & (confidence >= config.minimum_ncc)
    weight = np.zeros(base.shape, "f4")
    weight[reliable] = np.maximum(
        0.05, np.clip((confidence[reliable] - config.minimum_ncc) / (1 - config.minimum_ncc), 0, 1)
    )
    if reference_count is not None:
        support = np.asarray(reference_count, dtype="f4")
        if support.shape != base.shape:
            raise ValueError("Reference-count shape differs")
        weight[reliable] *= np.maximum(0.05, support[reliable] / (support[reliable] + 1))
    ratio = np.zeros(base.shape, "f4")
    ratio[reliable] = np.log(geometry[reliable] / base[reliable])
    t = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)
    d = t(base)
    color = t(rgb)
    log_d = torch.log(d)

    def affinity(a, b, c, e):
        color_term = torch.mean((a - b) ** 2, dim=-1) / (config.color_sigma**2)
        depth_term = ((c - e) / config.log_depth_edge_sigma) ** 2
        return torch.exp(-0.5 * (color_term + depth_term)).clamp_min(config.edge_floor)

    wh = affinity(color[:, :-1], color[:, 1:], log_d[:, :-1], log_d[:, 1:])
    wv = affinity(color[:-1, :], color[1:, :], log_d[:-1, :], log_d[1:, :])
    target = t(ratio)
    anchor = t(weight) * config.anchor_strength
    robust = torch.ones_like(anchor)
    correction = torch.zeros_like(anchor)
    diagnostics = []
    for _ in range(config.robust_rounds):
        data = anchor * robust
        diagonal = data + config.global_screening
        correction, info = _pcg(diagonal, wh, wv, data * target, correction, config)
        diagnostics.append(info)
        if not info["converged"]:
            break
        robust = torch.clamp(config.huber_log_delta / (abs(correction - target) + 1e-12), max=1.0)
    converged = all(i["converged"] for i in diagnostics)
    support_info = None
    propagation = torch.zeros_like(anchor)
    if converged:
        propagation, support_info = _pcg(
            data + config.global_screening, wh, wv, data, torch.ones_like(data), config
        )
        converged = converged and support_info["converged"]
    correction_np = correction.cpu().numpy()
    support_np = np.clip(propagation.cpu().numpy(), 0, 1)
    final = preserved.copy()
    # Failed solves are disclosed and fall back to the preserved-only ablation.
    if converged:
        holes = ~observed
        final[holes] = (base[holes] * np.exp(correction_np[holes])).astype("f4")
    else:
        correction_np[:] = 0
        support_np[:] = 0
    if not np.isfinite(final).all() or (final <= 0).any():
        raise ValueError("Nonpositive completed depth")
    if not np.array_equal(final[observed], geometry[observed]):
        raise AssertionError("Geometric depths changed")
    source = np.full(base.shape, 3, "u1")  # Global model fallback in weakly supported holes.
    if converged:
        source[(~observed) & (support_np >= config.support_threshold)] = 4
    source[observed] = 1
    diagnostic = dict(
        config=asdict(config),
        solver_device=str(device),
        geometry_pixels=int(observed.sum()),
        geometric_values_bitwise_preserved=True,
        changed_geometry_pixels=0,
        reliable_propagation_anchors=int(reliable.sum()),
        completed_pixels=int((~observed).sum()),
        locally_supported_hole_pixels=int((source == 4).sum()),
        global_fallback_hole_pixels=int((source == 3).sum()),
        solver_converged=bool(converged),
        correction_solves=diagnostics,
        support_solve=support_info,
        maximum_absolute_log_correction=float(abs(correction_np).max()),
        correction="log depth ratio field; geometry anchors on an RGB and relative-depth graph",
        confidence_calibrated=False,
        GT_used=False,
    )
    return dict(
        depth_optical_m=final,
        valid_mask=np.ones(base.shape, bool),
        depth_source=source,
        geometry_original_depth_m=geometry.copy(),
        geometry_valid_mask=observed,
        completed_only_mask=~observed,
        local_log_scale_correction=correction_np,
        propagation_support_uncalibrated=support_np,
    ), diagnostic
