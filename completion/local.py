"""Native-resolution boundary-aware local calibration, without GT inputs.

G1 is immutable in the published hybrid product. A log-scale correction field
fits reliable G1/G11 ratios and diffuses on an RGB/DA2-guided image graph. Only
holes receive the corrected model field. This is model-assisted completion,
not new triangulated evidence and not a modification of geometric G1.
"""
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F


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
    """Controlled ablation: identical G11 holes, exact original G1 observations."""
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
        return torch.zeros_like(rhs), dict(
            iterations=0, relative_residual=0.0, converged=True
        )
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
        if (
            iterations % 8 == 0
            and float(torch.linalg.vector_norm(r)) <= norm * config.cg_tolerance
        ):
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
def local_complete(
    base, geometry, confidence, reference_count, rgb, *, device="cpu", config=None
):
    config = config or LocalConfig()
    base = np.asarray(base, dtype="f4")
    geometry = np.asarray(geometry, dtype="f4")
    confidence = np.asarray(confidence, dtype="f4")
    rgb = np.asarray(rgb, dtype="f4")
    if rgb.max(initial=0) > 1.5:
        rgb = rgb / 255.0
    if (
        base.shape != geometry.shape
        or confidence.shape != base.shape
        or rgb.shape != (*base.shape, 3)
    ):
        raise ValueError("Input shapes differ")
    if not np.isfinite(base).all() or (base <= 0).any():
        raise ValueError("G11 field must be finite positive optical depth")
    if not np.isfinite(rgb).all():
        raise ValueError("Invalid RGB guide")
    preserved, observed = preserve_only(base, geometry)
    reliable = observed & np.isfinite(confidence) & (confidence >= config.minimum_ncc)
    weight = np.zeros(base.shape, "f4")
    weight[reliable] = np.maximum(
        0.05,
        np.clip(
            (confidence[reliable] - config.minimum_ncc) / (1 - config.minimum_ncc), 0, 1
        ),
    )
    if reference_count is not None:
        support = np.asarray(reference_count, dtype="f4")
        if support.shape != base.shape:
            raise ValueError("Reference-count shape differs")
        weight[reliable] *= np.maximum(
            0.05, support[reliable] / (support[reliable] + 1)
        )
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
        robust = torch.clamp(
            config.huber_log_delta / (abs(correction - target) + 1e-12), max=1.0
        )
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
        raise AssertionError("G1 values changed")
    source = np.full(
        base.shape, 3, "u1"
    )  # Global model fallback in weakly supported holes.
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
        correction="log depth ratio field; G1 only; RGB and DA2 edge-weighted graph",
        confidence_calibrated=False,
        GT_used=False,
    )
    return (
        dict(
            depth_optical_m=final,
            valid_mask=np.ones(base.shape, bool),
            depth_source=source,
            geometry_original_depth_m=geometry.copy(),
            geometry_valid_mask=observed,
            completed_only_mask=~observed,
            local_log_scale_correction=correction_np,
            propagation_support_uncalibrated=support_np,
        ),
        diagnostic,
    )
