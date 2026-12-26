from dataclasses import dataclass
import numpy as np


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
    window = int(
        np.clip(
            25 + 3 * np.ceil(np.log2(resolution_scale)),
            config.min_window,
            config.max_window,
        )
    )
    if window % 2 == 0:
        window = min(config.max_window, window + 1)
    desired = max(
        config.min_level,
        int(
            np.ceil(
                np.log2(
                    max(
                        1.0, motion_px / (window * config.coarse_motion_window_fraction)
                    )
                )
            )
        ),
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
