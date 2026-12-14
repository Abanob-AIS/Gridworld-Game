"""
metrics.py — Metric calculations for evaluation.
"""
from __future__ import annotations

from typing import Any

import numpy as np

import config as cfg


def sample_efficiency(
    episode_returns: list[float],
    cumulative_steps: list[int],
    reference_return: float,
    threshold: float = cfg.SAMPLE_EFFICIENCY_THRESHOLD,
    window: int = cfg.SAMPLE_EFF_WINDOW,
) -> dict[str, Any]:
    """Find the first episode/step where rolling-window mean return
    reaches threshold * reference_return.

    Returns dict with episode_reached, steps_reached, or None if never.
    """
    target = threshold * reference_return
    returns_arr = np.array(episode_returns)

    for i in range(window - 1, len(returns_arr)):
        rolling_mean = np.mean(returns_arr[i - window + 1 : i + 1])
        if rolling_mean >= target:
            return {
                "episode_reached": i + 1,
                "steps_reached": cumulative_steps[i] if i < len(cumulative_steps) else None,
                "rolling_mean_at_threshold": float(rolling_mean),
                "target_return": target,
                "reference_return": reference_return,
            }

    return {
        "episode_reached": None,
        "steps_reached": None,
        "rolling_mean_at_threshold": None,
        "target_return": target,
        "reference_return": reference_return,
    }
