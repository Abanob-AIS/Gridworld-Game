"""
utils.py — Training utilities: seed management, logging, timing.
"""
from __future__ import annotations

import os
import time
from typing import Any

import numpy as np


def set_reproducibility() -> None:
    """Set OMP_NUM_THREADS=1 for timing reproducibility."""
    os.environ["OMP_NUM_THREADS"] = "1"


def format_time(seconds: float) -> str:
    """Format seconds into human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}m {secs:.1f}s"
