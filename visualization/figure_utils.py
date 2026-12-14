"""figure_utils.py — Shared figure export helper.

Every report figure is written twice:
  * ``report/figures/<stem>.pdf``      — vector, used by the LaTeX report,
  * ``report/figures/<stem>.png``      — 300 dpi, used by the markdown report,
  * ``experiments/figures/<stem>.png`` — 300 dpi working copy.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURE_DIRS: tuple[Path, ...] = (Path("experiments/figures"), Path("report/figures"))


def save_figure(fig: plt.Figure, stem: str, dpi: int = 300) -> None:
    """Save *fig* as PDF + PNG in every figure directory, then close it."""
    for directory in FIGURE_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(directory / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {stem}.pdf / {stem}.png")
