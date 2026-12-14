"""
policy_viz.py — Policy arrow and value heatmap visualizations.

Generates:
  - Policy arrows overlaid on the grid for VI and QL
  - Value heatmaps (V-values per position for a given treasure mask)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import config as cfg
from visualization.figure_utils import save_figure
from environment.grid_map import (
    MAP_INFO,
    CELL_WALL,
    CELL_GOAL,
    CELL_TRAP,
    CELL_TREASURE,
    CELL_START,
    CELL_TYPE_TO_CHAR,
    NUM_TREASURE_MASKS,
    pos_to_index,
    state_id,
    index_to_pos,
    split_state_id,
)

FIGURES_DIR = Path("experiments/figures")

# Arrow directions for actions: UP, DOWN, LEFT, RIGHT
_ARROW_DX = [0, 0, -0.3, 0.3]
_ARROW_DY = [0.3, -0.3, 0, 0]
_ACTION_SYMBOLS = ["↑", "↓", "←", "→"]


def _draw_grid(ax, grid: np.ndarray, title: str = "") -> None:
    """Draw the grid background with cell types."""
    rows, cols = grid.shape
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)

    colors = {
        0: "#FFFFFF",   # empty
        1: "#404040",   # wall
        2: "#FFD700",   # treasure
        3: "#FF4444",   # trap
        4: "#90EE90",   # start
        5: "#4169E1",   # goal
    }

    for r in range(rows):
        for c in range(cols):
            cell = int(grid[r, c])
            rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                 facecolor=colors.get(cell, "#FFFFFF"),
                                 edgecolor="black", linewidth=0.5)
            ax.add_patch(rect)
            if cell == CELL_WALL:
                ax.text(c, r, "W", ha="center", va="center", fontsize=7, color="white")
            elif cell == CELL_TREASURE:
                ax.text(c, r, "T", ha="center", va="center", fontsize=7, fontweight="bold")
            elif cell == CELL_TRAP:
                ax.text(c, r, "X", ha="center", va="center", fontsize=7, color="white")
            elif cell == CELL_START:
                ax.text(c, r, "A", ha="center", va="center", fontsize=7)
            elif cell == CELL_GOAL:
                ax.text(c, r, "G", ha="center", va="center", fontsize=7, color="white")

    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.tick_params(labelsize=7)


def plot_policy_arrows(
    policy: np.ndarray,
    treasure_mask: int = 0,
    title: str = "Policy",
    stem: str | None = None,
) -> None:
    """Plot policy arrows on the grid for a given treasure mask.

    *stem* is the output figure name (PDF + PNG); ``None`` keeps it in memory.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    _draw_grid(ax, MAP_INFO.grid, title)

    for r in range(cfg.GRID_SIZE):
        for c in range(cfg.GRID_SIZE):
            if MAP_INFO.grid[r, c] == CELL_WALL:
                continue
            if (r, c) == MAP_INFO.goal_pos:
                continue

            s = state_id(pos_to_index(r, c), treasure_mask)
            a = int(policy[s])
            dx, dy = _ARROW_DX[a], _ARROW_DY[a]
            ax.annotate("", xy=(c + dx, r - dy), xytext=(c, r),
                        arrowprops=dict(arrowstyle="->", color="darkblue", lw=1.5))

    plt.tight_layout()
    if stem:
        save_figure(fig, stem)
    else:
        plt.close(fig)


def plot_value_heatmap(
    V: np.ndarray,
    treasure_mask: int = 0,
    title: str = "Value Function",
    stem: str | None = None,
) -> None:
    """Plot V-values as a heatmap for a given treasure mask."""
    grid_vals = np.full((cfg.GRID_SIZE, cfg.GRID_SIZE), np.nan)

    for r in range(cfg.GRID_SIZE):
        for c in range(cfg.GRID_SIZE):
            if MAP_INFO.grid[r, c] == CELL_WALL:
                continue
            s = state_id(pos_to_index(r, c), treasure_mask)
            grid_vals[r, c] = V[s]

    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad("gray")
    im = ax.imshow(grid_vals, cmap=cmap, interpolation="nearest")
    plt.colorbar(im, ax=ax, label="V(s)")

    for r in range(cfg.GRID_SIZE):
        for c in range(cfg.GRID_SIZE):
            if not np.isnan(grid_vals[r, c]):
                ax.text(c, r, f"{grid_vals[r, c]:.0f}", ha="center", va="center",
                        fontsize=6, fontweight="bold")
            else:
                ax.text(c, r, "W", ha="center", va="center", fontsize=7, color="white")

    ax.set_title(title, fontsize=12)
    ax.set_xticks(range(cfg.GRID_SIZE))
    ax.set_yticks(range(cfg.GRID_SIZE))

    plt.tight_layout()
    if stem:
        save_figure(fig, stem)
    else:
        plt.close(fig)


def generate_policy_viz(
    checkpoints_dir: Path = Path("experiments/checkpoints"),
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Generate policy + value visualizations for VI."""
    output_dir.mkdir(parents=True, exist_ok=True)

    vi_path = checkpoints_dir / "vi_stochastic.npz"
    if not vi_path.exists():
        print("  VI checkpoint not found, skipping policy viz.")
        return

    data = np.load(vi_path)
    V = data["V"]
    policy = data["policy"]

    # Mask 0: no treasures collected
    plot_policy_arrows(policy, treasure_mask=0,
                       title="VI Policy (mask=00000, no treasures)",
                       stem="vi_policy_mask0")
    plot_value_heatmap(V, treasure_mask=0,
                       title="VI Value Function (mask=00000)",
                       stem="vi_value_mask0")

    # Mask with 2 treasures collected (T0 and T2 → bits 0 and 2 → mask = 5)
    mask_2t = 0b00101  # T0 and T2 collected
    plot_policy_arrows(policy, treasure_mask=mask_2t,
                       title="VI Policy (mask=00101, T0+T2 collected)",
                       stem="vi_policy_mask5")
    plot_value_heatmap(V, treasure_mask=mask_2t,
                       title="VI Value Function (mask=00101, T0+T2 collected)",
                       stem="vi_value_mask5")

    print("  Policy visualizations generated.")


if __name__ == "__main__":
    generate_policy_viz()
