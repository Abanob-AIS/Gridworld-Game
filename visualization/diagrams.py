"""diagrams.py — Publication-quality design diagrams for the report.

Every diagram is drawn with matplotlib primitives (no Graphviz) and saved as a
vector PDF plus a 300-dpi PNG in both ``report/figures`` and
``experiments/figures``:

  fig_env_map              environment illustration with legend
  fig_state_representation state encoding: position one-hot + treasure bitmask
  fig_mdp                  MDP / state-transition diagram (slip + terminals)
  fig_env_logic            environment step flowchart
  fig_algo_vi              Value Iteration flowchart
  fig_algo_ql              Q-Learning flowchart
  fig_algo_rf              REINFORCE network + training loop
  fig_pipeline             experiment pipeline
  fig_bonus_variants       the three held-out variants

Usage:
    python -m visualization.diagrams
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from environment.grid_map import (
    CELL_GOAL,
    CELL_START,
    CELL_TRAP,
    CELL_TREASURE,
    CELL_WALL,
    MAP_INFO,
)

FIGURE_DIRS = (Path("report/figures"), Path("experiments/figures"))

# ── Shared palette (colour-blind friendly) ──
INK = "#1A1A1A"
GRID = "#B0B0B0"
EMPTY = "#FFFFFF"
WALL = "#3C3C3C"
GOLD = "#F2C230"
RED = "#C62828"
GREEN = "#2E7D32"
BLUE = "#1565C0"
ORANGE = "#E65100"
PALE_BLUE = "#E3F2FD"
PALE_GREEN = "#E8F5E9"
PALE_GREY = "#F2F2F2"
PALE_ORANGE = "#FFF3E0"

plt.rcParams.update({
    "font.size": 9,
    "axes.linewidth": 0.6,
    "mathtext.fontset": "dejavusans",
    "savefig.facecolor": "white",
})


# ══════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════

def _save(fig: plt.Figure, stem: str) -> None:
    """Write the figure as PDF + 300-dpi PNG into both figure directories."""
    for directory in FIGURE_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(directory / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.pdf / .png")


def _box(
    ax: plt.Axes,
    x: float, y: float, w: float, h: float,
    text: str,
    face: str = PALE_BLUE,
    edge: str = INK,
    fontsize: float = 8.5,
    weight: str = "normal",
    rounded: bool = True,
    align: str = "center",
) -> FancyBboxPatch:
    """Draw a rounded box with centred text.  (x, y) is the lower-left corner."""
    style = "round,pad=0.02,rounding_size=0.12" if rounded else "square,pad=0.02"
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=style,
        facecolor=face, edgecolor=edge, linewidth=0.8, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize, color=INK,
        fontweight=weight, zorder=3, linespacing=1.35,
    )
    return patch


def _diamond(
    ax: plt.Axes,
    cx: float, cy: float, w: float, h: float,
    text: str,
    face: str = PALE_ORANGE,
    fontsize: float = 8,
) -> None:
    """Draw a decision diamond centred at (cx, cy)."""
    points = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    ax.add_patch(Polygon(points, closed=True, facecolor=face, edgecolor=INK,
                         linewidth=0.8, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, zorder=3)


def _arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    text: str | None = None,
    color: str = INK,
    rad: float = 0.0,
    lw: float = 1.0,
    fontsize: float = 7.5,
    text_offset: tuple[float, float] = (0.0, 0.12),
) -> None:
    """Draw an arrow with an optional label."""
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=9,
        color=color, linewidth=lw, zorder=1,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=1, shrinkB=1,
    ))
    if text:
        ax.text(
            (start[0] + end[0]) / 2 + text_offset[0],
            (start[1] + end[1]) / 2 + text_offset[1],
            text, ha="center", va="bottom", fontsize=fontsize, color=color, zorder=4,
        )


def _canvas(width: float, height: float, xlim=(0, 10), ylim=(0, 10)):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


# ══════════════════════════════════════════════════════════════
# 1. Environment map
# ══════════════════════════════════════════════════════════════

def draw_env_map() -> None:
    grid = MAP_INFO.grid
    n = cfg.GRID_SIZE
    fig, ax = plt.subplots(figsize=(5.0, 5.4))
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(n + 0.55, -0.9)
    ax.set_aspect("equal")
    ax.axis("off")

    colors = {
        0: EMPTY, CELL_WALL: WALL, CELL_TREASURE: GOLD,
        CELL_TRAP: RED, CELL_START: "#A5D6A7", CELL_GOAL: BLUE,
    }

    for r in range(n):
        for c in range(n):
            cell = int(grid[r, c])
            ax.add_patch(Rectangle(
                (c - 0.5, r - 0.5), 1, 1,
                facecolor=colors[cell], edgecolor=GRID, linewidth=0.6, zorder=1,
            ))
            label, colour, size, weight = "", INK, 7.5, "normal"
            if cell == CELL_WALL:
                label, colour = "W", "white"
            elif cell == CELL_TREASURE:
                pass  # labelled T0..T4 below
            elif cell == CELL_TRAP:
                label, colour, weight = "X", "white", "bold"
            elif cell == CELL_START:
                label, weight = "S", "bold"
            elif cell == CELL_GOAL:
                label, colour, weight = "G", "white", "bold"
            if label:
                ax.text(c, r, label, ha="center", va="center",
                        fontsize=size, color=colour, fontweight=weight, zorder=3)
            if cell == CELL_TRAP:
                ax.plot(c, r - 0.28, marker="v", color="white", markersize=3.5, zorder=4)

    for index, (r, c) in enumerate(MAP_INFO.treasure_positions):
        ax.text(c, r, f"T{index}", ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=INK, zorder=3)

    # Axis labels
    for i in range(n):
        ax.text(i, -0.72, str(i), ha="center", va="center", fontsize=7, color="#555555")
        ax.text(-0.74, i, str(i), ha="center", va="center", fontsize=7, color="#555555")
    ax.text(n / 2 - 0.5, n + 0.25, "column $c$", ha="center", fontsize=7.5, color="#555555")
    ax.text(-1.05, n / 2 - 0.5, "row $r$", va="center", rotation=90, fontsize=7.5, color="#555555")

    # Agent marker on start
    sr, sc = MAP_INFO.start_pos
    ax.plot(sc, sr, marker="o", markersize=9, markerfacecolor="none",
            markeredgecolor=INK, markeredgewidth=1.2, zorder=5)

    legend_items = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#A5D6A7",
               markeredgecolor=GRID, markersize=9, label="S — start (0,0)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=BLUE,
               markeredgecolor=GRID, markersize=9, label="G — goal (9,9), +100"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=GOLD,
               markeredgecolor=GRID, markersize=9, label="T0–T4 — treasure, +20"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=RED,
               markeredgecolor=GRID, markersize=9, label="X — trap, −15"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=WALL,
               markeredgecolor=GRID, markersize=9, label="W — wall (impassable)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
               markeredgecolor=INK, markersize=8, label="agent (starts at S)"),
    ]
    ax.legend(
        handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, -0.06),
        ncol=2, frameon=False, fontsize=7.4, handletextpad=0.5, columnspacing=1.0,
    )
    ax.set_title("Smart Treasure Hunter: 10×10 gridworld", fontsize=10, pad=6)
    _save(fig, "fig_env_map")


# ══════════════════════════════════════════════════════════════
# 2. State representation
# ══════════════════════════════════════════════════════════════

def draw_state_representation() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.4),
                             gridspec_kw={"width_ratios": [1.0, 2.0, 1.55]})

    # ── (a) position index ──
    ax = axes[0]
    ax.set_xlim(-0.7, 9.7)
    ax.set_ylim(9.7, -0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    for r in range(10):
        for c in range(10):
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=EMPTY,
                                   edgecolor=GRID, linewidth=0.4))
            ax.text(c, r, str(r * 10 + c), ha="center", va="center", fontsize=4.6)
    tr, tc = 3, 4
    ax.add_patch(Rectangle((tc - 0.5, tr - 0.5), 1, 1, facecolor=GOLD,
                           edgecolor=INK, linewidth=1.0, alpha=0.9))
    ax.text(tc, tr, str(tr * 10 + tc), ha="center", va="center",
            fontsize=6.5, fontweight="bold")
    ax.set_title("(a) position index\n$p = 10r + c$", fontsize=8.5)

    # ── (b) one-hot position vector + treasure bits ──
    ax = axes[1]
    ax.set_xlim(-0.5, 20.5)
    ax.set_ylim(-3.4, 4.2)
    ax.axis("off")

    # 100-dim one-hot drawn as a 20 x 5 grid of small squares
    ax.text(-0.4, 3.75, "one-hot position vector $\\mathbf{e}_p \\in \\{0,1\\}^{100}$",
            fontsize=8, ha="left")
    for index in range(100):
        row, col = divmod(index, 20)
        face = GOLD if index == 34 else "#EDEDED"
        ax.add_patch(Rectangle((col + 0.1, -row * 0.62), 0.8, 0.5,
                               facecolor=face, edgecolor=GRID, linewidth=0.3))
    ax.annotate("$e_{34}=1$", xy=(14.5, -0.58), xytext=(16.5, -1.6),
                fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6, color=INK))

    # treasure bits
    ax.text(-0.4, -3.15, "treasure bitmask ", fontsize=8, ha="left", va="center")
    for bit in range(5):
        x = 6.2 + bit * 1.15
        filled = bit in (0, 2)  # example: T0 and T2 collected
        ax.add_patch(Rectangle((x, -3.42), 0.9, 0.5,
                               facecolor=GREEN if filled else "#EDEDED",
                               edgecolor=INK, linewidth=0.6))
        ax.text(x + 0.45, -3.17, str(1 if filled else 0), ha="center",
                va="center", fontsize=7.5,
                color="white" if filled else INK)
        ax.text(x + 0.45, -3.75, f"$b_{bit}$", ha="center", va="center", fontsize=7)
    ax.text(12.4, -3.17, "$m = \\sum_i b_i 2^i = 5$", fontsize=8, va="center")
    ax.set_title("(b) state features", fontsize=8.5)

    # ── (c) combined index ──
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    _box(ax, 0.4, 7.1, 9.2, 1.5,
         "state: $s = (p,\\, m)$\nwith $p \\in \\{0,\\dots,99\\}$, $m \\in \\{0,\\dots,31\\}$",
         face=PALE_BLUE, fontsize=8)
    _arrow(ax, (5, 7.0), (5, 5.7))
    _box(ax, 0.9, 4.2, 8.2, 1.4,
         "$s_{\\mathrm{idx}} = p \\cdot 32 + m$", face=PALE_GREEN,
         fontsize=12, weight="bold")
    _arrow(ax, (5, 4.1), (5, 2.9))
    _box(ax, 0.9, 1.5, 8.2, 1.3,
         "$100 \\times 32 = 3200$ states\n$\\times\\ 4$ actions", face=PALE_GREY, fontsize=8.5)
    ax.set_title("(c) integer state index", fontsize=8.5)

    fig.suptitle("State representation: position + collected-treasure bitmask", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, "fig_state_representation")


# ══════════════════════════════════════════════════════════════
# 3. MDP / state-transition diagram
# ══════════════════════════════════════════════════════════════

def draw_mdp() -> None:
    fig, ax = _canvas(8.8, 4.7, xlim=(0, 10), ylim=(0, 6.4))

    ax.text(5.0, 6.18,
            "rewards: goal $+100$  ·  treasure $+20$ (one-time)  ·  "
            "trap $-15$  ·  step $-1$",
            ha="center", fontsize=7.8, color="#444444")

    _box(ax, 0.25, 3.6, 1.85, 1.4,
         "state\n$s=(p,m)$\nnon-terminal", face=PALE_BLUE, fontsize=8.5)
    _box(ax, 2.75, 3.6, 1.55, 1.4,
         "action\n$a \\sim \\pi(\\cdot|s)$\n$|\\mathcal{A}|=4$", face=PALE_GREEN, fontsize=8.5)

    _arrow(ax, (2.12, 4.3), (2.72, 4.3), "$a$")

    # Slip expansion
    _box(ax, 4.9, 5.0, 1.9, 0.8,
         "intended $a$\n$P = 0.925$", face=PALE_GREY, fontsize=7.8)
    _box(ax, 4.9, 4.0, 1.9, 0.8,
         "other $a' \\neq a$\n$P = 0.025$ each", face=PALE_GREY, fontsize=7.6)
    _arrow(ax, (4.32, 4.45), (4.87, 5.3), rad=-0.12)
    _arrow(ax, (4.32, 4.15), (4.87, 4.35), rad=0.05)

    # Next state
    _box(ax, 7.35, 4.25, 2.4, 1.45,
         "$s'=(p',m')$\n$m' = m \\;\\mathrm{or}\\; 2^{i}$ if a new\n"
         "treasure $i$ is entered", face=PALE_BLUE, fontsize=7.8)
    _arrow(ax, (6.82, 5.3), (7.33, 5.05))
    _arrow(ax, (6.82, 4.3), (7.33, 4.55))

    # Terminal outcomes of the transition
    _box(ax, 2.55, 0.95, 2.3, 1.0,
         "goal cell\n$V(s)=0$, episode ends", face="#BBDEFB", fontsize=7.9)
    _box(ax, 6.45, 0.95, 2.5, 1.0,
         "$t = 200$ steps\nepisode truncated", face="#FFE0B2", fontsize=7.9)
    _arrow(ax, (7.55, 4.22), (4.55, 2.0), rad=0.10)
    _arrow(ax, (7.9, 4.22), (7.8, 2.0), rad=0.0)
    ax.text(6.1, 2.55, "$s'$ is terminal", fontsize=6.9, rotation=18, color="#555555")
    ax.text(8.05, 3.05, "time limit", fontsize=6.9, color="#555555")

    ax.text(5.0, 0.35,
            "Bellman optimality:  $V(s) = \\max_a \\sum_{s'} P(s'|s,a)\\left[R(s,a,s\')"
            " + \\gamma V(s\')\\right]$",
            ha="center", fontsize=9.5)
    ax.set_title("MDP transition diagram (one decision step)", fontsize=10)
    _save(fig, "fig_mdp")


# ══════════════════════════════════════════════════════════════
# 3b. Environment logic flowchart
# ══════════════════════════════════════════════════════════════

def draw_env_logic() -> None:
    fig, ax = _canvas(5.8, 6.6, xlim=(0, 10), ylim=(0, 12))

    _box(ax, 2.0, 10.9, 6.0, 0.8,
         "reset(): $t=0$, $p_0\\sim\\mathcal{S}_0$, $m=0$",
         face=PALE_GREEN, fontsize=8)
    _box(ax, 2.2, 9.75, 5.6, 0.75,
         "receive action $a\\in\\{U,D,L,R\\}$", face="white", fontsize=8)

    _diamond(ax, 5.0, 8.6, 3.1, 1.1, "slip? $u<\\sigma$")
    _box(ax, 0.35, 8.25, 1.7, 0.7, "$\\tilde a=u_{uniform}$", face="#FFF3E0", fontsize=7.2)
    _box(ax, 7.95, 8.25, 1.9, 0.7, "$\\tilde a=a$", face="#FFF3E0", fontsize=7.2)
    _arrow(ax, (3.6, 8.75), (2.1, 8.6), "yes", rad=0.0)
    _arrow(ax, (6.4, 8.75), (7.9, 8.6), "no", rad=0.0)

    _box(ax, 1.6, 6.95, 6.8, 0.8,
         "move: out of bounds or wall $\\rightarrow$ stay in place",
         face="white", fontsize=7.8)
    _arrow(ax, (1.1, 8.2), (2.4, 7.78), rad=0.05)
    _arrow(ax, (8.9, 8.2), (7.6, 7.78), rad=-0.05)

    _box(ax, 0.9, 5.55, 8.2, 1.1,
         "enter cell: treasure and new $\\rightarrow$ set bit, $+20$\n"
         "trap $\\rightarrow$ $-15$; goal $\\rightarrow$ $+100$; else $\\rightarrow$ $-1$",
         face="white", fontsize=7.5)
    _arrow(ax, (5.0, 6.92), (5.0, 6.68))

    _box(ax, 3.6, 4.6, 2.8, 0.7, "$t \\leftarrow t+1$", face="white", fontsize=8)
    _arrow(ax, (5.0, 5.52), (5.0, 5.33))

    _diamond(ax, 5.0, 3.45, 2.9, 1.0, "$s'$ is goal?")
    _diamond(ax, 5.0, 1.85, 2.9, 1.0, "$t\\geq 200$?")
    _arrow(ax, (5.0, 4.58), (5.0, 3.98))
    _arrow(ax, (5.0, 2.93), (5.0, 2.38))

    _box(ax, 7.3, 3.1, 2.55, 0.75, "terminate: success\n$R=+100$",
         face="#BBDEFB", fontsize=7.2)
    _box(ax, 7.3, 1.5, 2.55, 0.75, "truncate: no goal\n(not a terminal state)",
         face="#FFE0B2", fontsize=7.2)
    _arrow(ax, (6.45, 3.45), (7.28, 3.45), "yes", rad=0.0)
    _arrow(ax, (6.45, 1.85), (7.28, 1.85), "yes", rad=0.0)

    _box(ax, 0.4, 1.5, 2.2, 0.75, "return\n$(s', r, done)$", face=PALE_GREY, fontsize=7.4)
    _arrow(ax, (3.55, 1.85), (2.62, 1.85), "no", rad=0.0)
    # loop back to the action box along the left margin
    ax.plot([0.4, 0.12, 0.12], [1.85, 1.85, 10.1], color=INK, linewidth=1.0)
    ax.add_patch(FancyArrowPatch((0.12, 10.1), (2.18, 10.1),
                                 arrowstyle="-|>", mutation_scale=9, color=INK,
                                 linewidth=1.0))
    ax.text(0.30, 6.1, "next step", rotation=90, fontsize=6.8, color="#555555")

    ax.set_title("Environment logic: one interaction (reset / step)", fontsize=9.5)
    _save(fig, "fig_env_logic")


# ══════════════════════════════════════════════════════════════
# 4. Value Iteration flowchart
# ══════════════════════════════════════════════════════════════

def draw_algo_vi() -> None:
    fig, ax = _canvas(6.4, 5.4, xlim=(0, 10), ylim=(0, 11))

    _box(ax, 1.0, 9.75, 8.0, 0.9,
         "Initialise $V_0(s) = 0$ for all non-terminal states",
         face=PALE_GREEN, fontsize=8.2)
    _arrow(ax, (5, 9.72), (5, 9.2))

    _box(ax, 0.55, 4.75, 8.9, 4.3, "", face="#F7F9FC")
    ax.text(5.0, 8.75, "repeat for every state (synchronous sweep)",
            ha="center", fontsize=7.8, style="italic")

    _box(ax, 1.0, 7.35, 8.0, 1.05,
         "$Q(s,a) \\leftarrow \\sum_{s'} P(s'|s,a)\\,[\\,R(s,a,s') + \\gamma V(s')\\,]$",
         face="white", fontsize=8.6)
    _box(ax, 1.0, 6.15, 8.0, 0.9,
         "$V_{\\mathrm{new}}(s) \\leftarrow \\max_a Q(s,a)$",
         face="white", fontsize=8.6)
    _box(ax, 1.0, 5.0, 8.0, 0.9,
         "$\\Delta \\leftarrow \\max_s |V_{\\mathrm{new}}(s) - V_{\\mathrm{old}}(s)|$",
         face="white", fontsize=8.6)
    _arrow(ax, (5, 7.33), (5, 7.08))
    _arrow(ax, (5, 6.13), (5, 5.93))

    _arrow(ax, (5, 4.72), (5, 4.25))
    _diamond(ax, 5, 3.75, 2.6, 1.0, "$\\Delta < \\theta$ ?")
    ax.text(6.45, 3.9, "no", fontsize=7.5)
    ax.text(5.25, 3.05, "yes", fontsize=7.5)

    # loop back (no branch)
    _arrow(ax, (6.3, 3.75), (9.62, 3.75), rad=0.0)
    ax.add_patch(FancyArrowPatch((9.62, 3.75), (9.62, 8.9),
                                 arrowstyle="-|>", mutation_scale=9, color=INK,
                                 linewidth=1.0, connectionstyle="arc3,rad=0.0"))
    ax.plot([9.55, 9.69], [8.9, 8.9], color=INK, linewidth=1.0)
    _arrow(ax, (9.62, 8.9), (5.05, 8.9))

    _arrow(ax, (5, 3.22), (5, 2.65))
    _box(ax, 1.0, 1.55, 8.0, 1.05,
         "Extract $\\pi(s) = \\mathrm{arg\\,max}_a Q(s,a)$\n"
         "(ties $\\rightarrow$ lowest action index)",
         face=PALE_BLUE, fontsize=8.4)
    _arrow(ax, (5, 1.52), (5, 1.05))
    ax.text(5.0, 0.72,
            "converged in 44 sweeps (0.81 s), $\\gamma=0.99$, $\\theta=10^{-6}$",
            ha="center", fontsize=7.8)
    ax.set_title("Value Iteration (model-based dynamic programming)", fontsize=10)
    _save(fig, "fig_algo_vi")


# ══════════════════════════════════════════════════════════════
# 5. Q-Learning flowchart
# ══════════════════════════════════════════════════════════════

def draw_algo_ql() -> None:
    fig, ax = _canvas(6.4, 5.3, xlim=(0, 10), ylim=(0, 11))

    _box(ax, 0.6, 9.8, 7.4, 0.85,
         "Initialise $Q(s,a)=0$, $\\varepsilon=1.0$",
         face=PALE_GREEN, fontsize=8.2)
    _arrow(ax, (5, 9.77), (5, 9.25))

    _box(ax, 0.5, 4.45, 9.0, 4.7, "", face="#F7F9FC")
    ax.text(5.0, 8.9, "for each of 5,000 episodes", ha="center",
            fontsize=7.8, style="italic")

    _box(ax, 1.0, 7.55, 8.0, 0.85,
         "observe $s$ (reset at the start cell)", face="white", fontsize=8.2)
    _box(ax, 1.0, 6.35, 8.0, 0.95,
         "choose $a$: random with prob. $\\varepsilon$, else $\\mathrm{arg\\,max}_a Q(s,a)$",
         face="white", fontsize=8.0)
    _box(ax, 1.0, 5.35, 8.0, 0.75,
         "execute $a$, observe $r$, $s'$, done", face="white", fontsize=8.2)
    _box(ax, 1.0, 4.6, 8.0, 0.6,
         "$Q(s,a) \\leftarrow Q(s,a) + \\alpha\\,[\\,r + \\gamma\\max_{a'}Q(s',a') - Q(s,a)\\,]$",
         face="#FFFDE7", fontsize=7.6)
    _arrow(ax, (5, 7.53), (5, 7.32))
    _arrow(ax, (5, 6.33), (5, 6.12))
    _arrow(ax, (5, 5.33), (5, 5.22))

    _arrow(ax, (5, 4.43), (5, 4.02))
    _diamond(ax, 5, 3.5, 2.7, 1.0, "done?")
    ax.text(5.25, 2.82, "yes", fontsize=7.5)
    ax.text(6.5, 3.65, "no", fontsize=7.5)

    # inner loop back
    _arrow(ax, (6.35, 3.5), (9.62, 3.5))
    ax.add_patch(FancyArrowPatch((9.62, 3.5), (9.62, 7.97),
                                 arrowstyle="-|>", mutation_scale=9, color=INK,
                                 linewidth=1.0))
    _arrow(ax, (9.62, 7.97), (5.05, 7.97))
    ax.text(8.55, 3.28, "next step", fontsize=7, ha="center")

    # episode-level epsilon decay
    _arrow(ax, (5, 2.99), (5, 2.62))
    _box(ax, 1.0, 1.78, 8.0, 0.82,
         "$\\varepsilon \\leftarrow \\max(\\varepsilon_{\\min},\\, \\varepsilon \\cdot 0.999)$",
         face="white", fontsize=8.2)
    _arrow(ax, (5, 1.76), (5, 1.35))
    _box(ax, 1.0, 0.45, 8.0, 0.85,
         "after 5,000 episodes: return greedy $\\pi(s)=\\mathrm{arg\\,max}_a Q(s,a)$",
         face=PALE_BLUE, fontsize=8.0)

    ax.text(9.9, 10.22,
            "$\\alpha=0.1$\n$\\gamma=0.99$\n$\\varepsilon_{\\min}=0.01$",
            ha="right", va="center", fontsize=7.5)
    ax.set_title("Q-Learning (model-free, off-policy TD control)", fontsize=10)
    _save(fig, "fig_algo_ql")


# ══════════════════════════════════════════════════════════════
# 6. REINFORCE network + loop
# ══════════════════════════════════════════════════════════════

def draw_algo_rf() -> None:
    fig, ax = _canvas(9.6, 4.4, xlim=(0, 10.75), ylim=(0, 5.4))

    # ── Network (left) ──
    ax.text(2.55, 4.95, "policy network $\\pi_\\theta(a|s)$", ha="center", fontsize=9)
    layers = [
        (0.45, 2.3, 0.95, "input\n105", "#E8F5E9"),
        (1.95, 2.3, 0.95, "hidden\n128\nReLU", "#FFF3E0"),
        (3.45, 2.3, 0.95, "output\n4\nsoftmax", "#E3F2FD"),
    ]
    for x, y, w, text, face in layers:
        _box(ax, x, y, w, 1.5, text, face=face, fontsize=7.6)
    _arrow(ax, (1.42, 3.05), (1.93, 3.05))
    _arrow(ax, (2.92, 3.05), (3.43, 3.05))
    ax.text(1.67, 2.75, "$W_1$", fontsize=7)
    ax.text(3.17, 2.75, "$W_2$", fontsize=7)
    ax.text(2.4, 1.85, "one-hot position (100) + treasure bits (5)",
            ha="center", fontsize=7)

    # ── Training loop (right) ──
    loop_x = 5.0
    _box(ax, loop_x, 3.85, 4.75, 0.8,
         "collect 10 episodes with $a_t \\sim \\pi_\\theta(\\cdot|s_t)$",
         face="#F7F9FC", fontsize=7.8)
    _box(ax, loop_x, 2.85, 4.75, 0.8,
         "discounted returns-to-go  $G_t = \\sum_{k\\geq t}\\gamma^{k-t} r_{k+1}$",
         face="#F7F9FC", fontsize=7.8)
    _box(ax, loop_x, 1.85, 4.75, 0.8,
         "normalise $\\hat{G}_t$ over the batch (variance reduction)",
         face="#F7F9FC", fontsize=7.8)
    _box(ax, loop_x, 0.75, 4.75, 0.9,
         "$\\theta \\leftarrow \\mathrm{Adam}\\left(\\nabla_\\theta \\sum_t "
         "\\log \\pi_\\theta(a_t|s_t)\\,\\hat{G}_t + \\beta H(\\pi_\\theta)\\right)$",
         face="#FFFDE7", fontsize=7.5)
    _arrow(ax, (loop_x + 2.37, 3.83), (loop_x + 2.37, 3.67))
    _arrow(ax, (loop_x + 2.37, 2.83), (loop_x + 2.37, 2.67))
    _arrow(ax, (loop_x + 2.37, 1.83), (loop_x + 2.37, 1.67))

    ax.plot([loop_x + 4.75, loop_x + 4.95, loop_x + 4.95],
            [1.2, 1.2, 4.3], color=INK, linewidth=1.0)
    ax.add_patch(FancyArrowPatch((loop_x + 4.95, 4.3), (loop_x + 4.77, 4.3),
                                 arrowstyle="-|>", mutation_scale=9, color=INK,
                                 linewidth=1.0))
    ax.text(loop_x + 5.15, 2.75, "500 updates", rotation=90, ha="center",
            va="center", fontsize=6.8)

    ax.text(5.0, 0.3,
            "$\\gamma=0.99$, lr $=10^{-3}$, $\\beta=0.01$, global-norm clip $=1.0$, "
            "manual NumPy backprop",
            ha="center", fontsize=7.4, color="#444444")
    ax.set_title("REINFORCE (Monte-Carlo policy gradient)", fontsize=10)
    _save(fig, "fig_algo_rf")


# ══════════════════════════════════════════════════════════════
# 7. Experiment pipeline
# ══════════════════════════════════════════════════════════════

def draw_pipeline() -> None:
    fig, ax = _canvas(11.0, 3.9, xlim=(0, 12.4), ylim=(0, 4.6))

    stages = [
        ("Configuration\nconfig.py\nshared rewards", PALE_GREY),
        ("Validation\nBFS + 44 tests", "#E8F5E9"),
        ("Tuning\n3 configs/method\nvalidation seeds", "#FFF3E0"),
        ("Training\nVI + 5 QL seeds\n+ 5 RF seeds", PALE_BLUE),
        ("Evaluation\n5 seeds x 100 eps\ngreedy", "#EDE7F6"),
        ("Bonus\n3 held-out\nvariants, frozen", "#FCE4EC"),
        ("Figures + report\nPDF/PNG +\nLaTeX", "#E0F2F1"),
    ]
    width, height = 1.45, 1.5
    gap = 0.28
    y = 1.9
    centres = []
    for i, (text, face) in enumerate(stages):
        x = 0.25 + i * (width + gap)
        _box(ax, x, y, width, height, text, face=face, fontsize=6.6)
        centres.append(x + width / 2)
        if i:
            _arrow(ax, (x - gap + 0.02, y + height / 2), (x - 0.02, y + height / 2))

    # Training -> Bonus (frozen checkpoints)
    _arrow(ax, (centres[3], y - 0.02), (centres[5], y - 0.02), rad=0.22)
    ax.text((centres[3] + centres[5]) / 2, 1.18,
            "frozen checkpoints\n(no retraining, no re-planning)",
            ha="center", fontsize=6.6, color="#555555")

    ax.text(6.2, 4.1, "Reproducible experiment pipeline",
            ha="center", fontsize=10)
    ax.text(6.2, 0.55,
            "train seeds [42, 123, 456, 789, 1024]  •  evaluation seeds "
            "[2000, 3000, 4000, 5000, 6000]  •  episode limit 200  •  "
            "OMP_NUM_THREADS=1",
            ha="center", fontsize=7.1, color="#444444")
    _save(fig, "fig_pipeline")


# ══════════════════════════════════════════════════════════════
# 8. Bonus variant design
# ══════════════════════════════════════════════════════════════

def draw_bonus_variants() -> None:
    from bonus.variants import (
        VARIANT_1_START_POSITIONS,
        VARIANT_2_TRANSITION,
        VARIANT_3_REWARD,
    )

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.7),
                             gridspec_kw={"width_ratios": [1.05, 1.0, 1.1]})

    # ── (a) map: original start vs variant-1 start region ──
    ax = axes[0]
    ax.set_xlim(-0.7, 9.7)
    ax.set_ylim(9.7, -0.7)
    ax.set_aspect("equal")
    ax.axis("off")
    colors = {0: EMPTY, CELL_WALL: WALL, CELL_TREASURE: GOLD,
              CELL_TRAP: RED, CELL_START: "#A5D6A7", CELL_GOAL: BLUE}
    for r in range(10):
        for c in range(10):
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1,
                                   facecolor=colors[int(MAP_INFO.grid[r, c])],
                                   edgecolor=GRID, linewidth=0.4))
    for r, c in VARIANT_1_START_POSITIONS:
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="none",
                               edgecolor="#6A1B9A", linewidth=1.6))
        ax.plot(c, r, marker="o", markersize=3.5, color="#6A1B9A")
    ax.annotate("new start set $\\mathcal{S}_0$\n(8 cells, uniform)", xy=(1.2, 8.0),
                xytext=(3.4, 6.4), fontsize=6.8,
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.text(5, 10.35, "$\\mathcal{S}$ = original start, purple = variant-1 starts",
            ha="center", fontsize=6.4, color="#444444")
    ax.set_title("(a) V1: start distribution", fontsize=8.6)

    # ── (b) transition probabilities ──
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(5, 9.3, "intended-action probability", ha="center", fontsize=8)
    bars = [
        ("original\n$\\sigma=0.10$", 0.925, BLUE),
        ("variant 2\n$\\sigma=0.30$", 1 - 0.30 + 0.30 / 4, RED),
    ]
    for i, (label, value, colour) in enumerate(bars):
        x = 1.4 + i * 4.4
        ax.add_patch(Rectangle((x, 2.3), 2.4, value * 6.0,
                               facecolor=colour, alpha=0.75, edgecolor=INK, linewidth=0.6))
        ax.text(x + 1.2, 2.3 + value * 6.0 + 0.25, f"{value:.3f}",
                ha="center", fontsize=8.5, fontweight="bold")
        ax.text(x + 1.2, 1.55, label, ha="center", fontsize=7.4)
    ax.plot([0.7, 9.3], [2.3, 2.3], color=INK, linewidth=0.8)
    ax.text(5, 0.6, "each other action: $\\sigma/4$", ha="center", fontsize=7.2)
    ax.set_title("(b) V2: transition dynamics", fontsize=8.6)

    # ── (c) reward schedule table ──
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(5, 9.3, "reward schedule", ha="center", fontsize=8)
    cols = ["event", "original", "variant 3"]
    rows = [
        ["goal", "+100", "+100"],
        ["treasure", "+20", "+5"],
        ["trap", "−15", "−30"],
        ["step", "−1", "−2"],
    ]
    x_positions = [0.6, 4.4, 7.4]
    for x, name in zip(x_positions, cols):
        ax.text(x, 8.15, name, fontsize=7.4, fontweight="bold", ha="left")
    ax.plot([0.4, 9.6], [7.75, 7.75], color=INK, linewidth=0.7)
    for row_index, row in enumerate(rows):
        y = 6.95 - row_index * 1.15
        for x, value in zip(x_positions, row):
            ax.text(x, y, value, fontsize=7.6, ha="left",
                    color=RED if (row_index and value in {"+5", "−30", "−2"}) else INK,
                    fontweight="bold" if (row_index and value in {"+5", "−30", "−2"}) else "normal")
    ax.plot([0.4, 9.6], [2.9, 2.9], color=GRID, linewidth=0.6)
    ax.text(5, 1.9, "terminal conditions unchanged\n(goal terminal, 200-step limit)",
            ha="center", fontsize=7.2, color="#444444")
    ax.set_title("(c) V3: reward schedule", fontsize=8.6)

    fig.suptitle("Held-out variants: exactly one factor changed per condition", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, "fig_bonus_variants")


# ══════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════

def generate_all_diagrams() -> None:
    print("Generating design diagrams ...")
    draw_env_map()
    draw_state_representation()
    draw_mdp()
    draw_env_logic()
    draw_algo_vi()
    draw_algo_ql()
    draw_algo_rf()
    draw_pipeline()
    draw_bonus_variants()
    print("Done.")


if __name__ == "__main__":
    generate_all_diagrams()
