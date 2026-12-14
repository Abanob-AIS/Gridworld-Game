"""plots.py — Publication-quality robustness figures for the bonus task.

All figures are written as vector PDF (for LaTeX) and 300-dpi PNG (for the
markdown report) into ``report/figures`` and ``experiments/figures``.

Figures:
  bonus_returns          mean return per condition with 95% CI
  bonus_delta            relative change vs the original environment
  bonus_success          success rate per condition
  bonus_retention        retention heatmap (variant mean / original mean)
  bonus_per_policy       per-policy change (training-seed variability)
  bonus_return_dist      per-episode return distributions (box plots)

Usage:
    python -m bonus.plots
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bonus.variants import CONDITIONS, METHOD_LABELS, METHODS  # noqa: E402

BONUS_DIR = Path("experiments/results/bonus")
FIGURE_DIRS = (Path("report/figures"), Path("experiments/figures"))
METHOD_COLORS = {"vi": "#2E7D32", "ql": "#1565C0", "rf": "#E65100"}
METHOD_MARKERS = {"vi": "o", "ql": "s", "rf": "^"}

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.autolayout": False,
})


def _save(fig: plt.Figure, stem: str) -> None:
    for directory in FIGURE_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(directory / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.pdf / .png")


def _load() -> dict[str, Any]:
    with open(BONUS_DIR / "robustness_results.json", encoding="utf-8") as handle:
        return json.load(handle)


def plot_returns(results: dict[str, Any]) -> None:
    """Grouped bars: mean episode return per condition with 95% CI."""
    keys = list(CONDITIONS)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    width = 0.26
    x = np.arange(len(keys))

    for i, method in enumerate(METHODS):
        means, cis = [], []
        for key in keys:
            agg = results["conditions"][key]["methods"][method]
            means.append(agg["mean_return"])
            cis.append(agg["ci95_return"])
        bars = ax.bar(
            x + (i - 1) * width, means, width,
            yerr=cis, capsize=3,
            color=METHOD_COLORS[method], alpha=0.85,
            edgecolor="black", linewidth=0.4,
            label=METHOD_LABELS[method],
        )
        for bar, mean in zip(bars, means):
            offset = 6 if mean >= 0 else -14
            ax.text(
                bar.get_x() + bar.get_width() / 2, mean + offset,
                f"{mean:.0f}", ha="center", va="bottom" if mean >= 0 else "top",
                fontsize=7,
            )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Original"] + [CONDITIONS[k].label for k in keys[1:]])
    ax.set_ylabel("Mean episode return")
    ax.set_title("Frozen policies under held-out environment variants")
    ax.legend(ncol=3, loc="lower left", frameon=False)
    ax.margins(y=0.22)
    _save(fig, "bonus_returns")


def plot_delta(results: dict[str, Any]) -> None:
    """Relative performance change against the original baseline."""
    keys = [k for k in CONDITIONS if k != "original"]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    width = 0.26
    x = np.arange(len(keys))
    for i, method in enumerate(METHODS):
        deltas = [results["conditions"][k]["methods"][method]["delta_return_pct"] for k in keys]
        bars = ax.bar(
            x + (i - 1) * width, deltas, width,
            color=METHOD_COLORS[method], alpha=0.85,
            edgecolor="black", linewidth=0.4, label=METHOD_LABELS[method],
        )
        for bar, value in zip(bars, deltas):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + (8 if value >= 0 else -8),
                f"{value:+.0f}%", ha="center",
                va="bottom" if value >= 0 else "top", fontsize=7,
            )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITIONS[k].label for k in keys])
    ax.set_ylabel("Change vs original (%)")
    ax.set_title("Performance change of frozen policies")
    ax.legend(ncol=3, loc="lower right", frameon=False)
    ax.margins(y=0.25)
    _save(fig, "bonus_delta")


def plot_success(results: dict[str, Any]) -> None:
    """Success rate (goal reached) per condition."""
    keys = list(CONDITIONS)
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    width = 0.26
    x = np.arange(len(keys))
    for i, method in enumerate(METHODS):
        values = [100.0 * results["conditions"][k]["methods"][method]["success_rate"] for k in keys]
        bars = ax.bar(
            x + (i - 1) * width, values, width,
            color=METHOD_COLORS[method], alpha=0.85,
            edgecolor="black", linewidth=0.4, label=METHOD_LABELS[method],
        )
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 2,
                    f"{value:.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["Original"] + [CONDITIONS[k].label for k in keys[1:]])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Goal-reaching success under held-out variants")
    ax.legend(ncol=3, loc="lower left", frameon=False)
    _save(fig, "bonus_success")


def plot_retention(results: dict[str, Any]) -> None:
    """Heatmap of retention ratio (variant mean / original mean)."""
    keys = list(CONDITIONS)
    matrix = np.array([
        [results["conditions"][k]["methods"][m]["mean_return"]
         / results["conditions"]["original"]["methods"][m]["mean_return"]
         for k in keys]
        for m in METHODS
    ])

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    grid = np.clip(matrix, 0.0, 1.6)
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0.0, vmax=1.2, aspect="auto")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(["Original"] + [CONDITIONS[k].label for k in keys[1:]])
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([METHOD_LABELS[m] for m in METHODS])
    ax.set_title("Retention ratio (condition mean / original mean)")
    ax.grid(False)
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            value = matrix[r, c]
            ax.text(c, r, f"{value:.2f}", ha="center", va="center",
                    fontsize=8, color="black")
    fig.colorbar(im, ax=ax, label="ratio", pad=0.02)
    _save(fig, "bonus_retention")


def plot_per_policy(results: dict[str, Any]) -> None:
    """Per-policy change: original -> variant, one panel per variant."""
    keys = [k for k in CONDITIONS if k != "original"]
    fig, axes = plt.subplots(1, len(keys), figsize=(9.6, 3.2), sharey=True)

    for ax, key in zip(axes, keys):
        for method in METHODS:
            base = results["conditions"]["original"]["methods"][method]["per_policy"]
            variant = results["conditions"][key]["methods"][method]["per_policy"]
            for seed, base_row in base.items():
                value = variant[seed]["mean_return"]
                ax.plot(
                    [0, 1], [base_row["mean_return"], value],
                    marker=METHOD_MARKERS[method], markersize=4,
                    color=METHOD_COLORS[method], alpha=0.75, linewidth=1.0,
                )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Original", "Variant"])
        ax.set_title(CONDITIONS[key].label, fontsize=8.5)
        ax.set_xlim(-0.25, 1.25)

    axes[0].set_ylabel("Mean return per frozen policy")
    handles = [
        plt.Line2D([], [], color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                   label=METHOD_LABELS[m], linewidth=1.2)
        for m in METHODS
    ]
    fig.legend(handles=handles, ncol=3, loc="lower center", frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Every line is one training seed (VI: one deterministic policy)", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    _save(fig, "bonus_per_policy")


def plot_return_distributions() -> None:
    """Box plots of per-episode returns for every method x condition."""
    data = np.load(BONUS_DIR / "robustness_raw.npz")
    keys = list(CONDITIONS)
    fig, ax = plt.subplots(figsize=(9.0, 3.4))

    positions = []
    values = []
    colors = []
    short_labels = []
    group_centres = []
    group_labels = []
    pos = 0
    for key in keys:
        group_start = pos
        for method in METHODS:
            arrays = [
                data[f"{key}__{method}__s{seed}__returns"]
                for seed in (0, 42, 123, 456, 789, 1024)
                if f"{key}__{method}__s{seed}__returns" in data
            ]
            if not arrays:
                continue
            values.append(np.concatenate(arrays))
            positions.append(pos)
            colors.append(METHOD_COLORS[method])
            short_labels.append({"vi": "VI", "ql": "QL", "rf": "RF"}[method])
            pos += 1
        group_centres.append((group_start + pos - 1) / 2)
        group_labels.append(CONDITIONS[key].label)
        pos += 0.8

    box = ax.boxplot(values, positions=positions, widths=0.7, patch_artist=True,
                     showfliers=False, medianprops={"color": "black", "linewidth": 0.8})
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.4)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(short_labels, fontsize=8)
    for centre, label in zip(group_centres, group_labels):
        ax.text(centre, 1.015, label, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7.5)
    ax.set_ylabel("Episode return")
    ax.set_title("Per-episode return distributions (500 episodes per policy)", pad=16)
    ax.margins(y=0.08)
    _save(fig, "bonus_return_dist")


def main() -> None:
    results = _load()
    print("Generating robustness figures ...")
    plot_returns(results)
    plot_delta(results)
    plot_success(results)
    plot_retention(results)
    plot_per_policy(results)
    plot_return_distributions()
    print("Done.")


if __name__ == "__main__":
    main()
