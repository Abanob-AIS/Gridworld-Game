"""plots.py — Four figures for the official bonus results."""
from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from official_bonus import FIGURE_DIRS, RESULT_DIR  # noqa: E402
from official_bonus.specs import OFFICIAL_CONDITIONS, OFFICIAL_VARIANTS, spec  # noqa: E402

METHODS = ("vi", "ql", "rf")
LABELS = {"vi": "Value Iteration", "ql": "Q-Learning", "rf": "REINFORCE"}
COLORS = {"vi": "#2E7D32", "ql": "#1565C0", "rf": "#E65100"}

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def load() -> dict[str, Any]:
    return json.loads(
        (RESULT_DIR / "official_bonus_results.json").read_text(encoding="utf-8")
    )


def save(fig: plt.Figure, stem: str) -> None:
    for directory in FIGURE_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(directory / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {stem}.pdf/.png")


def _labels() -> list[str]:
    return ["Original"] + [spec(k).label for k in OFFICIAL_VARIANTS]


def plot_returns(results: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(OFFICIAL_CONDITIONS))
    width = 0.26
    for i, method in enumerate(METHODS):
        means = [results["conditions"][c]["methods"][method]["mean_return"] for c in OFFICIAL_CONDITIONS]
        errs = [results["conditions"][c]["methods"][method]["between_policy"]["ci95_return"] for c in OFFICIAL_CONDITIONS]
        bars = ax.bar(
            x + (i - 1) * width, means, width, yerr=errs, capsize=3,
            color=COLORS[method], alpha=0.9, edgecolor="black", linewidth=0.4,
            label=LABELS[method],
        )
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, mean + 4, f"{mean:.0f}",
                    ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(_labels())
    ax.set_ylabel("Mean episode return (5 frozen policies)")
    ax.set_title("Official bonus: frozen policies on three single-factor variants")
    ax.legend(ncol=3, loc="lower left", frameon=False)
    ax.margins(y=0.20)
    save(fig, "official_bonus_returns")


def plot_success(results: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x = np.arange(len(OFFICIAL_CONDITIONS))
    width = 0.26
    for i, method in enumerate(METHODS):
        rates = [100 * results["conditions"][c]["methods"][method]["success_rate"] for c in OFFICIAL_CONDITIONS]
        errs = [
            100 * results["conditions"][c]["methods"][method]["between_policy"]["ci95_success"]
            for c in OFFICIAL_CONDITIONS
        ]
        bars = ax.bar(
            x + (i - 1) * width, rates, width, yerr=errs, capsize=3,
            color=COLORS[method], alpha=0.9, edgecolor="black", linewidth=0.4,
            label=LABELS[method],
        )
        for bar, rate in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, rate + 2, f"{rate:.1f}",
                    ha="center", va="bottom", fontsize=6.5)
    ax.set_ylim(0, 115)
    ax.set_xticks(x)
    ax.set_xticklabels(_labels())
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Success rate under each held-out condition")
    ax.legend(ncol=3, loc="lower left", frameon=False)
    save(fig, "official_bonus_success")


def plot_degradation(results: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x = np.arange(len(OFFICIAL_VARIANTS))
    width = 0.26
    for i, method in enumerate(METHODS):
        deltas, errs = [], []
        for condition in OFFICIAL_VARIANTS:
            agg = results["conditions"][condition]["methods"][method]
            base = results["conditions"]["original"]["methods"][method]
            deltas.append(100 * (agg["mean_return"] - base["mean_return"]) / base["mean_return"])
            errs.append(100 * agg["between_policy"]["ci95_return"] / base["mean_return"])
        bars = ax.bar(
            x + (i - 1) * width, deltas, width, yerr=errs, capsize=3,
            color=COLORS[method], alpha=0.9, edgecolor="black", linewidth=0.4,
            label=LABELS[method],
        )
        for bar, value in zip(bars, deltas):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    value + (4 if value >= 0 else -4), f"{value:+.0f}%",
                    ha="center", va="bottom" if value >= 0 else "top", fontsize=6.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([spec(k).label for k in OFFICIAL_VARIANTS])
    ax.set_ylabel("Return change vs original (%)")
    ax.set_title("Performance degradation under each single-factor change")
    ax.legend(ncol=3, loc="lower left", frameon=False)
    ax.margins(y=0.25)
    save(fig, "official_bonus_degradation")


def plot_per_seed(results: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9), sharey=True)
    for ax, condition in zip(axes, OFFICIAL_VARIANTS):
        for method in METHODS:
            agg = results["conditions"][condition]["methods"][method]
            seeds = sorted(agg["policy_means"], key=int)
            values = [agg["policy_means"][s] for s in seeds]
            ax.scatter(range(len(seeds)), values, color=COLORS[method], label=LABELS[method],
                       marker={"vi": "o", "ql": "s", "rf": "^"}[method], s=28)
            ax.axhline(agg["mean_return"], color=COLORS[method], linewidth=0.7, alpha=0.5)
        ax.set_xticks(range(5))
        ax.set_xticklabels(["42", "123", "456", "789", "1024"], fontsize=7)
        ax.set_xlabel("seed")
        ax.set_title(spec(condition).label)
    axes[0].set_ylabel("Mean return of one frozen policy")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Between-run variability: one point per frozen policy", fontsize=9)
    fig.tight_layout()
    save(fig, "official_bonus_per_seed")


def run() -> None:
    results = load()
    plot_returns(results)
    plot_success(results)
    plot_degradation(results)
    plot_per_seed(results)


if __name__ == "__main__":
    run()
