"""plots.py — Figures for the EM-VI extension.

Conventions follow the existing project figures (matplotlib/Agg, 300 dpi PNG
plus vector PDF).  Figures are written to the extension's own folder only.
Error bars are 95% Student-t intervals over the five data seeds; they describe
between-seed variability, not episode noise.
"""
from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from estimated_model_vi import FIGURE_DIR, RESULT_DIR, SAMPLE_SIZES  # noqa: E402

COLOR = "#4A148C"
REF_COLORS = {"vi": "#2E7D32", "ql": "#1565C0", "rf": "#E65100"}

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def load() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    results = json.loads((RESULT_DIR / "em_vi_results.json").read_text(encoding="utf-8"))
    stats = json.loads((RESULT_DIR / "em_vi_statistics.json").read_text(encoding="utf-8"))
    diag_path = RESULT_DIR / "em_vi_diagnostics.json"
    diagnostics = (
        json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else None
    )
    return results, stats, diagnostics


def save(fig: plt.Figure, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {stem}.pdf/.png")


def _series(stats: dict[str, Any], key: str, field: str = "mean") -> tuple[list[int], list[float], list[float]]:
    xs, means, errs = [], [], []
    for n in SAMPLE_SIZES:
        entry = stats["by_sample_size"].get(str(n))
        if not entry:
            continue
        xs.append(int(n))
        means.append(float(entry[key][field]))
        errs.append(float(entry[key]["ci95_half_width"]))
    return xs, means, errs


def plot_return(stats: dict[str, Any]) -> None:
    xs, means, errs = _series(stats, "policy_returns")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.errorbar(xs, means, yerr=errs, color=COLOR, marker="o", capsize=3,
                linewidth=1.4, label="EM-VI (mean ± 95% CI over 5 seeds)")
    for n, values in zip(xs, [stats["by_sample_size"][str(n)]["policy_returns"]["values"] for n in xs]):
        ax.scatter([n] * len(values), values, s=12, color=COLOR, alpha=0.35, zorder=1)

    ref = stats.get("official_reference")
    if ref:
        ax.axhline(ref["vi_mean_return"], color=REF_COLORS["vi"], linestyle="--", linewidth=1.1,
                   label=f"Official VI, known model ({ref['vi_mean_return']:.1f})")
        ax.axhline(ref["ql_mean_return"], color=REF_COLORS["ql"], linestyle=":", linewidth=1.1,
                   label=f"Q-Learning frozen policy ({ref['ql_mean_return']:.1f})")
        ax.axhline(ref["rf_mean_return"], color=REF_COLORS["rf"], linestyle=":", linewidth=1.1,
                   label=f"REINFORCE frozen policy ({ref['rf_mean_return']:.1f})")

    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n) for n in xs])
    ax.set_xlabel("Collected random transitions N")
    ax.set_ylabel("Mean episode return")
    ax.set_title("EM-VI: return against the amount of random data")
    ax.legend(frameon=False, loc="lower right")
    ax.margins(y=0.18)
    save(fig, "em_vi_return_vs_samples")


def plot_success(stats: dict[str, Any]) -> None:
    xs, means, errs = _series(stats, "policy_success")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.errorbar(xs, [100 * m for m in means], yerr=[100 * e for e in errs],
                color=COLOR, marker="s", capsize=3, linewidth=1.4,
                label="EM-VI (mean ± 95% CI over 5 seeds)")
    ref = stats.get("official_reference")
    if ref:
        ax.axhline(100 * ref["vi_success"], color=REF_COLORS["vi"], linestyle="--", linewidth=1.1,
                   label=f"Official VI ({100 * ref['vi_success']:.1f}%)")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n) for n in xs])
    # Limits follow the data so that no error bar is clipped.  A success rate is
    # a percentage, but a 95% interval over five seeds reaches below 0 and above
    # 100, and cutting it would hide part of the uncertainty.
    lows = [100.0 * (m - e) for m, e in zip(means, errs)]
    highs = [100.0 * (m + e) for m, e in zip(means, errs)]
    lower = 5.0 * np.floor((min(0.0, min(lows)) - 2.0) / 5.0)
    upper = 5.0 * np.ceil((max(100.0, max(highs)) + 2.0) / 5.0)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("Collected random transitions N")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("EM-VI: goal-reaching rate against the amount of random data")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "em_vi_success_vs_samples")


def plot_coverage(stats: dict[str, Any]) -> None:
    xs, state_cov, state_err = _series(stats, "state_coverage")
    _, sa_cov, sa_err = _series(stats, "state_action_coverage")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.errorbar(xs, [100 * v for v in state_cov], yerr=[100 * e for e in state_err],
                marker="o", capsize=3, linewidth=1.4, color="#00695C",
                label="States observed / 3200")
    ax.errorbar(xs, [100 * v for v in sa_cov], yerr=[100 * e for e in sa_err],
                marker="^", capsize=3, linewidth=1.4, color="#6A1B9A",
                label="Observed (s,a) / (states observed × 4)")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n) for n in xs])
    ax.set_ylim(0, 105)
    ax.set_xlabel("Collected random transitions N")
    ax.set_ylabel("Coverage (%)")
    ax.set_title("Model coverage from random data (mean ± 95% CI)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "em_vi_coverage_vs_samples")


def plot_per_seed(stats: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    by_n = stats["by_sample_size"]
    order = [str(n) for n in SAMPLE_SIZES if str(n) in by_n]
    seeds = by_n[order[0]]["seeds"] if order else []
    for index, seed in enumerate(seeds):
        values = [by_n[n]["policy_returns"]["values"][index] for n in order]
        ax.plot([int(n) for n in order], values, marker="o", linewidth=1.0, alpha=0.85,
                label=f"seed {seed}")
    mean_values = [by_n[n]["policy_returns"]["mean"] for n in order]
    ax.plot([int(n) for n in order], mean_values, color="black", linewidth=2.0,
            linestyle="--", label="mean over seeds")
    ax.set_xscale("log")
    ax.set_xticks([int(n) for n in order])
    ax.set_xticklabels(order)
    ax.set_xlabel("Collected random transitions N")
    ax.set_ylabel("Mean episode return")
    ax.set_title("Between-seed variability of the EM-VI policy")
    ax.legend(frameon=False, fontsize=7, ncol=3)
    save(fig, "em_vi_per_seed")


def plot_model_error(stats: dict[str, Any], diagnostics: dict[str, Any]) -> None:
    entries = [(int(n), diagnostics["by_sample_size"][n]) for n in diagnostics["by_sample_size"]]
    entries.sort()
    xs = [e[0] for e in entries]
    tv = [e[1]["mean_total_variation"]["mean"] for e in entries]
    tv_err = [e[1]["mean_total_variation"]["ci95_half_width"] for e in entries]
    close = [100 * e[1]["fraction_within_0_05"]["mean"] for e in entries]
    close_err = [100 * e[1]["fraction_within_0_05"]["ci95_half_width"] for e in entries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    ax1.errorbar(xs, tv, yerr=tv_err, marker="o", capsize=3, color="#B71C1C", linewidth=1.4)
    ax1.set_xscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(x) for x in xs])
    ax1.set_xlabel("Collected transitions N")
    ax1.set_ylabel("Mean total-variation distance")
    ax1.set_title("Transition error (offline diagnostic)")

    ax2.errorbar(xs, close, yerr=close_err, marker="s", capsize=3, color="#1B5E20",
                 linewidth=1.4)
    ax2.set_xscale("log")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(x) for x in xs])
    ax2.set_xlabel("Collected transitions N")
    ax2.set_ylabel("Pairs with TV ≤ 0.05 (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("Pairs estimated within 0.05 TV")
    fig.tight_layout()
    save(fig, "em_vi_model_error")


def plot_comparison(results: dict[str, Any], stats: dict[str, Any]) -> None:
    by_n = stats["by_sample_size"]
    order = [str(n) for n in SAMPLE_SIZES if str(n) in by_n]
    labels = [f"EM-VI\nN={n}" for n in order]
    means = [by_n[n]["policy_returns"]["mean"] for n in order]
    errs = [by_n[n]["policy_returns"]["ci95_half_width"] for n in order]
    ref = stats.get("official_reference")

    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    positions = list(range(len(order)))
    ax.bar(positions, means, yerr=errs, capsize=3, color=COLOR, alpha=0.85,
           edgecolor="black", linewidth=0.4, label="EM-VI (estimated MDP)")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=7)
    if ref:
        ax.axhline(ref["vi_mean_return"], color=REF_COLORS["vi"], linestyle="--", linewidth=1.3,
                   label="Official VI (known model)")
        ax.axhline(ref["ql_mean_return"], color=REF_COLORS["ql"], linestyle=":", linewidth=1.3,
                   label="Q-Learning (model-free)")
        ax.axhline(ref["rf_mean_return"], color=REF_COLORS["rf"], linestyle=":", linewidth=1.3,
                   label="REINFORCE (model-free)")
    ax.set_ylabel("Mean episode return")
    ax.set_title("Information assumptions differ: known model vs estimated model vs model-free")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.margins(y=0.18)
    save(fig, "em_vi_comparison")


def run() -> None:
    results, stats, diagnostics = load()
    plot_return(stats)
    plot_success(stats)
    plot_coverage(stats)
    plot_per_seed(stats)
    if diagnostics:
        plot_model_error(stats, diagnostics)
    plot_comparison(results, stats)


if __name__ == "__main__":
    run()
