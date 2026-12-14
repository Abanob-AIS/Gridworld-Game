"""
plots.py — Matplotlib training curves and evaluation plots.

Generates:
  - Training curves (return vs episode) for QL and REINFORCE
  - VI convergence delta plot
  - Evaluation bar chart (mean return ± std)
  - Box plot of evaluation returns
  - Ablation comparison (if available)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

import config as cfg
from visualization.figure_utils import save_figure

FIGURES_DIR = Path("experiments/figures")


def _smooth(data: np.ndarray, window: int = 100) -> np.ndarray:
    """Rolling mean smoothing."""
    if len(data) < window:
        return data
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="valid")


def plot_training_curves(
    results_dir: Path = Path("experiments/results"),
    checkpoints_dir: Path = Path("experiments/checkpoints"),
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Plot training return curves for QL and REINFORCE."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Q-Learning curves ──
    ax = axes[0]
    for seed in cfg.TRAINING_SEEDS:
        path = checkpoints_dir / f"ql_seed{seed}.npz"
        if path.exists():
            data = np.load(path)
            returns = data["episode_returns"]
            smoothed = _smooth(returns, 100)
            ax.plot(range(len(smoothed)), smoothed, alpha=0.7, label=f"seed {seed}")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return (100-ep rolling mean)")
    ax.set_title("Q-Learning Training Curves")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── REINFORCE curves ──
    ax = axes[1]
    for seed in cfg.TRAINING_SEEDS:
        path = checkpoints_dir / f"rf_seed{seed}.logs.npz"
        if path.exists():
            data = np.load(path)
            returns = data["episode_returns"]
            smoothed = _smooth(returns, 100)
            ax.plot(range(len(smoothed)), smoothed, alpha=0.7, label=f"seed {seed}")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return (100-ep rolling mean)")
    ax.set_title("REINFORCE Training Curves")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, "training_curves")


def plot_vi_convergence(
    checkpoints_dir: Path = Path("experiments/checkpoints"),
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Plot VI convergence delta over iterations."""
    output_dir.mkdir(parents=True, exist_ok=True)

    path = checkpoints_dir / "vi_stochastic.npz"
    if not path.exists():
        print("  VI checkpoint not found, skipping convergence plot.")
        return

    data = np.load(path)
    deltas = data["delta_history"]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(range(1, len(deltas) + 1), deltas, "b-o", markersize=4)
    ax.axhline(y=cfg.VI_THETA, color="r", linestyle="--", label=f"θ = {cfg.VI_THETA}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max |ΔV| (log scale)")
    ax.set_title("Value Iteration Convergence")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, "vi_convergence")


def plot_evaluation_bar(
    results_path: Path = Path("experiments/results/evaluation_results.json"),
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Bar chart of mean evaluation returns with error bars."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not results_path.exists():
        print("  Evaluation results not found, skipping bar chart.")
        return

    with open(results_path) as f:
        results = json.load(f)

    # Grand means over the five trained policies (VI: one deterministic policy,
    # error bar = variability over the five evaluation seed blocks).
    stats_path = Path("experiments/results/final/statistics.json")
    stats = json.load(open(stats_path)) if stats_path.exists() else {}
    vi_mean = stats.get("ql_vs_vi", {}).get("vi_mean", results["ValueIteration"]["mean_return"])
    ql_mean = stats.get("ql_vs_vi", {}).get("ql_grand_mean", results["QLearning"]["mean_return"])
    rf_mean = stats.get("rf_onehot_vs_vi", {}).get("rf_grand_mean", results["REINFORCE"]["mean_return"])
    vi_seed_std = float(np.std(list(results["ValueIteration"]["per_seed_means"].values())))

    labels = ["Value\nIteration", "Q-\nLearning", "REINFORCE"]
    means = [vi_mean, ql_mean, rf_mean]
    stds = [
        vi_seed_std,
        results["QLearning"].get("std_across_policies", 0.0),
        results["REINFORCE"].get("std_across_policies", 0.0),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    colors = ["#2E7D32", "#1565C0", "#E65100"]
    bars = ax.bar(labels, means, yerr=stds, capsize=5, color=colors, alpha=0.85,
                  edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Grand-mean evaluation return")
    ax.set_title("Algorithm comparison (greedy evaluation, $\\sigma=0.1$)")
    ax.set_ylim(0, max(means) + max(stds) + 25)
    ax.grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 2,
                f"{mean:.1f}", ha="center", fontsize=10)

    plt.tight_layout()
    save_figure(fig, "evaluation_bar")


def plot_epsilon_decay(
    checkpoints_dir: Path = Path("experiments/checkpoints"),
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Plot Q-Learning epsilon decay over training."""
    output_dir.mkdir(parents=True, exist_ok=True)

    path = checkpoints_dir / f"ql_seed{cfg.TRAINING_SEEDS[0]}.npz"
    if not path.exists():
        return

    data = np.load(path)
    if "episode_epsilons" in data:
        epsilons = data["episode_epsilons"]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(epsilons)
        ax.axhline(y=cfg.QL_EPSILON_MIN, color="r", linestyle="--", label=f"ε_min = {cfg.QL_EPSILON_MIN}")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Epsilon")
        ax.set_title("Q-Learning Epsilon Decay")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        save_figure(fig, "epsilon_decay")


def generate_all_plots():
    """Generate all standard plots."""
    print("\n--- Generating Plots ---")
    plot_training_curves()
    plot_vi_convergence()
    plot_evaluation_bar()
    plot_epsilon_decay()
    print("Done.")


if __name__ == "__main__":
    generate_all_plots()
