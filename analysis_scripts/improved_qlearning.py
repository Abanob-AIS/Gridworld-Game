"""
improved_qlearning.py — Phase 4: optimistic-initialisation Q-Learning.

Trains the extension (`agents/q_learning_extensions.OptimisticQLearning`)
with the same seeds, budget, epsilon schedule and evaluation protocol as the
baseline, then compares:

  * original-condition performance of baseline vs extension,
  * variant-1 (unseen start) success, which the failure analysis identified as
    Q-Learning's weak point.

The baseline checkpoint and the baseline JSON are never overwritten.  New
checkpoints are written as ``ql_optimistic_seed<seed>.npz``.

Usage (from the project root):
    python analysis_scripts/improved_qlearning.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import config as cfg
from agents.q_learning_extensions import OptimisticQLearning
from bonus.variants import (
    ORIGINAL,
    VARIANT_1_START,
    evaluate_frozen_policy,
    summarize_policy_result,
)
from environment.game_env import TreasureHunterEnv
from evaluation.evaluator import evaluate_policy
from visualization.figure_utils import save_figure

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = PROJECT_ROOT / "experiments/results"
OUT_DIR = RESULTS / "final"
CHECKPOINTS = PROJECT_ROOT / "experiments/checkpoints"
OPTIMISTIC_VALUE = 165.0


def train_and_evaluate() -> list[dict]:
    rows = []
    for seed in cfg.TRAINING_SEEDS:
        print(f"Optimistic QL seed {seed} ...", end=" ", flush=True)
        env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=seed)
        agent = OptimisticQLearning(
            alpha=cfg.QL_ALPHA,
            epsilon_start=cfg.QL_EPSILON_START,
            epsilon_min=cfg.QL_EPSILON_MIN,
            epsilon_decay=cfg.QL_EPSILON_DECAY,
            optimistic_value=OPTIMISTIC_VALUE,
            seed=seed,
        )
        agent.train(env, num_episodes=cfg.QL_NUM_EPISODES)
        agent.save(CHECKPOINTS / f"ql_optimistic_seed{seed}.npz")

        original = evaluate_policy(agent)
        v1 = evaluate_frozen_policy(agent, "ql", VARIANT_1_START,
                                    eval_seeds=cfg.EVAL_SEEDS,
                                    episodes_per_seed=cfg.EVAL_EPISODES)
        v1_summary = summarize_policy_result(v1)

        row = {
            "seed": seed,
            "wall_time_s": agent.wall_time,
            "mean_return_last100": float(np.mean(agent.episode_returns[-100:])),
            "original": {
                "mean_return": original["mean_return"],
                "success_rate": original["success_rate"],
                "mean_steps": original["mean_length"],
                "mean_treasures": original["mean_treasures"],
            },
            "variant1": {
                "mean_return": v1_summary["mean_return"],
                "success_rate": v1_summary["success_rate"],
                "mean_steps": v1_summary["mean_steps"],
            },
        }
        rows.append(row)
        print(f"orig={row['original']['mean_return']:.1f}, "
              f"V1 success={row['variant1']['success_rate']:.1%}")
    return rows


def _aggregate(rows: list[dict], condition: str) -> dict:
    returns = [r[condition]["mean_return"] for r in rows]
    success = [r[condition]["success_rate"] for r in rows]
    return {
        "mean_return": float(np.mean(returns)),
        "std_return_across_policies": float(np.std(returns, ddof=1)),
        "mean_success": float(np.mean(success)),
        "std_success_across_policies": float(np.std(success, ddof=1)),
        "per_policy_return": [float(x) for x in returns],
        "per_policy_success": [float(x) for x in success],
    }


def main() -> int:
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = train_and_evaluate()

    baseline_path = RESULTS / "evaluation_results.json"
    with open(baseline_path, encoding="utf-8") as handle:
        baseline = json.load(handle)["QLearning"]

    # Baseline V1 success is read from the bonus results, never hard-coded.
    with open(RESULTS / "bonus/robustness_results.json", encoding="utf-8") as handle:
        bonus = json.load(handle)
    v1_baseline = bonus["conditions"]["variant1_start"]["methods"]["ql"]
    v1_base_success = float(v1_baseline["success_rate"])
    v1_base_return = float(v1_baseline["mean_return"])

    payload = {
        "method": "Optimistic Q-Learning (extension)",
        "single_change": (
            "Initial Q-table value 165.0 instead of 0.0. All other components "
            "(alpha, epsilon schedule, update rule, tie-breaking, evaluation "
            "protocol) are identical to the baseline."
        ),
        "why_165": (
            "The largest entry of the optimal value table is 134.42 (frozen "
            "VI solution), so 165 is above every optimal action value and "
            "every action is initially optimistic."
        ),
        "hyperparameters": {
            "alpha": cfg.QL_ALPHA,
            "gamma": cfg.QL_GAMMA,
            "epsilon_start": cfg.QL_EPSILON_START,
            "epsilon_min": cfg.QL_EPSILON_MIN,
            "epsilon_decay": cfg.QL_EPSILON_DECAY,
            "episodes": cfg.QL_NUM_EPISODES,
            "optimistic_value": OPTIMISTIC_VALUE,
        },
        "per_seed": rows,
        "original": {
            "baseline": {
                "mean_return": baseline["mean_return"],
                "std_across_policies": baseline["std_across_policies"],
                "success_rate": baseline["success_rate"],
                "mean_length": baseline["mean_length"],
                "mean_treasures": baseline["mean_treasures"],
                "per_policy_means": baseline["per_policy_means"],
            },
            "extension": _aggregate(rows, "original"),
        },
        "variant1": {
            "baseline": {
                "mean_return": v1_base_return,
                "success_rate": v1_base_success,
                "source": "experiments/results/bonus/robustness_results.json",
            },
            "extension": _aggregate(rows, "variant1"),
        },
    }

    out_path = OUT_DIR / "improved_qlearning.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    # ── Figure: per-policy comparison, original and V1 ──
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))

    baseline_ret = baseline["per_policy_means"]
    ext_ret = payload["original"]["extension"]["per_policy_return"]
    x = np.arange(len(cfg.TRAINING_SEEDS))
    width = 0.38
    axes[0].bar(x - width / 2, baseline_ret, width, label="Baseline Q-Learning",
                color="tab:blue")
    axes[0].bar(x + width / 2, ext_ret, width, label="Optimistic init (extension)",
                color="tab:orange")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(s) for s in cfg.TRAINING_SEEDS])
    axes[0].set_xlabel("Training seed")
    axes[0].set_ylabel("Mean return (500 greedy episodes)")
    axes[0].set_title("Original environment")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    v1_base = v1_base_success
    v1_ext = payload["variant1"]["extension"]["mean_success"]
    per_v1 = payload["variant1"]["extension"]["per_policy_success"]
    axes[1].bar([0], [v1_base], 0.5, label="Baseline Q-Learning", color="tab:blue")
    axes[1].bar([1], [v1_ext], 0.5, label="Optimistic init (extension)", color="tab:orange")
    for i, value in enumerate([v1_base, v1_ext]):
        axes[1].text(i, value + 0.02, f"{value:.1%}", ha="center", fontsize=9)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Baseline", "Extension"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Success rate (V1 starts)")
    axes[1].set_title("Variant 1: unseen start distribution")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("Optimistic-initialisation Q-Learning versus the baseline", fontsize=11)
    fig.tight_layout()
    save_figure(fig, "ql_optimistic_comparison")

    print(f"Results: {out_path}")
    print(f"Original: baseline {baseline['mean_return']:.2f} -> "
          f"extension {payload['original']['extension']['mean_return']:.2f}")
    print(f"V1 success: baseline {v1_base:.1%} -> extension {v1_ext:.1%}")
    print(f"V1 per-policy success: {[round(x, 3) for x in per_v1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
