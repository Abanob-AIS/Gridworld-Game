"""
sensitivity.py — Hyperparameter sensitivity analysis (Phase 2).

Three curves, each with the spread over training seeds:

1. Q-Learning learning rate alpha  (existing tuning experiment,
   experiments/results/tuning_results.json, 3 seeds x 50 validation episodes).
2. Q-Learning exploration schedule: epsilon decay factor in
   {0.99, 0.999, 0.9999}  (new runs, 3 seeds x 50 validation episodes).
3. REINFORCE learning rate in {0.0005, 0.001, 0.002}  (new runs, 3 seeds x
   50 validation episodes), all other hyperparameters fixed at the selected
   configuration C2.

All runs use the validation seeds [7000, 8000, 9000], which are disjoint from
training and evaluation seeds.  No value is interpolated: every marker is an
observed run.

Usage (from the project root):
    python analysis_scripts/sensitivity.py
    python analysis_scripts/sensitivity.py --skip-new   # plot alpha only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from agents.q_learning import QLearningAgent
from agents.reinforce_agent import ReinforceAgent
from environment.game_env import TreasureHunterEnv
from evaluation.evaluator import evaluate_policy
from visualization.figure_utils import save_figure

RESULTS = PROJECT_ROOT / "experiments/results"
OUT_DIR = RESULTS / "final"
TUNING_PATH = RESULTS / "tuning_results.json"

QL_DECAYS = (0.99, 0.999, 0.9999)
RF_LRS = (0.0005, 0.001, 0.002)
SWEEP_SEEDS = cfg.TRAINING_SEEDS[:3]


def _summary(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "per_seed": [float(v) for v in values],
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n_seeds": int(arr.size),
    }


def ql_epsilon_sweep() -> dict:
    """Train Q-Learning with three epsilon-decay factors."""
    out: dict[str, dict] = {}
    for decay in QL_DECAYS:
        print(f"QL epsilon_decay={decay} ...", end=" ", flush=True)
        means = []
        for seed in SWEEP_SEEDS:
            env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=seed)
            agent = QLearningAgent(
                alpha=cfg.QL_ALPHA,
                epsilon_start=cfg.QL_EPSILON_START,
                epsilon_min=cfg.QL_EPSILON_MIN,
                epsilon_decay=decay,
                seed=seed,
            )
            agent.train(env, num_episodes=cfg.QL_NUM_EPISODES)
            result = evaluate_policy(
                agent, eval_seeds=cfg.VAL_SEEDS, eval_episodes=cfg.VAL_EPISODES
            )
            means.append(result["mean_return"])
        out[str(decay)] = {"epsilon_decay": decay, **_summary(means)}
        print(f"val={out[str(decay)]['mean']:.2f}")
    return out


def rf_lr_sweep() -> dict:
    """Train REINFORCE with three Adam learning rates."""
    out: dict[str, dict] = {}
    for lr in RF_LRS:
        print(f"REINFORCE lr={lr} ...", end=" ", flush=True)
        means = []
        for seed in SWEEP_SEEDS:
            env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=seed)
            agent = ReinforceAgent(
                lr=lr,
                entropy_beta=cfg.RF_ENTROPY_BETA,
                batch_episodes=cfg.RF_BATCH_EPISODES,
                seed=seed,
            )
            agent.train(env, num_episodes=cfg.RF_NUM_EPISODES)
            result = evaluate_policy(
                agent, eval_seeds=cfg.VAL_SEEDS, eval_episodes=cfg.VAL_EPISODES
            )
            means.append(result["mean_return"])
        out[str(lr)] = {"lr": lr, **_summary(means)}
        print(f"val={out[str(lr)]['mean']:.2f}")
    return out


def load_alpha_from_tuning() -> dict:
    """Reuse the existing alpha ablation (no re-run, no new numbers)."""
    with open(TUNING_PATH, encoding="utf-8") as handle:
        tuning = json.load(handle)
    out = {}
    for label, entry in tuning["ql"].items():
        out[str(entry["alpha"])] = {
            "alpha": entry["alpha"],
            "val_mean_return": entry["val_mean_return"],
            "per_seed": entry["per_seed"],
            "mean": float(np.mean(entry["per_seed"])),
            "std": float(np.std(entry["per_seed"], ddof=1)),
            "n_seeds": len(entry["per_seed"]),
        }
    return out


def plot(payload: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))

    panels = [
        ("alpha", "Q-Learning learning rate $\\alpha$", axes[0], "tab:blue",
         "Q-Learning: learning rate"),
        ("epsilon_decay", "Q-Learning $\\varepsilon$-decay per episode", axes[1],
         "tab:orange", "Q-Learning: exploration decay"),
        ("rf_lr", "REINFORCE learning rate", axes[2], "tab:green",
         "REINFORCE: learning rate"),
    ]

    for key, xlabel, ax, color, title in panels:
        entries = payload[key]
        xs = [entry.get("alpha", entry.get("epsilon_decay", entry.get("lr")))
              for entry in entries.values()]
        means = [entry["mean"] for entry in entries.values()]
        stds = [entry["std"] for entry in entries.values()]
        order = np.argsort(xs)
        xs = np.asarray(xs, dtype=float)[order]
        if key == "epsilon_decay":
            # Evenly spaced categories: the three decay values are too close
            # to label on a continuous axis.
            xs = np.arange(len(xs), dtype=float)
        means = np.asarray(means, dtype=float)[order]
        stds = np.asarray(stds, dtype=float)[order]
        ax.errorbar(xs, means, yerr=stds, marker="o", capsize=4,
                    color=color, linewidth=1.8, markersize=6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Validation mean return")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        if key == "epsilon_decay":
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(["0.99", "0.999", "0.9999"])
            ax.set_xlim(-0.3, 2.3)
        if key == "rf_lr":
            ax.set_xticks([0.0005, 0.001, 0.002])
            ax.set_xticklabels(["0.0005", "0.001", "0.002"])

    fig.suptitle(
        "Hyperparameter sensitivity (3 training seeds $\\times$ 3 validation "
        "seeds $\\times$ 50 episodes)", fontsize=11)
    fig.tight_layout()
    save_figure(fig, "sensitivity")


def main() -> int:
    parser = argparse.ArgumentParser(description="Hyperparameter sensitivity analysis")
    parser.add_argument("--skip-new", action="store_true",
                        help="Only reuse the existing alpha ablation (no training)")
    parser.add_argument("--replot", action="store_true",
                        help="Redraw the figure from the stored sensitivity.json")
    args = parser.parse_args()

    if args.replot:
        with open(OUT_DIR / "sensitivity.json", encoding="utf-8") as handle:
            payload = json.load(handle)
        plot(payload)
        print(f"Redrew figure from {OUT_DIR / 'sensitivity.json'}")
        return 0

    payload: dict = {
        "protocol": {
            "validation_seeds": list(cfg.VAL_SEEDS),
            "validation_episodes_per_seed": cfg.VAL_EPISODES,
            "training_seeds": list(SWEEP_SEEDS),
            "training_episodes": cfg.QL_NUM_EPISODES,
            "error_bars": (
                "sample standard deviation (ddof=1) across the 3 training seeds"
            ),
            "note": "Every point is an observed run; no interpolation.",
        },
        "alpha": load_alpha_from_tuning(),
        "epsilon_decay": {},
        "rf_lr": {},
    }
    if not args.skip_new:
        payload["epsilon_decay"] = ql_epsilon_sweep()
        payload["rf_lr"] = rf_lr_sweep()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "sensitivity.json"

    if not (payload["epsilon_decay"] and payload["rf_lr"]):
        # ``--skip-new`` must never overwrite a complete stored result with
        # empty sweep sections.
        if out_path.exists():
            print(
                "New sweeps skipped; the existing "
                f"{out_path} was left unchanged. "
                "Use --replot to redraw the figure."
            )
        else:
            print("New sweeps skipped and no stored result exists; nothing written.")
        return 0

    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    plot(payload)
    print(f"Sensitivity results: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
