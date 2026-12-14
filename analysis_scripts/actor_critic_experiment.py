"""
actor_critic_experiment.py — Phase 5: tabular Actor-Critic versus REINFORCE.

Trains the tabular one-step Actor-Critic (`agents/actor_critic.py`) on the
same five seeds, episode budget and reward as REINFORCE, evaluates every
policy with the standard 5 x 100 greedy protocol, and compares learning
curves and final statistics with the REINFORCE baseline.

Actor-Critic is an extension; the three baseline algorithms and their results
are untouched.

Usage (from the project root):
    python analysis_scripts/actor_critic_experiment.py
"""
from __future__ import annotations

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
from agents.actor_critic import TabularActorCritic
from agents.reinforce_agent import ReinforceAgent
from environment.game_env import TreasureHunterEnv
from evaluation.evaluator import evaluate_policy
from evaluation.comparison import aggregate_policy_results
from visualization.figure_utils import save_figure

RESULTS = PROJECT_ROOT / "experiments/results"
OUT_DIR = RESULTS / "final"
CHECKPOINTS = PROJECT_ROOT / "experiments/checkpoints"

ALPHA_ACTOR = 0.001
ALPHA_CRITIC = 0.05


def rolling_mean(values: list[float], window: int = 100) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def train_all() -> list[dict]:
    rows = []
    for seed in cfg.TRAINING_SEEDS:
        print(f"Actor-Critic seed {seed} ...", end=" ", flush=True)
        env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=seed)
        agent = TabularActorCritic(
            alpha_actor=ALPHA_ACTOR,
            alpha_critic=ALPHA_CRITIC,
            gamma=cfg.GAMMA,
            seed=seed,
        )
        agent.train(env, num_episodes=cfg.TRAIN_EPISODES)
        agent.save(CHECKPOINTS / f"ac_seed{seed}.npz")
        result = evaluate_policy(agent)
        rows.append({
            "seed": seed,
            "wall_time_s": agent.wall_time,
            "training_returns": agent.episode_returns,
            "evaluation": result,
        })
        print(f"eval={result['mean_return']:.1f}, success={result['success_rate']:.1%}")
    return rows


def main() -> int:
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = train_all()
    per_policy = {str(row["seed"]): row["evaluation"] for row in rows}
    aggregate = aggregate_policy_results(
        per_policy,
        population=(
            "Mean over the 5 independently trained Actor-Critic policies; each "
            "policy contributes 500 greedy evaluation episodes "
            "(5 evaluation seed blocks x 100)."
        ),
        block_kind="training seed",
    )

    # REINFORCE comparison: same protocol, baseline numbers from the validated
    # evaluation file (never recomputed or modified here).
    with open(RESULTS / "evaluation_results.json", encoding="utf-8") as handle:
        rf = json.load(handle)["REINFORCE"]

    payload = {
        "method": "Tabular one-step Actor-Critic (extension)",
        "algorithm": {
            "actor": "softmax over 4 actions per state (3,200 x 4 table)",
            "critic": "state-value table V(s) (3,200 entries)",
            "advantage": "TD error delta = r + gamma V(s') - V(s)",
            "policy_update": "theta[s,a] += alpha_actor * delta * (1[a] - pi(a|s))",
            "value_update": "V(s) += alpha_critic * delta",
            "terminal_handling": (
                "goal is a true terminal (no bootstrap); truncation bootstraps"
            ),
        },
        "hyperparameters": {
            "alpha_actor": ALPHA_ACTOR,
            "alpha_critic": ALPHA_CRITIC,
            "gamma": cfg.GAMMA,
            "episodes": cfg.TRAIN_EPISODES,
            "seed_list": list(cfg.TRAINING_SEEDS),
        },
        "per_seed": [
            {
                "seed": row["seed"],
                "wall_time_s": row["wall_time_s"],
                "mean_return": row["evaluation"]["mean_return"],
                "success_rate": row["evaluation"]["success_rate"],
                "mean_steps": row["evaluation"]["mean_length"],
                "mean_treasures": row["evaluation"]["mean_treasures"],
            }
            for row in rows
        ],
        "actor_critic": aggregate,
        "reinforce": {
            "mean_return": rf["mean_return"],
            "std_across_policies": rf["std_across_policies"],
            "success_rate": rf["success_rate"],
            "mean_length": rf["mean_length"],
            "mean_treasures": rf["mean_treasures"],
            "per_policy_means": rf["per_policy_means"],
        },
    }

    out_path = OUT_DIR / "actor_critic.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    # ── Learning curves: rolling mean over 100 episodes, mean +- std ──
    ac_curves = [rolling_mean(row["training_returns"]) for row in rows]
    rf_curves = []
    for seed in cfg.TRAINING_SEEDS:
        logs = np.load(CHECKPOINTS / f"rf_seed{seed}.logs.npz")
        rf_curves.append(rolling_mean(logs["episode_returns"].tolist()))

    def stack_mean_std(curves):
        length = min(len(c) for c in curves)
        arr = np.vstack([c[:length] for c in curves])
        return arr.mean(axis=0), arr.std(axis=0), length

    ac_mean, ac_std, ac_len = stack_mean_std(ac_curves)
    rf_mean, rf_std, rf_len = stack_mean_std(rf_curves)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ax = axes[0]
    for mean, std, length, label, color in (
        (ac_mean, ac_std, ac_len, "Actor-Critic (extension)", "tab:orange"),
        (rf_mean, rf_std, rf_len, "REINFORCE (baseline)", "tab:blue"),
    ):
        x = np.arange(100, 100 + length)
        ax.plot(x, mean, label=label, color=color, linewidth=1.6)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Return (100-episode rolling mean)")
    ax.set_title("Learning curves, mean $\\pm$ std over 5 seeds")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    labels = ["Actor-Critic", "REINFORCE"]
    means = [aggregate["mean_return"], rf["mean_return"]]
    stds = [aggregate["std_across_policies"], rf["std_across_policies"]]
    bars = ax.bar(labels, means, 0.5, yerr=stds, capsize=5,
                  color=["tab:orange", "tab:blue"])
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2,
                f"{value:.1f}", ha="center", fontsize=9)
    ax.set_ylabel("Mean return (500 greedy episodes)")
    ax.set_title("Final evaluation, mean $\\pm$ std across policies")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Tabular Actor-Critic versus REINFORCE under an identical protocol",
                 fontsize=11)
    fig.tight_layout()
    save_figure(fig, "actor_critic_comparison")

    print(f"Results: {out_path}")
    print(f"AC mean return: {aggregate['mean_return']:.2f} "
          f"+- {aggregate['std_across_policies']:.2f}, "
          f"success {aggregate['success_rate']:.1%}")
    print(f"REINFORCE: {rf['mean_return']:.2f} +- {rf['std_across_policies']:.2f}, "
          f"success {rf['success_rate']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
