"""
run_experiments.py — Run all training, evaluation, and comparison.

Usage:
    python run_experiments.py [--phase PHASE]

Phases:
    tune   — Tuning (3 configs each on VAL_SEEDS)
    train  — Full training (all 5 seeds)
    eval   — Evaluation (all EVAL_SEEDS × 100 episodes)
    all    — All phases
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

import config as cfg
from agents.value_iteration import ValueIterationAgent
from agents.q_learning import QLearningAgent
from agents.reinforce_agent import ReinforceAgent
from environment.game_env import TreasureHunterEnv
from evaluation.evaluator import evaluate_policy
from evaluation.metrics import sample_efficiency
from evaluation.comparison import (
    aggregate_policy_results,
    build_comparison_table,
    save_comparison,
)
from training.trainer import train_vi, train_ql, train_reinforce

RESULTS_DIR = Path("experiments/results")
CHECKPOINTS_DIR = Path("experiments/checkpoints")


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


# ══════════════════════════════════════════════════════════════
# PHASE 5a: TUNING
# ══════════════════════════════════════════════════════════════

def run_tuning():
    print("=" * 60)
    print("PHASE 5a: TUNING")
    print("=" * 60)

    tuning_seeds = cfg.TRAINING_SEEDS[:3]
    tuning_results = {"ql": {}, "rf": {}}

    # ── Q-Learning tuning: vary alpha ──
    print("\n--- Q-Learning Tuning ---")
    for alpha in cfg.QL_TUNING_GRID["alpha"]:
        label = f"ql_tune_alpha{alpha}"
        print(f"  Config: alpha={alpha} ...", end=" ", flush=True)
        seed_returns = []
        for seed in tuning_seeds:
            env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=seed)
            agent = QLearningAgent(alpha=alpha, seed=seed)
            agent.train(env, num_episodes=cfg.QL_NUM_EPISODES)
            # Evaluate on VAL_SEEDS
            result = evaluate_policy(agent, eval_seeds=cfg.VAL_SEEDS, eval_episodes=cfg.VAL_EPISODES)
            seed_returns.append(result["mean_return"])
        mean_val = float(np.mean(seed_returns))
        tuning_results["ql"][label] = {
            "alpha": alpha,
            "val_mean_return": mean_val,
            "per_seed": seed_returns,
        }
        print(f"val_mean={mean_val:.1f}")

    # Select best QL config
    best_ql = max(tuning_results["ql"].items(), key=lambda x: x[1]["val_mean_return"])
    tuning_results["ql_best"] = {"label": best_ql[0], **best_ql[1]}
    print(f"  Best QL: {best_ql[0]} (val_mean={best_ql[1]['val_mean_return']:.1f})")

    # ── REINFORCE tuning: 3 configs ──
    print("\n--- REINFORCE Tuning ---")
    for config_name, config in cfg.RF_TUNING_GRID.items():
        label = f"rf_tune_{config_name}"
        print(f"  Config {config_name}: {config} ...", end=" ", flush=True)
        seed_returns = []
        for seed in tuning_seeds:
            env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=seed)
            agent = ReinforceAgent(
                lr=config["lr"],
                entropy_beta=config["entropy_beta"],
                batch_episodes=config["batch_episodes"],
                seed=seed,
            )
            agent.train(env, num_episodes=cfg.RF_NUM_EPISODES)
            result = evaluate_policy(agent, eval_seeds=cfg.VAL_SEEDS, eval_episodes=cfg.VAL_EPISODES)
            seed_returns.append(result["mean_return"])
        mean_val = float(np.mean(seed_returns))
        tuning_results["rf"][label] = {
            "config": config,
            "val_mean_return": mean_val,
            "per_seed": seed_returns,
        }
        print(f"val_mean={mean_val:.1f}")

    best_rf = max(tuning_results["rf"].items(), key=lambda x: x[1]["val_mean_return"])
    tuning_results["rf_best"] = {"label": best_rf[0], **best_rf[1]}
    print(f"  Best RF: {best_rf[0]} (val_mean={best_rf[1]['val_mean_return']:.1f})")

    save_json(tuning_results, RESULTS_DIR / "tuning_results.json")
    print(f"\nTuning results saved to {RESULTS_DIR / 'tuning_results.json'}")
    return tuning_results


# ══════════════════════════════════════════════════════════════
# PHASE 5b: FINAL TRAINING
# ══════════════════════════════════════════════════════════════

def run_training(tuning_results=None):
    print("\n" + "=" * 60)
    print("PHASE 5b: FINAL TRAINING")
    print("=" * 60)

    training_summaries = {}

    # Load tuning results if not provided
    if tuning_results is None:
        tuning_path = RESULTS_DIR / "tuning_results.json"
        if tuning_path.exists():
            with open(tuning_path) as f:
                tuning_results = json.load(f)

    # Determine best hyperparams
    best_alpha = cfg.QL_ALPHA
    best_rf_config = {"lr": cfg.RF_LR, "entropy_beta": cfg.RF_ENTROPY_BETA, "batch_episodes": cfg.RF_BATCH_EPISODES}
    if tuning_results:
        if "ql_best" in tuning_results:
            best_alpha = tuning_results["ql_best"]["alpha"]
        if "rf_best" in tuning_results and "config" in tuning_results["rf_best"]:
            best_rf_config = tuning_results["rf_best"]["config"]

    print(f"  Best QL alpha: {best_alpha}")
    print(f"  Best RF config: {best_rf_config}")

    # ── Value Iteration (stochastic) ──
    print("\n--- Value Iteration (stochastic, SLIP_PROB=0.1) ---")
    vi_summary = train_vi(slip_prob=cfg.SLIP_PROB, label="vi_stochastic")
    training_summaries["vi"] = vi_summary
    print(f"  Converged in {vi_summary['iterations']} iterations ({vi_summary['wall_time_s']:.2f}s)")

    # ── Q-Learning × 5 seeds ──
    print("\n--- Q-Learning (5 seeds) ---")
    ql_summaries = []
    for seed in cfg.TRAINING_SEEDS:
        print(f"  Seed {seed} ...", end=" ", flush=True)
        summary = train_ql(seed=seed, alpha=best_alpha, label=f"ql_seed{seed}")
        ql_summaries.append(summary)
        print(f"wall_time={summary['wall_time_s']:.1f}s, "
              f"mean_last100={summary['mean_return_last100']:.1f}")
    training_summaries["ql"] = ql_summaries

    # ── REINFORCE × 5 seeds ──
    print("\n--- REINFORCE (5 seeds) ---")
    rf_summaries = []
    for seed in cfg.TRAINING_SEEDS:
        print(f"  Seed {seed} ...", end=" ", flush=True)
        summary = train_reinforce(
            seed=seed,
            lr=best_rf_config["lr"],
            entropy_beta=best_rf_config["entropy_beta"],
            batch_episodes=best_rf_config["batch_episodes"],
            label=f"rf_seed{seed}",
        )
        rf_summaries.append(summary)
        print(f"wall_time={summary['wall_time_s']:.1f}s, "
              f"mean_last100={summary['mean_return_last100']:.1f}")
    training_summaries["rf"] = rf_summaries

    save_json(training_summaries, RESULTS_DIR / "training_summaries.json")
    print(f"\nTraining summaries saved to {RESULTS_DIR / 'training_summaries.json'}")
    return training_summaries


# ══════════════════════════════════════════════════════════════
# PHASE 5c: EVALUATION
# ══════════════════════════════════════════════════════════════

def run_evaluation():
    print("\n" + "=" * 60)
    print("PHASE 5c: EVALUATION")
    print("=" * 60)

    eval_results = {}

    # NOTE ON POPULATIONS (this is what the old code got wrong):
    # ``mean_return`` is always the mean over the independently evaluated
    # policies and therefore ALWAYS equals mean(per_policy_means).  The
    # best-policy metrics are kept separately under ``best_policy`` and are
    # never mixed into the aggregate fields.

    # ── VI evaluation (one deterministic planner) ──
    print("\n--- Value Iteration Evaluation (1 policy × 500 episodes) ---")
    vi_env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0)
    vi_agent = ValueIterationAgent(vi_env)
    vi_agent.load(CHECKPOINTS_DIR / "vi_stochastic.npz")
    vi_eval = evaluate_policy(vi_agent)
    eval_results["ValueIteration"] = aggregate_policy_results(
        {"vi_stochastic": vi_eval},
        population=(
            "Single deterministic Value Iteration policy (no training seed). "
            "500 greedy evaluation episodes = 5 evaluation seed blocks x 100. "
            "The reported spread is across the five evaluation seed blocks "
            "(environment stochasticity), not across training runs."
        ),
        block_kind="evaluation seed block",
    )
    print(f"  Mean return: {vi_eval['mean_return']:.2f} ± {vi_eval['std_return']:.2f} (per-episode)")
    print(f"  Success rate: {vi_eval['success_rate']:.1%}")
    print(f"  Timeout fraction: {vi_eval['timeout_fraction']:.1%}")

    # ── Q-Learning evaluation (5 independently trained policies) ──
    print("\n--- Q-Learning Evaluation (5 policies × 500 episodes each) ---")
    ql_per_policy = {}
    for seed in cfg.TRAINING_SEEDS:
        agent = QLearningAgent(seed=seed)
        agent.load(CHECKPOINTS_DIR / f"ql_seed{seed}.npz")
        result = evaluate_policy(agent)
        ql_per_policy[str(seed)] = result
        print(f"  Seed {seed}: mean={result['mean_return']:.2f}, success={result['success_rate']:.1%}")

    eval_results["QLearning"] = aggregate_policy_results(
        ql_per_policy,
        population=(
            "Mean over the 5 independently trained Q-Learning policies; each "
            "policy contributes 500 greedy evaluation episodes "
            "(5 evaluation seed blocks x 100)."
        ),
        block_kind="training seed",
    )

    # ── REINFORCE evaluation (5 independently trained policies) ──
    print("\n--- REINFORCE Evaluation (5 policies × 500 episodes each) ---")
    rf_per_policy = {}
    for seed in cfg.TRAINING_SEEDS:
        agent = ReinforceAgent(seed=seed)
        agent.load(CHECKPOINTS_DIR / f"rf_seed{seed}")
        result = evaluate_policy(agent)
        rf_per_policy[str(seed)] = result
        print(f"  Seed {seed}: mean={result['mean_return']:.2f}, success={result['success_rate']:.1%}")

    eval_results["REINFORCE"] = aggregate_policy_results(
        rf_per_policy,
        population=(
            "Mean over the 5 independently trained REINFORCE policies; each "
            "policy contributes 500 greedy evaluation episodes "
            "(5 evaluation seed blocks x 100)."
        ),
        block_kind="training seed",
    )

    # ── Best-policy metrics, clearly separated from the aggregate ──
    for name, per_policy in (("QLearning", ql_per_policy), ("REINFORCE", rf_per_policy)):
        best_key = max(per_policy, key=lambda k: per_policy[k]["mean_return"])
        best = per_policy[best_key]
        eval_results[name]["best_policy"] = {
            "label": f"best of {len(per_policy)} policies by mean return (informational only, "
                     "NOT the aggregate reported in any table)",
            "policy_id": best_key,
            "mean_return": best["mean_return"],
            "std_return": best["std_return"],
            "success_rate": best["success_rate"],
            "mean_length": best["mean_length"],
            "mean_treasures": best["mean_treasures"],
            "mean_traps": best["mean_traps"],
            "timeout_fraction": best["timeout_fraction"],
            "n_episodes": best["n_episodes"],
        }
        print(f"  ({name} aggregate mean over policies: "
              f"{eval_results[name]['mean_return']:.2f}; "
              f"best single policy {best_key}: {best['mean_return']:.2f} — informational only)")

    # ── Comparison table ──
    print("\n" + "=" * 60)
    table = build_comparison_table(eval_results)
    print(table)

    save_comparison(eval_results, RESULTS_DIR / "evaluation_results.json")
    print(f"\nEvaluation results saved to {RESULTS_DIR / 'evaluation_results.json'}")

    # ── Sample efficiency ──
    print("\n--- Sample Efficiency ---")
    vi_reference = vi_eval["mean_return"]
    print(f"  VI reference return: {vi_reference:.1f}")

    # Load QL training logs for sample efficiency
    for seed in cfg.TRAINING_SEEDS:
        agent = QLearningAgent(seed=seed)
        data = np.load(CHECKPOINTS_DIR / f"ql_seed{seed}.npz")
        ep_returns = data["episode_returns"].tolist()
        cum_steps = data["cumulative_steps"].tolist()
        se = sample_efficiency(ep_returns, cum_steps, vi_reference)
        if se["episode_reached"] is not None:
            print(f"  QL seed {seed}: reached 90% of VI at episode {se['episode_reached']}, "
                  f"step {se['steps_reached']}")
        else:
            print(f"  QL seed {seed}: never reached 90% of VI")

    return eval_results


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Run experiments")
    parser.add_argument("--phase", default="all",
                        choices=["tune", "train", "eval", "all"])
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    tuning_results = None
    if args.phase in ("tune", "all"):
        tuning_results = run_tuning()

    if args.phase in ("train", "all"):
        run_training(tuning_results)

    if args.phase in ("eval", "all"):
        run_evaluation()

    total_time = time.perf_counter() - t0
    print(f"\nTotal experiment time: {total_time:.1f}s ({total_time / 60:.1f}min)")


if __name__ == "__main__":
    main()
