"""
task1_compact_ablation.py — REINFORCE compact-encoding ablation.

Train REINFORCE with RF_STATE_ENCODING="compact" (7-dim), same config as one-hot.
Evaluate with identical protocol. Save results.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import config as cfg
from agents.reinforce_agent import ReinforceAgent
from environment.game_env import TreasureHunterEnv
from evaluation.evaluator import evaluate_policy
from evaluation.metrics import sample_efficiency

RESULTS_DIR = PROJECT_ROOT / "experiments/results/final"
CHECKPOINTS_DIR = PROJECT_ROOT / "experiments/checkpoints"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)

def collect_all_returns(agent, greedy=True):
    all_returns = []
    for seed in cfg.EVAL_SEEDS:
        for ep in range(cfg.EVAL_EPISODES):
            env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, max_steps=cfg.MAX_STEPS, seed=seed*10000+ep)
            s = env.reset(); ep_ret = 0.0; done = False
            while not done:
                a = agent.select_action(s, greedy=greedy, env=env)
                s, r, done, info = env.step(a); ep_ret += r
            all_returns.append(ep_ret)
    return all_returns

def per_treasure_freq(agent):
    t_counts = np.zeros(cfg.NUM_TREASURES, dtype=int); total = 0
    for seed in cfg.EVAL_SEEDS:
        for ep in range(cfg.EVAL_EPISODES):
            env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, max_steps=cfg.MAX_STEPS, seed=seed*10000+ep)
            s = env.reset(); done = False
            while not done:
                a = agent.select_action(s, greedy=True, env=env)
                s, r, done, info = env.step(a)
            _, tmask = env.index_to_state(s)
            for i in range(cfg.NUM_TREASURES):
                if tmask & (1 << i): t_counts[i] += 1
            total += 1
    return t_counts, total

# Best RF config from tuning: C2 (entropy_beta=0.01, batch=10, lr=0.001)
COMPACT_CONFIG = {"lr": 0.001, "entropy_beta": 0.01, "batch_episodes": 10}

print("=" * 60)
print("TASK 1: REINFORCE COMPACT-ENCODING ABLATION")
print("=" * 60)

# Load one-hot reference from saved results
with open(PROJECT_ROOT / "experiments/results/evaluation_results.json") as f:
    onehot_saved = json.load(f)
with open(PROJECT_ROOT / "experiments/results/training_summaries.json") as f:
    onehot_train = json.load(f)

# Also load one-hot training logs for MA comparison
onehot_ma100 = {}
for seed in cfg.TRAINING_SEEDS:
    data = np.load(CHECKPOINTS_DIR / f"rf_seed{seed}.logs.npz")
    returns = data["episode_returns"]
    ma = {}
    for ep in [500, 1000, 2500, 5000]:
        if ep <= len(returns):
            ma[str(ep)] = float(np.mean(returns[max(0,ep-100):ep]))
    onehot_ma100[seed] = ma

# Reference for sample efficiency
vi_reference = onehot_saved["ValueIteration"]["mean_return"]  # 153.69

# Train compact
compact_results = {"training": [], "evaluation": {}}
compact_all_returns_greedy = []
compact_all_returns_sampled = []
compact_per_policy_greedy = []
compact_per_policy_sampled = []
compact_ma100 = {}
compact_per_treasure = {}

for seed in cfg.TRAINING_SEEDS:
    print(f"\n  Training compact RF seed {seed}...", flush=True)
    env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=seed)
    agent = ReinforceAgent(
        input_dim=cfg.RF_INPUT_DIM_COMPACT,  # 7
        encoding="compact",
        hidden_size=cfg.RF_HIDDEN_SIZE,
        lr=COMPACT_CONFIG["lr"],
        gamma=cfg.RF_GAMMA,
        entropy_beta=COMPACT_CONFIG["entropy_beta"],
        batch_episodes=COMPACT_CONFIG["batch_episodes"],
        seed=seed,
    )
    t0 = time.perf_counter()
    agent.train(env, num_episodes=cfg.RF_NUM_EPISODES)
    wall_time = time.perf_counter() - t0

    # Save checkpoint
    agent.save(CHECKPOINTS_DIR / f"rf_compact_seed{seed}")

    # MA(100) at key points
    returns = agent.episode_returns
    ma = {}
    for ep in [500, 1000, 2500, 5000]:
        if ep <= len(returns):
            ma[str(ep)] = float(np.mean(returns[max(0,ep-100):ep]))
    compact_ma100[seed] = ma

    # Training summary
    train_summary = {
        "seed": seed, "encoding": "compact", "input_dim": 7,
        "wall_time_s": round(wall_time, 4),
        "mean_return_last100": float(np.mean(returns[-100:])),
        "total_env_steps": agent._total_steps,
        "ma100": ma,
    }
    compact_results["training"].append(train_summary)
    print(f"    wall_time={wall_time:.1f}s, last100={train_summary['mean_return_last100']:.1f}")

    # Evaluate greedy
    eval_result = evaluate_policy(agent)
    ep_returns = collect_all_returns(agent, greedy=True)
    compact_all_returns_greedy.extend(ep_returns)
    compact_per_policy_greedy.append({
        "seed": seed, **eval_result
    })

    # Evaluate sampled
    sampled_returns = collect_all_returns(agent, greedy=False)
    compact_all_returns_sampled.extend(sampled_returns)
    compact_per_policy_sampled.append({
        "seed": seed, "mean_return": float(np.mean(sampled_returns)),
        "std_return": float(np.std(sampled_returns)),
        "success_rate": eval_result["success_rate"],
    })

    # Per-treasure frequency
    tc, tot = per_treasure_freq(agent)
    compact_per_treasure[seed] = {
        "counts": tc.tolist(), "freq": (tc/tot).tolist(), "total_eps": tot
    }

    # Sample efficiency
    cum_steps = agent.cumulative_steps
    se = sample_efficiency(returns, cum_steps, vi_reference)
    train_summary["sample_efficiency"] = {
        "episode_reached": se["episode_reached"],
        "steps_reached": se["steps_reached"],
    }
    print(f"    eval_greedy={eval_result['mean_return']:.2f}, "
          f"treasures={eval_result['mean_treasures']:.2f}, "
          f"se_ep={se['episode_reached']}")

# Aggregate
compact_greedy_means = [p["mean_return"] for p in compact_per_policy_greedy]
compact_sampled_means = [p["mean_return"] for p in compact_per_policy_sampled]

compact_results["evaluation"] = {
    "greedy": {
        "grand_mean": float(np.mean(compact_greedy_means)),
        "std_across_policies": float(np.std(compact_greedy_means)),
        "pooled_per_episode_std": float(np.std(compact_all_returns_greedy)),
        "per_policy": compact_per_policy_greedy,
        "n_episodes_total": len(compact_all_returns_greedy),
    },
    "sampled": {
        "grand_mean": float(np.mean(compact_sampled_means)),
        "std_across_policies": float(np.std(compact_sampled_means)),
        "pooled_per_episode_std": float(np.std(compact_all_returns_sampled)),
        "per_policy": compact_per_policy_sampled,
        "n_episodes_total": len(compact_all_returns_sampled),
    },
}
compact_results["per_treasure"] = compact_per_treasure
compact_results["ma100_per_seed"] = {str(k): v for k, v in compact_ma100.items()}
compact_results["config"] = COMPACT_CONFIG
compact_results["encoding"] = "compact"
compact_results["input_dim"] = 7

# One-hot reference (from saved)
onehot_policy_means = onehot_saved["REINFORCE"]["per_policy_means"]
compact_results["comparison"] = {
    "onehot_grand_mean": float(np.mean(onehot_policy_means)),
    "onehot_std_across_policies": float(np.std(onehot_policy_means)),
    "compact_grand_mean": float(np.mean(compact_greedy_means)),
    "compact_std_across_policies": float(np.std(compact_greedy_means)),
    "onehot_per_policy": onehot_policy_means,
    "compact_per_policy": compact_greedy_means,
    "onehot_ma100": {str(k): v for k, v in onehot_ma100.items()},
    "compact_ma100": {str(k): v for k, v in compact_ma100.items()},
}

save_json(compact_results, RESULTS_DIR / "ablation_compact.json")

# CSV
with open(RESULTS_DIR / "ablation_compact.csv", "w") as f:
    f.write("encoding,seed,mean_return,std_return,success_rate,mean_length,mean_treasures,wall_time_s\n")
    for i, seed in enumerate(cfg.TRAINING_SEEDS):
        oh_tr = onehot_train["rf"][i]
        f.write(f"onehot,{seed},{onehot_policy_means[i]:.2f},,,,"
                f"{oh_tr['wall_time_s']}\n")
    for pp, tr in zip(compact_per_policy_greedy, compact_results["training"]):
        f.write(f"compact,{pp['seed']},{pp['mean_return']:.2f},{pp['std_return']:.2f},"
                f"{pp['success_rate']:.4f},{pp['mean_length']:.2f},"
                f"{pp['mean_treasures']:.2f},{tr['wall_time_s']}\n")

print("\n" + "=" * 60)
print("TASK 1 COMPLETE")
print(f"  Compact grand mean: {np.mean(compact_greedy_means):.2f} ± {np.std(compact_greedy_means):.2f}")
print(f"  Onehot grand mean:  {np.mean(onehot_policy_means):.2f} ± {np.std(onehot_policy_means):.2f}")
print(f"Results: {RESULTS_DIR / 'ablation_compact.json'}")
print("=" * 60)
