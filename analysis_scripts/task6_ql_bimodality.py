"""
task6_ql_bimodality.py — QL bimodality analysis from saved Q-tables.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import config as cfg
from agents.q_learning import QLearningAgent
from environment.game_env import TreasureHunterEnv
from environment.grid_map import MAP_INFO, pos_to_index, state_id, split_state_id, index_to_pos

RESULTS_DIR = PROJECT_ROOT / "experiments/results/final"
CHECKPOINTS_DIR = PROJECT_ROOT / "experiments/checkpoints"

def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)

treasures_pos = MAP_INFO.treasure_positions

results = {}

for seed in cfg.TRAINING_SEEDS:
    print(f"\n--- QL seed {seed} ---")
    agent = QLearningAgent(seed=seed)
    agent.load(CHECKPOINTS_DIR / f"ql_seed{seed}.npz")
    data = np.load(CHECKPOINTS_DIR / f"ql_seed{seed}.npz")

    # 1. Greedy rollout on deterministic env
    det_env = TreasureHunterEnv(slip_prob=0.0, seed=0)
    s = det_env.reset()
    path = []
    collected_treasures = []
    (r, c), _ = det_env.index_to_state(s)
    path.append((r, c))
    total_return = 0.0
    done = False
    while not done:
        a = agent.select_action(s, greedy=True)
        s, rew, done, info = det_env.step(a)
        total_return += rew
        (r, c), tmask = det_env.index_to_state(s)
        path.append((r, c))
        if rew == cfg.REWARD_TREASURE:
            # Which treasure?
            for i, tp in enumerate(treasures_pos):
                if tp == (r, c) and f"T{i}" not in collected_treasures:
                    collected_treasures.append(f"T{i}")

    # Final treasure mask
    _, final_mask = det_env.index_to_state(s)
    treasure_set = [f"T{i}" for i in range(5) if final_mask & (1 << i)]

    # 2. V(start, mask=0) = max_a Q(start, 0, a)
    start_state = state_id(pos_to_index(0, 0), 0)
    q_start = agent.Q[start_state]
    v_start = float(np.max(q_start))
    best_first_action = int(np.argmax(q_start))

    # Q-values for first action
    q_start_all = {cfg.ACTION_NAMES[a]: float(q_start[a]) for a in range(4)}

    print(f"  Greedy path: {len(path)-1} steps, return={total_return:.1f}")
    print(f"  Treasure set: {treasure_set}")
    print(f"  V(start,0) = {v_start:.2f}, best_first_action = {cfg.ACTION_NAMES[best_first_action]}")
    print(f"  Q(start,0): {q_start_all}")

    # 3. Training treasure analysis (from saved episode_treasures if available)
    has_treasure_logs = "episode_treasures" in data
    treasure_training_analysis = {}
    if has_treasure_logs:
        ep_treasures = data["episode_treasures"]
        # We don't have per-treasure detail in training logs, only count
        # So we can analyze treasure COUNT per episode range
        ranges = [(0, 1000), (1000, 2500), (2500, 5000)]
        for rng_start, rng_end in ranges:
            subset = ep_treasures[rng_start:rng_end]
            treasure_training_analysis[f"ep{rng_start}-{rng_end}"] = {
                "mean_treasures": float(np.mean(subset)),
                "max_treasures": int(np.max(subset)),
                "frac_collecting_4plus": float(np.mean(subset >= 4)),
            }
            print(f"  Episodes {rng_start}-{rng_end}: mean_tr={np.mean(subset):.2f}, "
                  f"frac>=4={np.mean(subset>=4):.3f}")
    else:
        treasure_training_analysis = "MISSING (episode_treasures not in checkpoint)"
        print("  Training treasure logs: MISSING")

    # 4. First episode collecting T0/T1 (northern loop) - MISSING since we don't
    # have per-treasure-identity logs, only counts
    t0t1_first_episode = "MISSING (per-treasure identity not logged during training)"

    # 5. Stochastic evaluation per-treasure frequency (reuse from audit or recompute)
    t_counts = np.zeros(5, dtype=int)
    total_eps = 0
    for eval_seed in cfg.EVAL_SEEDS:
        for ep in range(cfg.EVAL_EPISODES):
            env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, max_steps=cfg.MAX_STEPS,
                                     seed=eval_seed*10000+ep)
            s = env.reset(); done = False
            while not done:
                a = agent.select_action(s, greedy=True)
                s, r, done, info = env.step(a)
            _, tm = env.index_to_state(s)
            for i in range(5):
                if tm & (1 << i): t_counts[i] += 1
            total_eps += 1
    per_treasure_freq = {f"T{i}": float(t_counts[i]/total_eps) for i in range(5)}
    print(f"  Per-treasure freq (stoch eval): {per_treasure_freq}")

    results[f"seed_{seed}"] = {
        "seed": seed,
        "greedy_det_path": [list(p) for p in path],
        "greedy_det_steps": len(path) - 1,
        "greedy_det_return": total_return,
        "greedy_det_treasure_set": treasure_set,
        "greedy_det_goal_reached": info.get("goal_reached", False),
        "v_start_mask0": v_start,
        "best_first_action": cfg.ACTION_NAMES[best_first_action],
        "q_start_mask0": q_start_all,
        "training_treasure_analysis": treasure_training_analysis,
        "t0t1_first_episode": t0t1_first_episode,
        "per_treasure_freq_stoch": per_treasure_freq,
    }

# Group analysis
group_high = [s for s in results.values() if len(s["greedy_det_treasure_set"]) >= 4]
group_low = [s for s in results.values() if len(s["greedy_det_treasure_set"]) < 4]

results["group_analysis"] = {
    "high_return_seeds": [s["seed"] for s in group_high],
    "high_return_mean": float(np.mean([s["greedy_det_return"] for s in group_high])) if group_high else None,
    "high_return_treasure_sets": [s["greedy_det_treasure_set"] for s in group_high],
    "low_return_seeds": [s["seed"] for s in group_low],
    "low_return_mean": float(np.mean([s["greedy_det_return"] for s in group_low])) if group_low else None,
    "low_return_treasure_sets": [s["greedy_det_treasure_set"] for s in group_low],
}

save_json(results, RESULTS_DIR / "ql_bimodality.json")

print("\n" + "=" * 60)
print("TASK 6: QL BIMODALITY ANALYSIS COMPLETE")
print(f"  High-return group: seeds {[s['seed'] for s in group_high]}, "
      f"treasure sets {[s['greedy_det_treasure_set'] for s in group_high]}")
print(f"  Low-return group:  seeds {[s['seed'] for s in group_low]}, "
      f"treasure sets {[s['greedy_det_treasure_set'] for s in group_low]}")
