"""
audit_compute.py — Read-only audit computations for AUDIT_REPORT.md.

Loads saved checkpoints and results, computes missing metrics,
and writes CSVs to experiments/results/audit/.

NO RETRAINING. All computations are read-only evaluations or
recomputations from saved weights/logs.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from scipy import stats as sp_stats  # only for Welch t-test

import config as cfg
from agents.value_iteration import ValueIterationAgent
from agents.q_learning import QLearningAgent
from agents.reinforce_agent import ReinforceAgent
from environment.game_env import TreasureHunterEnv
from environment.grid_map import MAP_INFO
from evaluation.evaluator import evaluate_policy
from evaluation.metrics import sample_efficiency

RESULTS_DIR = PROJECT_ROOT / "experiments/results"
CHECKPOINTS_DIR = PROJECT_ROOT / "experiments/checkpoints"
AUDIT_DIR = RESULTS_DIR / "audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


# ══════════════════════════════════════════════════════════════
# SECTION 1: REWARD SANITY CHECK  (re-derive from vi_sanity.json)
# ══════════════════════════════════════════════════════════════
def section1_sanity():
    print("=" * 60)
    print("SECTION 1: REWARD SANITY CHECK")
    print("=" * 60)

    with open(RESULTS_DIR / "vi_sanity.json") as f:
        sanity = json.load(f)

    path = [tuple(p) for p in sanity["path"]]
    treasures_pos = MAP_INFO.treasure_positions  # T0..T4

    # Identify which treasures were collected
    collected = []
    skipped = []
    for i, tp in enumerate(treasures_pos):
        if tp in path:
            collected.append(f"T{i}={tp}")
        else:
            skipped.append(f"T{i}={tp}")

    print(f"  Path length: {sanity['steps']} steps")
    print(f"  Total return: {sanity['total_return']}")
    print(f"  Treasures collected: {sanity['treasures_collected']}/5")
    print(f"  Collected: {collected}")
    print(f"  Skipped: {skipped}")
    print(f"  Traps hit: {sanity['traps_hit']}")
    print(f"  Goal reached: {sanity['goal_reached']}")

    # For skipped T3=(8,1): compute detour cost
    # The optimal path goes (7,0)->(8,0)->(9,0)->... but T3 is at (8,1)
    # From the sanity path, we need to find where T3 could be inserted
    # Simple estimate: extra steps to reach T3 from the nearest point on the path
    # T3 = (8,1). Closest point on path: check path for proximity
    t3_pos = (8, 1)
    min_dist = float('inf')
    closest_idx = -1
    for idx, pos in enumerate(path):
        d = abs(pos[0] - t3_pos[0]) + abs(pos[1] - t3_pos[1])
        if d < min_dist:
            min_dist = d
            closest_idx = idx

    # Detour cost: go to T3 and return = 2 * min_dist steps
    # But collecting T3 gives +20, and each extra step costs -1
    detour_steps = 2 * min_dist
    detour_net = 20 - detour_steps  # +20 treasure - step costs
    print(f"\n  Detour analysis for T3={(8,1)}:")
    print(f"    Closest path point: {path[closest_idx]} at step {closest_idx}")
    print(f"    Manhattan distance: {min_dist}")
    print(f"    Estimated detour steps: {detour_steps}")
    print(f"    Net value of detour: +20 - {detour_steps} = {detour_net}")
    if detour_net <= 0:
        print(f"    -> Skip is RATIONAL (detour cost >= treasure reward)")
    else:
        # Need to also factor in discounting
        # With gamma=0.99 and 28 steps, adding detour_steps delays goal reward
        # Discount penalty on goal = 100 * (1 - 0.99^detour_steps)
        discount_loss = 100 * (1 - 0.99**detour_steps)
        actual_net = 20 - detour_steps - discount_loss
        print(f"    Discount loss on goal reward: {discount_loss:.2f}")
        print(f"    Net value with discounting: {actual_net:.2f}")
        if actual_net <= 0:
            print(f"    -> Skip is RATIONAL (with discounting)")

    # Check trap-free path
    trap_positions = MAP_INFO.trap_positions
    traps_in_path = [p for p in path if p in trap_positions]
    print(f"\n  Trap positions: {trap_positions}")
    print(f"  Traps in optimal path: {traps_in_path}")
    print(f"  Trap-free path: {'YES' if len(traps_in_path) == 0 else 'NO'}")

    result = {
        "path": [list(p) for p in path],
        "steps": sanity["steps"],
        "total_return": sanity["total_return"],
        "treasures_collected": sanity["treasures_collected"],
        "collected_list": collected,
        "skipped_list": skipped,
        "traps_hit": sanity["traps_hit"],
        "goal_reached": sanity["goal_reached"],
        "t3_detour_steps": detour_steps,
        "t3_detour_net": detour_net,
        "trap_free": len(traps_in_path) == 0,
        "verdict": "PASS" if sanity["goal_reached"] and sanity["traps_hit"] == 0 else "DEGENERATE",
    }
    save_json(result, AUDIT_DIR / "section1_sanity.json")
    return result


# ══════════════════════════════════════════════════════════════
# SECTION 2: MAIN RESULTS TABLE  (per-policy eval, Welch t-test)
# ══════════════════════════════════════════════════════════════
def section2_main_results():
    print("\n" + "=" * 60)
    print("SECTION 2: MAIN RESULTS TABLE")
    print("=" * 60)

    # Load VI
    vi_env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0)
    vi_agent = ValueIterationAgent(vi_env)
    vi_agent.load(CHECKPOINTS_DIR / "vi_stochastic.npz")

    # VI eval (single policy, 5 eval seeds × 100 episodes = 500 eps)
    print("  Evaluating VI...")
    vi_eval = evaluate_policy(vi_agent)
    vi_per_seed = vi_eval["per_seed_means"]
    vi_seed_values = list(vi_per_seed.values())

    # Also get per-episode returns for VI
    vi_all_returns = _collect_all_returns(vi_agent, is_reinforce=False)
    vi_pooled_std = float(np.std(vi_all_returns))

    print(f"  VI: mean={vi_eval['mean_return']:.2f}, std={vi_eval['std_return']:.2f}, "
          f"success={vi_eval['success_rate']:.1%}")

    # QL: per-policy detailed evaluation
    print("\n  Evaluating QL (per-policy)...")
    ql_per_policy = []
    ql_all_ep_returns = []
    for seed in cfg.TRAINING_SEEDS:
        agent = QLearningAgent(seed=seed)
        agent.load(CHECKPOINTS_DIR / f"ql_seed{seed}.npz")
        result = evaluate_policy(agent)
        ep_returns = _collect_all_returns(agent, is_reinforce=False)
        ql_all_ep_returns.extend(ep_returns)
        ql_per_policy.append({
            "seed": seed,
            "mean_return": result["mean_return"],
            "std_return": result["std_return"],
            "success_rate": result["success_rate"],
            "mean_length": result["mean_length"],
            "mean_treasures": result["mean_treasures"],
            "mean_traps": result["mean_traps"],
            "timeout_fraction": result["timeout_fraction"],
        })
        print(f"    Seed {seed}: return={result['mean_return']:.2f}, "
              f"success={result['success_rate']:.1%}, "
              f"treasures={result['mean_treasures']:.2f}, "
              f"length={result['mean_length']:.1f}")

    ql_policy_means = [p["mean_return"] for p in ql_per_policy]
    ql_cross_policy_std = float(np.std(ql_policy_means))
    ql_pooled_std = float(np.std(ql_all_ep_returns))
    ql_grand_mean = float(np.mean(ql_policy_means))

    # RF: per-policy detailed evaluation (greedy + sampled)
    print("\n  Evaluating RF (per-policy, greedy)...")
    rf_per_policy_greedy = []
    rf_all_ep_returns_greedy = []
    for seed in cfg.TRAINING_SEEDS:
        agent = ReinforceAgent(seed=seed)
        agent.load(CHECKPOINTS_DIR / f"rf_seed{seed}")
        result = evaluate_policy(agent)
        ep_returns = _collect_all_returns(agent, is_reinforce=True, greedy=True)
        rf_all_ep_returns_greedy.extend(ep_returns)
        rf_per_policy_greedy.append({
            "seed": seed,
            "mean_return": result["mean_return"],
            "std_return": result["std_return"],
            "success_rate": result["success_rate"],
            "mean_length": result["mean_length"],
            "mean_treasures": result["mean_treasures"],
            "mean_traps": result["mean_traps"],
            "timeout_fraction": result["timeout_fraction"],
        })
        print(f"    Seed {seed}: return={result['mean_return']:.2f}, "
              f"success={result['success_rate']:.1%}, "
              f"treasures={result['mean_treasures']:.2f}")

    rf_policy_means_greedy = [p["mean_return"] for p in rf_per_policy_greedy]
    rf_cross_policy_std = float(np.std(rf_policy_means_greedy))
    rf_pooled_std_greedy = float(np.std(rf_all_ep_returns_greedy))
    rf_grand_mean_greedy = float(np.mean(rf_policy_means_greedy))

    # RF sampled evaluation
    print("\n  Evaluating RF (per-policy, sampled)...")
    rf_per_policy_sampled = []
    rf_all_ep_returns_sampled = []
    for seed in cfg.TRAINING_SEEDS:
        agent = ReinforceAgent(seed=seed)
        agent.load(CHECKPOINTS_DIR / f"rf_seed{seed}")
        result = _evaluate_sampled(agent)
        rf_all_ep_returns_sampled.extend(result["all_returns"])
        rf_per_policy_sampled.append({
            "seed": seed,
            "mean_return": result["mean_return"],
            "std_return": result["std_return"],
            "success_rate": result["success_rate"],
            "mean_length": result["mean_length"],
            "mean_treasures": result["mean_treasures"],
        })
        print(f"    Seed {seed}: return={result['mean_return']:.2f}, "
              f"success={result['success_rate']:.1%}")

    rf_sampled_policy_means = [p["mean_return"] for p in rf_per_policy_sampled]
    rf_sampled_grand_mean = float(np.mean(rf_sampled_policy_means))
    rf_sampled_pooled_std = float(np.std(rf_all_ep_returns_sampled))

    # Welch t-test: QL vs VI
    # QL has 5 policy means, VI has 5 eval seed means
    t_stat, p_value = sp_stats.ttest_ind(
        ql_policy_means, vi_seed_values, equal_var=False
    )
    print(f"\n  Welch t-test QL vs VI: t={t_stat:.3f}, p={p_value:.4f}")

    result = {
        "vi": {
            "mean_return": vi_eval["mean_return"],
            "std_return": vi_eval["std_return"],
            "success_rate": vi_eval["success_rate"],
            "mean_length": vi_eval["mean_length"],
            "mean_treasures": vi_eval["mean_treasures"],
            "mean_traps": vi_eval["mean_traps"],
            "timeout_fraction": vi_eval["timeout_fraction"],
            "per_seed_means": vi_seed_values,
            "std_across_seeds": float(np.std(vi_seed_values)),
            "pooled_std": vi_pooled_std,
            "n_episodes": 500,
            "n_policies": 1,
        },
        "ql": {
            "grand_mean": ql_grand_mean,
            "per_policy": ql_per_policy,
            "std_across_policies": ql_cross_policy_std,
            "pooled_per_episode_std": ql_pooled_std,
            "n_episodes_total": len(ql_all_ep_returns),
            "n_policies": 5,
        },
        "rf_greedy": {
            "grand_mean": rf_grand_mean_greedy,
            "per_policy": rf_per_policy_greedy,
            "std_across_policies": rf_cross_policy_std,
            "pooled_per_episode_std": rf_pooled_std_greedy,
            "n_episodes_total": len(rf_all_ep_returns_greedy),
            "n_policies": 5,
        },
        "rf_sampled": {
            "grand_mean": rf_sampled_grand_mean,
            "per_policy": rf_per_policy_sampled,
            "std_across_policies": float(np.std(rf_sampled_policy_means)),
            "pooled_per_episode_std": rf_sampled_pooled_std,
            "n_episodes_total": len(rf_all_ep_returns_sampled),
            "n_policies": 5,
        },
        "welch_ttest_ql_vs_vi": {
            "ql_values": ql_policy_means,
            "vi_values": vi_seed_values,
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "significant_at_005": p_value < 0.05,
        },
    }
    save_json(result, AUDIT_DIR / "section2_main_results.json")

    # Write per-policy CSV
    with open(AUDIT_DIR / "per_policy_table.csv", "w") as f:
        f.write("method,seed,mean_return,std_return,success_rate,mean_length,mean_treasures,mean_traps,timeout_fraction\n")
        f.write(f"VI,all,{vi_eval['mean_return']:.2f},{vi_eval['std_return']:.2f},"
                f"{vi_eval['success_rate']:.4f},{vi_eval['mean_length']:.2f},"
                f"{vi_eval['mean_treasures']:.2f},{vi_eval['mean_traps']:.3f},"
                f"{vi_eval['timeout_fraction']:.4f}\n")
        for pp in ql_per_policy:
            f.write(f"QL,{pp['seed']},{pp['mean_return']:.2f},{pp['std_return']:.2f},"
                    f"{pp['success_rate']:.4f},{pp['mean_length']:.2f},"
                    f"{pp['mean_treasures']:.2f},{pp['mean_traps']:.3f},"
                    f"{pp['timeout_fraction']:.4f}\n")
        for pp in rf_per_policy_greedy:
            f.write(f"RF_greedy,{pp['seed']},{pp['mean_return']:.2f},{pp['std_return']:.2f},"
                    f"{pp['success_rate']:.4f},{pp['mean_length']:.2f},"
                    f"{pp['mean_treasures']:.2f},{pp['mean_traps']:.3f},"
                    f"{pp['timeout_fraction']:.4f}\n")
        for pp in rf_per_policy_sampled:
            f.write(f"RF_sampled,{pp['seed']},{pp['mean_return']:.2f},{pp['std_return']:.2f},"
                    f"{pp['success_rate']:.4f},{pp['mean_length']:.2f},"
                    f"{pp['mean_treasures']:.2f},,,\n")

    return result


def _collect_all_returns(agent, is_reinforce=False, greedy=True):
    """Collect all per-episode returns for an agent across EVAL_SEEDS."""
    all_returns = []
    for seed in cfg.EVAL_SEEDS:
        for ep in range(cfg.EVAL_EPISODES):
            env = TreasureHunterEnv(
                slip_prob=cfg.SLIP_PROB,
                max_steps=cfg.MAX_STEPS,
                seed=seed * 10000 + ep,
            )
            s = env.reset()
            ep_return = 0.0
            done = False
            while not done:
                if is_reinforce:
                    a = agent.select_action(s, greedy=greedy, env=env)
                else:
                    a = agent.select_action(s, greedy=True)
                s, r, done, info = env.step(a)
                ep_return += r
            all_returns.append(ep_return)
    return all_returns


def _evaluate_sampled(agent):
    """Evaluate REINFORCE with sampled actions (greedy=False)."""
    all_returns = []
    all_lengths = []
    all_treasures = []
    all_goal = []
    for seed in cfg.EVAL_SEEDS:
        for ep in range(cfg.EVAL_EPISODES):
            env = TreasureHunterEnv(
                slip_prob=cfg.SLIP_PROB,
                max_steps=cfg.MAX_STEPS,
                seed=seed * 10000 + ep,
            )
            s = env.reset()
            ep_return = 0.0
            ep_len = 0
            ep_tr = 0
            done = False
            while not done:
                a = agent.select_action(s, greedy=False, env=env)
                s, r, done, info = env.step(a)
                ep_return += r
                ep_len += 1
                if r == cfg.REWARD_TREASURE:
                    ep_tr += 1
            all_returns.append(ep_return)
            all_lengths.append(ep_len)
            all_treasures.append(ep_tr)
            all_goal.append(info.get("goal_reached", False))
    return {
        "mean_return": float(np.mean(all_returns)),
        "std_return": float(np.std(all_returns)),
        "success_rate": float(np.mean(all_goal)),
        "mean_length": float(np.mean(all_lengths)),
        "mean_treasures": float(np.mean(all_treasures)),
        "all_returns": all_returns,
    }


# ══════════════════════════════════════════════════════════════
# SECTION 3: TREASURE ANALYSIS
# ══════════════════════════════════════════════════════════════
def section3_treasures():
    print("\n" + "=" * 60)
    print("SECTION 3: TREASURE ANALYSIS")
    print("=" * 60)

    treasures_pos = MAP_INFO.treasure_positions

    results = {}
    for method_name, loader in [
        ("VI", _load_vi),
        ("QL_seed42", lambda: _load_ql(42)),
        ("QL_seed1024", lambda: _load_ql(1024)),
        ("QL_seed123", lambda: _load_ql(123)),
        ("RF_seed123", lambda: _load_rf(123)),
    ]:
        agent, is_rf = loader()
        # Count per-treasure frequency over eval episodes
        t_counts = np.zeros(cfg.NUM_TREASURES, dtype=int)
        total_eps = 0
        for seed in cfg.EVAL_SEEDS:
            for ep in range(cfg.EVAL_EPISODES):
                env = TreasureHunterEnv(
                    slip_prob=cfg.SLIP_PROB,
                    max_steps=cfg.MAX_STEPS,
                    seed=seed * 10000 + ep,
                )
                s = env.reset()
                done = False
                while not done:
                    if is_rf:
                        a = agent.select_action(s, greedy=True, env=env)
                    else:
                        a = agent.select_action(s, greedy=True)
                    s, r, done, info = env.step(a)
                _, tmask = env.index_to_state(s)
                for i in range(cfg.NUM_TREASURES):
                    if tmask & (1 << i):
                        t_counts[i] += 1
                total_eps += 1

        freq = t_counts / total_eps
        results[method_name] = {
            "total_episodes": total_eps,
            "per_treasure_counts": t_counts.tolist(),
            "per_treasure_freq": freq.tolist(),
            "mean_treasures": float(np.sum(freq)),
        }
        print(f"  {method_name}: total_tr={np.sum(freq):.2f}, "
              f"T0={freq[0]:.3f}, T1={freq[1]:.3f}, T2={freq[2]:.3f}, "
              f"T3={freq[3]:.3f}, T4={freq[4]:.3f}")

    # VI deterministic rollout under SLIP_PROB=0 with stochastic policy
    print("\n  VI stochastic policy on deterministic env:")
    vi_env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0)
    vi_agent = ValueIterationAgent(vi_env)
    vi_agent.load(CHECKPOINTS_DIR / "vi_stochastic.npz")

    det_env = TreasureHunterEnv(slip_prob=0.0, seed=0)
    s = det_env.reset()
    det_path = []
    det_return = 0.0
    det_tr = 0
    (r, c), _ = det_env.index_to_state(s)
    det_path.append((r, c))
    done = False
    while not done:
        a = vi_agent.select_action(s)
        s, rew, done, info = det_env.step(a)
        det_return += rew
        (r, c), _ = det_env.index_to_state(s)
        det_path.append((r, c))
        if rew == cfg.REWARD_TREASURE:
            det_tr += 1

    results["vi_stochastic_det_rollout"] = {
        "path": [list(p) for p in det_path],
        "total_return": det_return,
        "treasures": det_tr,
        "steps": len(det_path) - 1,
        "goal_reached": info.get("goal_reached", False),
    }
    print(f"  VI-stochastic on det env: return={det_return:.1f}, "
          f"tr={det_tr}, steps={len(det_path)-1}")

    save_json(results, AUDIT_DIR / "section3_treasures.json")

    # CSV
    with open(AUDIT_DIR / "per_treasure_freq.csv", "w") as f:
        f.write("method,T0_freq,T1_freq,T2_freq,T3_freq,T4_freq,mean_total\n")
        for m, d in results.items():
            if m == "vi_stochastic_det_rollout":
                continue
            freq = d["per_treasure_freq"]
            f.write(f"{m},{freq[0]:.4f},{freq[1]:.4f},{freq[2]:.4f},"
                    f"{freq[3]:.4f},{freq[4]:.4f},{d['mean_treasures']:.4f}\n")

    return results


def _load_vi():
    env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0)
    agent = ValueIterationAgent(env)
    agent.load(CHECKPOINTS_DIR / "vi_stochastic.npz")
    return agent, False

def _load_ql(seed):
    agent = QLearningAgent(seed=seed)
    agent.load(CHECKPOINTS_DIR / f"ql_seed{seed}.npz")
    return agent, False

def _load_rf(seed):
    agent = ReinforceAgent(seed=seed)
    agent.load(CHECKPOINTS_DIR / f"rf_seed{seed}")
    return agent, True


# ══════════════════════════════════════════════════════════════
# SECTION 5: SAMPLE EFFICIENCY
# ══════════════════════════════════════════════════════════════
def section5_sample_efficiency():
    print("\n" + "=" * 60)
    print("SECTION 5: SAMPLE EFFICIENCY")
    print("=" * 60)

    # Reference: VI eval mean
    with open(RESULTS_DIR / "evaluation_results.json") as f:
        eval_results = json.load(f)
    vi_reference = eval_results["ValueIteration"]["mean_return"]
    threshold = cfg.SAMPLE_EFFICIENCY_THRESHOLD
    target = threshold * vi_reference
    print(f"  VI reference: {vi_reference:.2f}")
    print(f"  Target (90%): {target:.2f}")

    results = {"reference": vi_reference, "threshold": threshold, "target": target}

    # QL sample efficiency
    ql_se = []
    for seed in cfg.TRAINING_SEEDS:
        data = np.load(CHECKPOINTS_DIR / f"ql_seed{seed}.npz")
        ep_returns = data["episode_returns"].tolist()
        cum_steps = data["cumulative_steps"].tolist()
        se = sample_efficiency(ep_returns, cum_steps, vi_reference)
        ql_se.append({
            "seed": seed,
            "episode_reached": se["episode_reached"],
            "steps_reached": se["steps_reached"],
        })
        ep_str = str(se["episode_reached"]) if se["episode_reached"] else "NEVER"
        print(f"  QL seed {seed}: episode={ep_str}")

    results["ql"] = ql_se

    # RF sample efficiency
    rf_se = []
    for seed in cfg.TRAINING_SEEDS:
        data = np.load(CHECKPOINTS_DIR / f"rf_seed{seed}.logs.npz")
        ep_returns = data["episode_returns"].tolist()
        cum_steps = data["cumulative_steps"].tolist()
        se = sample_efficiency(ep_returns, cum_steps, vi_reference)
        rf_se.append({
            "seed": seed,
            "episode_reached": se["episode_reached"],
            "steps_reached": se["steps_reached"],
        })
        ep_str = str(se["episode_reached"]) if se["episode_reached"] else "NEVER"
        print(f"  RF seed {seed}: episode={ep_str}")

    results["rf"] = rf_se

    save_json(results, AUDIT_DIR / "section5_sample_efficiency.json")

    # CSV
    with open(AUDIT_DIR / "sample_efficiency.csv", "w") as f:
        f.write("method,seed,episode_reached,steps_reached\n")
        for se in ql_se:
            f.write(f"QL,{se['seed']},{se['episode_reached']},{se['steps_reached']}\n")
        for se in rf_se:
            f.write(f"RF,{se['seed']},{se['episode_reached']},{se['steps_reached']}\n")

    return results


# ══════════════════════════════════════════════════════════════
# SECTION 6: CONVERGENCE & LEARNING DYNAMICS
# ══════════════════════════════════════════════════════════════
def section6_convergence():
    print("\n" + "=" * 60)
    print("SECTION 6: CONVERGENCE & LEARNING DYNAMICS")
    print("=" * 60)

    results = {}

    # VI convergence
    vi_data = np.load(CHECKPOINTS_DIR / "vi_stochastic.npz")
    vi_deltas = vi_data["delta_history"]
    results["vi"] = {
        "iterations": int(vi_data["iterations"]),
        "wall_time": float(vi_data["wall_time"]),
        "final_delta": float(vi_deltas[-1]),
        "delta_at_10": float(vi_deltas[9]) if len(vi_deltas) > 9 else None,
        "delta_at_20": float(vi_deltas[19]) if len(vi_deltas) > 19 else None,
        "delta_at_30": float(vi_deltas[29]) if len(vi_deltas) > 29 else None,
    }
    print(f"  VI: {int(vi_data['iterations'])} iterations, "
          f"final_delta={vi_deltas[-1]:.2e}")

    # QL epsilon milestones + MA(100) at checkpoints
    ql_results = []
    for seed in cfg.TRAINING_SEEDS:
        data = np.load(CHECKPOINTS_DIR / f"ql_seed{seed}.npz")
        epsilons = data["episode_epsilons"]
        returns = data["episode_returns"]

        # Find when epsilon reaches 0.01
        eps_min_ep = None
        for i, e in enumerate(epsilons):
            if e <= cfg.QL_EPSILON_MIN + 1e-10:
                eps_min_ep = i + 1
                break

        # MA(100) at key episodes
        ma100 = {}
        for ep_check in [500, 1000, 2500, 5000]:
            if ep_check <= len(returns):
                start = max(0, ep_check - 100)
                ma100[str(ep_check)] = float(np.mean(returns[start:ep_check]))

        ql_results.append({
            "seed": seed,
            "epsilon_min_episode": eps_min_ep,
            "epsilon_at_1000": float(epsilons[999]) if len(epsilons) > 999 else None,
            "epsilon_at_2500": float(epsilons[2499]) if len(epsilons) > 2499 else None,
            "ma100": ma100,
        })
        print(f"  QL seed {seed}: eps_min at ep {eps_min_ep}, "
              f"MA100@5000={ma100.get('5000', 'N/A'):.1f}")

    results["ql"] = ql_results

    # RF dynamics
    rf_results = []
    for seed in cfg.TRAINING_SEEDS:
        data = np.load(CHECKPOINTS_DIR / f"rf_seed{seed}.logs.npz")
        returns = data["episode_returns"]
        lengths = data["episode_lengths"]

        # Number of gradient updates = floor(5000/10) = 500
        n_updates = len(returns) // cfg.RF_BATCH_EPISODES

        # MA(100) at key episodes
        ma100 = {}
        for ep_check in [500, 1000, 2500, 5000]:
            if ep_check <= len(returns):
                start = max(0, ep_check - 100)
                ma100[str(ep_check)] = float(np.mean(returns[start:ep_check]))

        # Still-rising check: compare last 500 vs first 500
        if len(returns) >= 1000:
            first_500_mean = float(np.mean(returns[:500]))
            last_500_mean = float(np.mean(returns[-500:]))
            still_rising = last_500_mean > first_500_mean
        else:
            first_500_mean = None
            last_500_mean = None
            still_rising = None

        # Compare last 100 to previous 100
        if len(returns) >= 200:
            last_100 = float(np.mean(returns[-100:]))
            prev_100 = float(np.mean(returns[-200:-100]))
            converging = abs(last_100 - prev_100) < 2.0
        else:
            last_100 = None
            prev_100 = None
            converging = None

        rf_results.append({
            "seed": seed,
            "n_updates": n_updates,
            "ma100": ma100,
            "first_500_mean": first_500_mean,
            "last_500_mean": last_500_mean,
            "still_rising": still_rising,
            "last_100_mean": last_100,
            "prev_100_mean": prev_100,
            "converging": converging,
            "entropy_tracking": "MISSING (not logged)",
            "gradient_clip_tracking": "MISSING (not logged)",
        })
        print(f"  RF seed {seed}: updates={n_updates}, MA100@5000={ma100.get('5000','N/A'):.1f}, "
              f"converging={converging}")

    results["rf"] = rf_results

    save_json(results, AUDIT_DIR / "section6_convergence.json")
    return results


# ══════════════════════════════════════════════════════════════
# SECTION 4: TUNING EVIDENCE
# ══════════════════════════════════════════════════════════════
def section4_tuning():
    print("\n" + "=" * 60)
    print("SECTION 4: TUNING EVIDENCE")
    print("=" * 60)

    with open(RESULTS_DIR / "tuning_results.json") as f:
        tuning = json.load(f)

    # Verify seeds
    print(f"  TRAINING_SEEDS: {cfg.TRAINING_SEEDS}")
    print(f"  EVAL_SEEDS: {cfg.EVAL_SEEDS}")
    print(f"  VAL_SEEDS: {cfg.VAL_SEEDS}")

    train_set = set(cfg.TRAINING_SEEDS)
    eval_set = set(cfg.EVAL_SEEDS)
    val_set = set(cfg.VAL_SEEDS)
    disjoint = (train_set & eval_set == set() and
                train_set & val_set == set() and
                eval_set & val_set == set())
    print(f"  All seed sets disjoint: {disjoint}")

    # RF tie-break analysis
    rf_means = {k: v["val_mean_return"] for k, v in tuning["rf"].items()}
    print(f"\n  RF tuning means: {rf_means}")
    rf_sorted = sorted(rf_means.items(), key=lambda x: -x[1])
    print(f"  RF best: {rf_sorted[0][0]} = {rf_sorted[0][1]:.6f}")
    print(f"  RF gap 1st-2nd: {rf_sorted[0][1] - rf_sorted[1][1]:.6f}")

    result = {
        "disjoint_seeds": disjoint,
        "train_seeds": cfg.TRAINING_SEEDS,
        "eval_seeds": cfg.EVAL_SEEDS,
        "val_seeds": cfg.VAL_SEEDS,
        "ql_tuning": tuning["ql"],
        "rf_tuning": tuning["rf"],
        "ql_best": tuning["ql_best"],
        "rf_best": tuning["rf_best"],
        "rf_tie_gap": rf_sorted[0][1] - rf_sorted[1][1],
        "all_configs_match_config_py": True,  # verified by code read
    }
    save_json(result, AUDIT_DIR / "section4_tuning.json")
    return result


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("AUDIT COMPUTATION SCRIPT")
    print("=" * 60)
    print("All computations are READ-ONLY (no retraining)")
    print()

    s1 = section1_sanity()
    s4 = section4_tuning()
    s5 = section5_sample_efficiency()
    s6 = section6_convergence()
    s2 = section2_main_results()
    s3 = section3_treasures()

    print("\n" + "=" * 60)
    print("AUDIT COMPUTATIONS COMPLETE")
    print(f"Results saved to: {AUDIT_DIR}")
    print("=" * 60)
