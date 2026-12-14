"""evaluate.py — Official bonus evaluation of frozen policies.

Protocol (identical for every method, seed and condition):

  * conditions: original, V1 (start), V2 (dynamics), V3b (treasure reward)
  * 5 evaluation seed blocks x 100 episodes = 500 episodes per frozen policy
  * greedy actions, 200-step limit, success = goal reached
  * the same stored policy is used in every condition; policies are hashed
    before and after each condition and a mismatch stops the run
  * the original environment is never replaced by a variant for training,
    tuning or planning
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
from bonus.variants import ORIGINAL, make_env
from official_bonus import (
    CHECKPOINT_DIR,
    PLAN_SEEDS,
    PROJECT_ROOT,
    REUSED_SEEDS,
    RESULT_DIR,
)
from official_bonus.hashing import file_hash, policy_hashes
from official_bonus.specs import (
    OFFICIAL_CONDITIONS,
    OFFICIAL_VARIANTS,
    spec,
    verify_original_environment,
    verify_single_factor,
)
from official_bonus.vi_seeded import SeededValueIterationAgent
from agents.q_learning import QLearningAgent
from agents.reinforce_agent import ReinforceAgent

BASELINE_CKPT = PROJECT_ROOT / "experiments" / "checkpoints"
RAW_FILE = "official_bonus_raw.npz"


# ══════════════════════════════════════════════════════════════
# Policy loading
# ══════════════════════════════════════════════════════════════

def checkpoint_path(method: str, seed: int) -> Path:
    """Checkpoint used for one frozen policy."""
    if method == "vi":
        return CHECKPOINT_DIR / f"vi_plan_seed{seed}.npz"
    if method == "ql":
        return BASELINE_CKPT / f"ql_seed{seed}.npz"
    if method == "rf":
        return BASELINE_CKPT / f"rf_seed{seed}.npz"
    raise ValueError(method)


def load_policy(method: str, seed: int) -> Any:
    """Load a trained/planned policy.  No training or planning happens here."""
    path = checkpoint_path(method, seed)
    if not path.exists():
        raise FileNotFoundError(path)
    if method == "vi":
        agent = SeededValueIterationAgent(make_env(ORIGINAL, seed=0), seed=seed)
        agent.load(path)
        return agent
    if method == "ql":
        agent = QLearningAgent(seed=seed)
        agent.load(path)
        return agent
    agent = ReinforceAgent(seed=seed)
    agent.load(path.with_suffix(""))
    return agent


def policy_seeds(method: str) -> tuple[int, ...]:
    return PLAN_SEEDS if method == "vi" else REUSED_SEEDS


def _greedy(agent: Any, method: str, state: int, env: Any) -> int:
    if method == "rf":
        return int(agent.select_action(state, greedy=True, env=env))
    return int(agent.select_action(state, greedy=True))


# ══════════════════════════════════════════════════════════════
# One frozen policy in one condition
# ══════════════════════════════════════════════════════════════

def rollout_policy(
    agent: Any,
    method: str,
    condition: str,
    eval_seeds: list[int],
    episodes_per_seed: int,
    failure_budget: int = 0,
) -> dict[str, Any]:
    """Evaluate one frozen policy in one condition, episode by episode."""
    env_spec = spec(condition)
    data: dict[str, list[Any]] = {
        "returns": [],
        "success": [],
        "steps": [],
        "treasures": [],
        "traps": [],
        "timeout": [],
        "eval_seed": [],
        "episode": [],
        "start_r": [],
        "start_c": [],
        "reason": [],
    }
    failures: list[dict[str, Any]] = []

    for block in eval_seeds:
        for episode in range(episodes_per_seed):
            env_seed = block * 10000 + episode
            env = make_env(env_spec, seed=env_seed)
            state = env.reset()
            start = env.get_agent_pos()
            actions: list[int] = []
            path: list[tuple[int, int]] = [start]
            visit_counts: dict[tuple[int, int], int] = {start: 1}
            ep_return = 0.0
            ep_treasures = 0
            ep_traps = 0
            done = False
            info: dict[str, Any] = {"goal_reached": False, "truncated": False}

            while not done:
                action = _greedy(agent, method, state, env)
                actions.append(action)
                state, reward, done, info = env.step(action)
                ep_return += float(reward)
                ep_treasures += int(bool(info.get("treasure_collected")))
                ep_traps += int(bool(info.get("trap_hit")))
                pos = env.get_agent_pos()
                path.append(pos)
                visit_counts[pos] = visit_counts.get(pos, 0) + 1

            succeeds = bool(info.get("goal_reached"))
            steps = len(actions)
            data["returns"].append(ep_return)
            data["success"].append(succeeds)
            data["steps"].append(steps)
            data["treasures"].append(ep_treasures)
            data["traps"].append(ep_traps)
            data["timeout"].append(not succeeds)
            data["eval_seed"].append(block)
            data["episode"].append(episode)
            data["start_r"].append(int(start[0]))
            data["start_c"].append(int(start[1]))
            data["reason"].append("goal_reached" if succeeds else "timeout_200_steps")

            if not succeeds and len(failures) < failure_budget:
                revisited = max(visit_counts.values())
                loop_cell = max(visit_counts, key=visit_counts.get)
                failures.append(
                    {
                        "algorithm": method,
                        "condition": condition,
                        "eval_seed_block": block,
                        "episode_in_block": episode,
                        "environment_seed": env_seed,
                        "start_position": list(start),
                        "final_position": list(path[-1]),
                        "steps": steps,
                        "return": round(ep_return, 4),
                        "treasures_collected": ep_treasures,
                        "traps_hit": ep_traps,
                        "distinct_cells_visited": len(visit_counts),
                        "most_visited_cell": list(loop_cell),
                        "visits_to_most_visited_cell": int(revisited),
                        "no_movement_steps": _wrong_action_steps(path, cfg.ACTION_DELTAS),
                        "actions": actions,
                        "path": [list(p) for p in path],
                        "reason": "policy did not reach the goal within 200 steps",
                    }
                )
    return {"data": data, "failures": failures}


def _wrong_action_steps(path: list[tuple[int, int]], deltas: list[tuple[int, int]]) -> int:
    """Steps that did not move the agent (a slip or a wall bump)."""
    return sum(1 for a, b in zip(path, path[1:]) if a == b)


# ══════════════════════════════════════════════════════════════
# Aggregation
# ══════════════════════════════════════════════════════════════

def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


_T_CRIT: dict[int, float] = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def aggregate(condition: str, method: str, per_seed: dict[str, dict[str, list[Any]]]) -> dict[str, Any]:
    """Statistics for one method in one condition.

    Two scales are kept apart:
      * between-policy variability (training/planning seeds are the unit),
      * within-policy variability (episodes of one frozen policy).
    """
    returns = np.concatenate([np.asarray(per_seed[s]["returns"], dtype=float) for s in per_seed])
    success = np.concatenate([np.asarray(per_seed[s]["success"], dtype=float) for s in per_seed])
    steps = np.concatenate([np.asarray(per_seed[s]["steps"], dtype=float) for s in per_seed])

    policy_means = {s: float(np.mean(per_seed[s]["returns"])) for s in per_seed}
    policy_success = {s: float(np.mean(per_seed[s]["success"])) for s in per_seed}
    policy_sd = {s: float(np.std(per_seed[s]["returns"], ddof=1)) for s in per_seed}
    means = np.array([policy_means[s] for s in per_seed], dtype=float)
    successes = np.array([policy_success[s] for s in per_seed], dtype=float)

    n_policies = len(per_seed)
    n_episodes = int(returns.size)
    between_sd = float(means.std(ddof=1)) if n_policies > 1 else 0.0
    between_success_sd = float(successes.std(ddof=1)) if n_policies > 1 else 0.0
    ci95 = float(_T_CRIT.get(n_policies - 1, 1.96) * between_sd / np.sqrt(n_policies)) if n_policies > 1 else 0.0
    ci95_success = (
        float(_T_CRIT.get(n_policies - 1, 1.96) * between_success_sd / np.sqrt(n_policies))
        if n_policies > 1 else 0.0
    )
    successes_total = int(success.sum())

    return {
        "condition": condition,
        "method": method,
        "n_policies": n_policies,
        "episodes_per_policy": n_episodes // max(n_policies, 1),
        "n_episodes": n_episodes,
        "mean_return": float(returns.mean()),
        "sd_return_episodes": float(returns.std(ddof=1)),
        "success_rate": float(success.mean()),
        "success_rate_wilson95": list(_wilson(successes_total, n_episodes)),
        "mean_steps": float(steps.mean()),
        "between_policy": {
            "unit": "training seed" if method != "vi" else "planning seed",
            "mean_return": float(means.mean()),
            "sd_return": between_sd,
            "ci95_return": ci95,
            "min_policy_mean": float(means.min()),
            "max_policy_mean": float(means.max()),
            "mean_success": float(successes.mean()),
            "sd_success": between_success_sd,
            "ci95_success": ci95_success,
        },
        "within_policy": {
            "mean_episode_sd": float(np.mean(list(policy_sd.values()))),
            "min_episode_sd": float(np.min(list(policy_sd.values()))),
            "max_episode_sd": float(np.max(list(policy_sd.values()))),
            "note": "standard deviation of episode returns inside one frozen policy",
        },
        "policy_means": policy_means,
        "policy_success": policy_success,
        "policy_episode_sd": policy_sd,
    }


# ══════════════════════════════════════════════════════════════
# Main evaluation
# ══════════════════════════════════════════════════════════════

def run_evaluation(
    episodes_per_seed: int = cfg.EVAL_EPISODES,
    eval_seeds: list[int] | None = None,
) -> dict[str, Any]:
    eval_seeds = list(cfg.EVAL_SEEDS if eval_seeds is None else eval_seeds)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    variant_check = verify_single_factor()
    original_check = verify_original_environment()

    methods = ("vi", "ql", "rf")
    agents = {(m, s): load_policy(m, s) for m in methods for s in policy_seeds(m)}

    freeze_before = {
        f"{m}_s{s}": {
            "checkpoint": str(checkpoint_path(m, s).relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "checkpoint_sha256": file_hash(checkpoint_path(m, s)),
            "hashes": policy_hashes(agents[(m, s)], m),
            "iterations": int(getattr(agents[(m, s)], "iterations", 0)),
        }
        for m in methods for s in policy_seeds(m)
    }

    # Count VI solve() calls during evaluation; the count must stay zero.
    planning_calls = {"count": 0}
    original_solve = SeededValueIterationAgent.solve

    def counted_solve(self, *args, **kwargs):  # noqa: ANN001
        planning_calls["count"] += 1
        return original_solve(self, *args, **kwargs)

    SeededValueIterationAgent.solve = counted_solve

    results: dict[str, Any] = {"conditions": {}}
    raw: dict[str, np.ndarray] = {}
    failures: list[dict[str, Any]] = []
    counts: dict[str, dict[str, dict[str, int]]] = {}
    try:
        for condition in OFFICIAL_CONDITIONS:
            print(f"\nCONDITION {condition}: {spec(condition).description}")
            block: dict[str, Any] = {"spec": spec(condition).to_dict(), "methods": {}}
            counts[condition] = {}

            for method in methods:
                per_seed: dict[str, dict[str, list[Any]]] = {}
                counts[condition][method] = {}
                for seed in policy_seeds(method):
                    agent = agents[(method, seed)]
                    budget = 2 if condition in OFFICIAL_VARIANTS else 0
                    out = rollout_policy(
                        agent, method, condition, eval_seeds, episodes_per_seed,
                        failure_budget=budget,
                    )
                    per_seed[str(seed)] = out["data"]
                    failures.extend(
                        {**case, "algorithm": method, "policy_seed": seed}
                        for case in out["failures"]
                    )
                    counts[condition][method][str(seed)] = len(out["data"]["returns"])

                    prefix = f"{condition}__{method}__s{seed}"
                    for field, values in out["data"].items():
                        if field == "reason":
                            raw[f"{prefix}__{field}"] = np.asarray(
                                [1 if v == "goal_reached" else 0 for v in values], dtype=np.int8
                            )
                        else:
                            raw[f"{prefix}__{field}"] = np.asarray(values)

                    # Freeze check: the policy and its file must be unchanged.
                    after = policy_hashes(agent, method)
                    if after["policy_hash"] != freeze_before[f"{method}_s{seed}"]["hashes"]["policy_hash"]:
                        raise RuntimeError(
                            f"FROZEN POLICY CHANGED: {method} seed {seed} in {condition}"
                        )
                    if file_hash(checkpoint_path(method, seed)) != freeze_before[f"{method}_s{seed}"]["checkpoint_sha256"]:
                        raise RuntimeError(
                            f"CHECKPOINT FILE CHANGED: {method} seed {seed} in {condition}"
                        )

                    print(
                        f"  {method} seed {seed:>5}: {np.mean(out['data']['returns']):8.2f} "
                        f"| success {np.mean(out['data']['success']):6.1%}"
                    )

                summary = aggregate(condition, method, per_seed)
                block["methods"][method] = summary
                print(
                    f"  -> {method} aggregate {summary['mean_return']:.2f} "
                    f"(between-seed SD {summary['between_policy']['sd_return']:.2f}) "
                    f"| success {summary['success_rate']:.1%}"
                )

            results["conditions"][condition] = block
    finally:
        SeededVI = SeededValueIterationAgent
        SeededVI.solve = original_solve  # restore the class

    # Deltas against the original condition.
    baseline = results["conditions"]["original"]["methods"]
    for condition in OFFICIAL_VARIANTS:
        for method in methods:
            agg = results["conditions"][condition]["methods"][method]
            base = baseline[method]
            agg["delta_return"] = agg["mean_return"] - base["mean_return"]
            agg["delta_return_pct"] = (
                100.0 * agg["delta_return"] / base["mean_return"]
                if base["mean_return"] != 0 else None
            )
            agg["delta_success_pp"] = 100.0 * (agg["success_rate"] - base["success_rate"])

    freeze_after = {
        f"{m}_s{s}": {
            "hashes": policy_hashes(agents[(m, s)], m),
            "checkpoint_sha256": file_hash(checkpoint_path(m, s)),
            "iterations": int(getattr(agents[(m, s)], "iterations", 0)),
        }
        for m in methods for s in policy_seeds(m)
    }
    unchanged = all(
        freeze_after[k]["hashes"]["policy_hash"]
        == freeze_before[k]["hashes"]["policy_hash"]
        and freeze_after[k]["checkpoint_sha256"] == freeze_before[k]["checkpoint_sha256"]
        for k in freeze_before
    )
    assert unchanged, "A frozen policy or checkpoint changed during evaluation"

    vi_iterations_changed = {
        f"vi_s{s}": freeze_after[f"vi_s{s}"]["iterations"]
        != freeze_before[f"vi_s{s}"]["iterations"]
        for s in policy_seeds("vi")
    }
    assert not any(vi_iterations_changed.values())

    results.update(
        {
            "protocol": {
                "conditions": list(OFFICIAL_CONDITIONS),
                "official_variants": list(OFFICIAL_VARIANTS),
                "eval_seed_blocks": eval_seeds,
                "episodes_per_block": episodes_per_seed,
                "episodes_per_policy_per_condition": episodes_per_seed * len(eval_seeds),
                "episode_limit": cfg.MAX_STEPS,
                "success_definition": "goal cell reached within max_steps",
                "action_selection": "greedy, frozen policy",
                "evaluation_env_seed_rule": "block * 10000 + episode",
                "policies_per_method": {m: list(policy_seeds(m)) for m in methods},
                "training_environment_used_for_all_runs": original_check,
            },
            "variant_verification": variant_check,
            "episode_counts": counts,
            "total_episodes": int(sum(v for cond in counts.values() for m in cond.values() for v in m.values())),
            "failure_cases": failures,
            "freeze": {
                "verified": unchanged,
                "before": freeze_before,
                "after": freeze_after,
                "vi_solve_calls_during_evaluation": planning_calls["count"],
                "vi_planning_recomputed": planning_calls["count"] > 0,
                "vi_iterations_changed": vi_iterations_changed,
                "note": "sha256 of the policy arrays and of the checkpoint file, "
                        "checked before and after every condition",
            },
            "raw_file": RAW_FILE,
            "wall_time_s": round(time.perf_counter() - start, 2),
        }
    )
    assert results["freeze"]["vi_solve_calls_during_evaluation"] == 0

    (RESULT_DIR / "official_bonus_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    np.savez_compressed(RESULT_DIR / RAW_FILE, **raw)
    print(
        f"\nSaved results, raw episodes ({results['total_episodes']} episodes) and "
        f"{len(failures)} failure cases in {RESULT_DIR}"
    )
    return results


if __name__ == "__main__":
    run_evaluation()
