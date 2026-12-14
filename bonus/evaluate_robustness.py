"""evaluate_robustness.py — Bonus evaluation: frozen policies on held-out variants.

Protocol (identical for every method, seed and condition):

  * 5 evaluation seed blocks  [2000, 3000, 4000, 5000, 6000]
  * 100 episodes per block    -> 500 episodes per frozen policy
  * greedy action selection, 200-step episode limit
  * success = goal cell reached within the step limit
  * original checkpoints only; no training, fine-tuning or re-planning

For Value Iteration the single deterministic policy is replicated over the
five evaluation seed blocks (it has no training seed); Q-Learning and
REINFORCE contribute five independently trained policies each.

Outputs (all under experiments/results/bonus/):
  variant_config.json     variant definitions, seeds, protocol constants
  robustness_results.json per-condition / per-method / per-policy summaries
  robustness_summary.csv  flat table for spreadsheets
  robustness_raw.npz      every per-episode return, success flag and start
  failure_cases.json      concrete timed-out episodes with trajectories

Usage:
    python -m bonus.evaluate_robustness
    python -m bonus.evaluate_robustness --episodes 100 --no-failure-cases
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

import config as cfg
from bonus.variants import (
    CONDITIONS,
    METHOD_LABELS,
    METHODS,
    POLICY_SEEDS,
    config_payload,
    evaluate_frozen_policy,
    load_frozen_policy,
    save_json,
    summarize_policy_result,
    t_critical_95,
)

OUT_DIR = Path("experiments/results/bonus")
RAW_FIELDS = ("returns", "success", "steps", "treasures", "traps", "timeout")


def aggregate_method(
    spec_key: str,
    method: str,
    policy_summaries: dict[str, dict[str, Any]],
    pooled: dict[str, list[float]],
) -> dict[str, Any]:
    """Aggregate the five frozen policies of one method in one condition.

    Variability is reported two ways:
      * ``std_return`` / ``std_success`` — pooled spread across all episodes
        (environment stochasticity + policy differences),
      * ``ci95_return`` / ``std_across_blocks`` — spread of the independent
        replicate means (training seeds for QL/REINFORCE, evaluation seed
        blocks for the deterministic VI planner).
    """
    policy_means = [s["mean_return"] for s in policy_summaries.values()]
    policy_success = [s["success_rate"] for s in policy_summaries.values()]

    if len(policy_means) > 1:
        blocks = policy_means
        block_kind = "training seed"
    else:
        # VI is deterministic: use the five evaluation seed blocks as replicates.
        blocks = list(next(iter(policy_summaries.values()))["per_eval_seed_return"].values())
        block_kind = "evaluation seed block (deterministic planner)"

    blocks_arr = np.asarray(blocks, dtype=float)
    n_blocks = int(blocks_arr.size)
    std_across = float(blocks_arr.std(ddof=1)) if n_blocks > 1 else 0.0
    ci95 = float(t_critical_95(n_blocks) * std_across / np.sqrt(n_blocks)) if n_blocks > 1 else 0.0

    returns = np.asarray(pooled["returns"], dtype=float)
    success = np.asarray(pooled["success"], dtype=float)
    steps = np.asarray(pooled["steps"], dtype=float)
    treasures = np.asarray(pooled["treasures"], dtype=float)
    traps = np.asarray(pooled["traps"], dtype=float)
    timeout = np.asarray(pooled["timeout"], dtype=float)

    per_policy = {
        seed: {
            "mean_return": s["mean_return"],
            "std_return": s["std_return"],
            "success_rate": s["success_rate"],
            "mean_steps": s["mean_steps"],
            "mean_treasures": s["mean_treasures"],
            "mean_traps": s["mean_traps"],
            "timeout_fraction": s["timeout_fraction"],
            "n_episodes": s["n_episodes"],
        }
        for seed, s in policy_summaries.items()
    }

    return {
        "condition": spec_key,
        "method": method,
        "method_label": METHOD_LABELS[method],
        "n_policies": len(policy_summaries),
        "n_episodes": int(returns.size),
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "sem_return": float(returns.std(ddof=1) / np.sqrt(returns.size)) if returns.size > 1 else 0.0,
        "ci95_return": ci95,
        "std_across_blocks": std_across,
        "block_kind": block_kind,
        "block_means": [float(x) for x in blocks],
        "success_rate": float(success.mean()),
        "std_success": float(success.std()),
        "std_success_across_blocks": (
            float(np.asarray(policy_success, dtype=float).std(ddof=1))
            if len(policy_success) > 1 else 0.0
        ),
        "timeout_fraction": float(timeout.mean()),
        "mean_steps": float(steps.mean()),
        "std_steps": float(steps.std()),
        "mean_treasures": float(treasures.mean()),
        "mean_traps": float(traps.mean()),
        "per_policy": per_policy,
    }


def run(episodes: int, eval_seeds: list[int], collect_failure_cases: bool) -> dict[str, Any]:
    """Run the full condition x method x policy matrix and persist everything."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    config = config_payload(episodes_per_seed=episodes, eval_seeds=eval_seeds)
    save_json(config, OUT_DIR / "variant_config.json")
    print(f"Wrote {OUT_DIR / 'variant_config.json'}")

    results: dict[str, Any] = {"protocol": config["protocol"], "conditions": {}}
    raw_arrays: dict[str, np.ndarray] = {}
    failure_cases: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for spec_key, spec in CONDITIONS.items():
        print("\n" + "=" * 66)
        print(f"CONDITION: {spec.label}  ({spec.factor})")
        print("  " + spec.description)
        print("=" * 66)

        condition_block: dict[str, Any] = {
            "spec": spec.to_dict(),
            "methods": {},
        }

        for method in METHODS:
            seeds = POLICY_SEEDS[method]
            policy_summaries: dict[str, dict[str, Any]] = {}
            pooled: dict[str, list[float]] = {f: [] for f in RAW_FIELDS}

            for seed in seeds:
                agent = load_frozen_policy(method, seed)
                # Collect failure trajectories for the timed-out condition only
                # where they are informative (variant 1 and variant 2 stress
                # generalisation and stochasticity); the third variant is a
                # reward change and is analysed arithmetically instead.
                n_failures = 0
                if collect_failure_cases and spec_key in ("variant1_start", "variant2_transition"):
                    n_failures = 2

                result = evaluate_frozen_policy(
                    agent,
                    method,
                    spec,
                    eval_seeds=eval_seeds,
                    episodes_per_seed=episodes,
                    collect_failures=n_failures,
                    policy_seed=seed,
                )
                summary = summarize_policy_result(result)
                policy_summaries[str(seed)] = summary
                failure_cases.extend(result.get("failure_cases", []))

                for field in RAW_FIELDS:
                    pooled[field].extend(result[field])

                prefix = f"{spec_key}__{method}__s{seed}"
                raw_arrays[f"{prefix}__returns"] = np.asarray(result["returns"], dtype=np.float64)
                raw_arrays[f"{prefix}__success"] = np.asarray(result["success"], dtype=np.int8)
                raw_arrays[f"{prefix}__steps"] = np.asarray(result["steps"], dtype=np.int32)
                raw_arrays[f"{prefix}__treasures"] = np.asarray(result["treasures"], dtype=np.int16)
                raw_arrays[f"{prefix}__traps"] = np.asarray(result["traps"], dtype=np.int16)
                raw_arrays[f"{prefix}__timeout"] = np.asarray(result["timeout"], dtype=np.int8)
                raw_arrays[f"{prefix}__start_pos"] = np.asarray(result["start_positions"], dtype=np.int16)

                print(
                    f"  {METHOD_LABELS[method]:15s} policy {seed:>5}: "
                    f"return {summary['mean_return']:8.2f} +- {summary['std_return']:5.2f} | "
                    f"success {summary['success_rate']:6.1%} | "
                    f"steps {summary['mean_steps']:6.1f} | "
                    f"treasures {summary['mean_treasures']:.2f} | "
                    f"traps {summary['mean_traps']:.2f}"
                )

                rows.append(
                    {
                        "condition": spec_key,
                        "method": method,
                        "policy_seed": seed,
                        "n_episodes": summary["n_episodes"],
                        "mean_return": round(summary["mean_return"], 4),
                        "std_return": round(summary["std_return"], 4),
                        "success_rate": round(summary["success_rate"], 4),
                        "mean_steps": round(summary["mean_steps"], 3),
                        "mean_treasures": round(summary["mean_treasures"], 4),
                        "mean_traps": round(summary["mean_traps"], 4),
                        "timeout_fraction": round(summary["timeout_fraction"], 4),
                    }
                )

            aggregate = aggregate_method(spec_key, method, policy_summaries, pooled)
            condition_block["methods"][method] = aggregate
            print(
                f"  -> {METHOD_LABELS[method]:15s} aggregate: "
                f"{aggregate['mean_return']:.2f} +/- {aggregate['ci95_return']:.2f} (95% CI) | "
                f"success {aggregate['success_rate']:.1%}"
            )

        results["conditions"][spec_key] = condition_block

    # ── Deltas against the original-environment baseline ──
    baseline = results["conditions"]["original"]["methods"]
    for spec_key, block in results["conditions"].items():
        if spec_key == "original":
            continue
        for method, agg in block["methods"].items():
            base = baseline[method]
            agg["delta_return"] = agg["mean_return"] - base["mean_return"]
            agg["delta_return_pct"] = (
                100.0 * agg["delta_return"] / base["mean_return"]
                if base["mean_return"] != 0 else float("nan")
            )
            agg["delta_success_pp"] = 100.0 * (agg["success_rate"] - base["success_rate"])
            agg["relative_return"] = (
                agg["mean_return"] / base["mean_return"]
                if base["mean_return"] != 0 else float("nan")
            )

    # ── Rankings per condition (mean return, then success) ──
    for spec_key, block in results["conditions"].items():
        ranking = sorted(
            block["methods"].values(),
            key=lambda m: (m["mean_return"], m["success_rate"]),
            reverse=True,
        )
        for position, agg in enumerate(ranking, start=1):
            agg["rank_return"] = position
        results["conditions"][spec_key]["ranking"] = [m["method"] for m in ranking]

    results["wall_time_s"] = round(time.perf_counter() - start_time, 2)
    results["raw_arrays_file"] = "robustness_raw.npz"
    results["failure_cases_file"] = "failure_cases.json"

    save_json(results, OUT_DIR / "robustness_results.json")
    save_json(failure_cases, OUT_DIR / "failure_cases.json")
    np.savez_compressed(OUT_DIR / "robustness_raw.npz", **raw_arrays)

    with open(OUT_DIR / "robustness_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 66)
    print("RANKINGS BY MEAN RETURN")
    for spec_key, block in results["conditions"].items():
        print(f"  {CONDITIONS[spec_key].label:18s}: " + " > ".join(block["ranking"]))
    print("=" * 66)
    print(f"Saved: {OUT_DIR / 'robustness_results.json'}")
    print(f"Saved: {OUT_DIR / 'robustness_raw.npz'}")
    print(f"Saved: {OUT_DIR / 'robustness_summary.csv'}")
    print(f"Saved: {OUT_DIR / 'failure_cases.json'} ({len(failure_cases)} cases)")
    print(f"Total time: {results['wall_time_s']:.1f}s")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Bonus: robustness under unseen environments")
    parser.add_argument("--episodes", type=int, default=cfg.EVAL_EPISODES,
                        help="Episodes per evaluation seed block (default: 100)")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=cfg.EVAL_SEEDS,
                        help="Evaluation seed blocks (default: 2000 3000 4000 5000 6000)")
    parser.add_argument("--no-failure-cases", action="store_true",
                        help="Skip collecting timed-out episode trajectories")
    args = parser.parse_args()

    run(
        episodes=args.episodes,
        eval_seeds=[int(s) for s in args.eval_seeds],
        collect_failure_cases=not args.no_failure_cases,
    )


if __name__ == "__main__":
    main()
