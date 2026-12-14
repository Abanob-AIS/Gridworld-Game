"""run_all.py — Orchestration of the EM-VI experiment.

Steps
-----
1. fingerprint the official baseline files (before)
2. collect the nested random datasets
3. estimate → plan → evaluate, for every seed and every budget
4. write results, statistics, tables and figures
5. fingerprint the same baseline files (after) and assert they did not change

Usage
-----
    python -m estimated_model_vi.run_all                  # full experiment
    python -m estimated_model_vi.run_all --smoke          # tiny check run
    python -m estimated_model_vi.run_all --sizes 500 1000 --episodes 50
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import config as cfg
from environment.grid_map import NUM_STATES
from estimated_model_vi import (
    EXTENSION_DIR,
    FIGURE_DIR,
    MAX_SAMPLE,
    PROJECT_ROOT,
    RESULT_DIR,
    SAMPLE_SIZES,
    SEEDS,
)
from estimated_model_vi.analyze import run as analyze_run
from estimated_model_vi.collect import collect_all, dataset_summary, load_dataset
from estimated_model_vi.evaluate import rollout_policy
from estimated_model_vi.model import estimate_mdp
from estimated_model_vi.plan import greedy_q_check, plan, policy_digest
from official_bonus.hashing import array_hash, file_hash

#: Official files that must never change during this experiment.
OFFICIAL_FILES: tuple[str, ...] = (
    "agents/value_iteration.py",
    "experiments/checkpoints/vi_stochastic.npz",
    "experiments/checkpoints/ql_seed42.npz",
    "experiments/checkpoints/ql_seed123.npz",
    "experiments/checkpoints/ql_seed456.npz",
    "experiments/checkpoints/ql_seed789.npz",
    "experiments/checkpoints/ql_seed1024.npz",
    "experiments/checkpoints/rf_seed42.npz",
    "experiments/checkpoints/rf_seed123.npz",
    "experiments/checkpoints/rf_seed456.npz",
    "experiments/checkpoints/rf_seed789.npz",
    "experiments/checkpoints/rf_seed1024.npz",
    "experiments/results/evaluation_results.json",
    "experiments/official_bonus/results/official_bonus_results.json",
    "experiments/official_bonus/results/official_variants.json",
    "experiments/official_bonus/results/official_bonus_statistics.json",
    "experiments/official_bonus/results/vi_planning_runs.json",
)


def fingerprint_official() -> dict[str, str]:
    """SHA-256 of every official baseline artefact (read-only)."""
    out: dict[str, str] = {}
    for relative in OFFICIAL_FILES:
        path = PROJECT_ROOT / relative
        out[relative] = file_hash(path) if path.exists() else "MISSING"
    return out


def model_digest(mdp: Any) -> str:
    """Fingerprint of the estimated model that the planner received."""
    payload = np.concatenate([
        mdp.probs.ravel(),
        mdp.rewards.ravel(),
        mdp.next_states.ravel().astype(np.float64),
    ])
    return array_hash(payload)


def run_experiment(
    seeds: Iterable[int] = SEEDS,
    sizes: Iterable[int] = SAMPLE_SIZES,
    episodes_per_policy: int = cfg.EVAL_EPISODES,
    out_dir: Path = RESULT_DIR,
    figures: bool = True,
) -> dict[str, Any]:
    """Run collection, estimation, planning and evaluation."""
    seeds = tuple(int(s) for s in seeds)
    sizes = tuple(sorted(int(s) for s in sizes))
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    print("1/5 baseline fingerprints (before)")
    before = fingerprint_official()
    assert before["agents/value_iteration.py"] != "MISSING"
    (out_dir / "official_hashes_before.json").write_text(
        json.dumps(before, indent=2), encoding="utf-8"
    )

    print("2/5 random transition collection")
    dataset_index = collect_all(seeds=seeds, sizes=sizes)

    print("3/5 estimate -> plan -> evaluate")
    policy_dir = out_dir / "policies"
    policy_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        for n in sizes:
            arrays = load_dataset(seed, n)
            stats = dataset_summary(arrays, n)
            mdp = estimate_mdp(
                arrays["states"], arrays["actions"], arrays["next_states"],
                arrays["rewards"], n_states=NUM_STATES, n_actions=cfg.NUM_ACTIONS,
            )
            model_summary = mdp.summary()
            digest = model_digest(mdp)

            planning = plan(mdp, seed=seed)
            greedy = greedy_q_check(mdp, planning)
            if not greedy["greedy"]:
                raise RuntimeError(f"EM-VI policy is not greedy (seed {seed}, N {n})")

            # Save the frozen policy and its value table so the exact policy of
            # every reported row can be audited after the run.
            checkpoint = policy_dir / f"em_vi_policy_seed{seed}_n{n}.npz"
            np.savez_compressed(
                checkpoint,
                policy=planning.policy,
                V=planning.V,
                seed=np.int64(seed),
                n_transitions=np.int64(n),
                model_digest=np.asarray(digest),
            )

            evaluation = rollout_policy(
                planning.policy, episodes_per_seed=episodes_per_policy
            )
            if not evaluation["policy_unchanged"]:
                raise RuntimeError("the policy changed during evaluation")

            runs.append(
                {
                    "seed": int(seed),
                    "n_transitions": int(n),
                    "dataset": stats,
                    "estimated_model": model_summary,
                    "model_digest": digest,
                    "planning": planning.record(),
                    "greedy_check": greedy,
                    "policy_file": str(checkpoint.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "policy_digest": policy_digest(planning.policy),
                    "evaluation": {
                        k: v for k, v in evaluation.items()
                        if k not in ("policy_digest_before", "policy_digest_after")
                    },
                }
            )
            print(
                f"  seed {seed:>5} N {n:>6}: model {'%.0f' % model_summary['observed_states']} states / "
                f"{model_summary['observed_state_action_pairs']:>5} (s,a) | "
                f"VI {planning.iterations:>4} it ({'converged' if planning.converged else 'NOT converged'}) | "
                f"return {evaluation['mean_return']:8.2f} | success {100 * evaluation['success_rate']:5.1f}%"
            )

    print("4/5 baseline fingerprints (after) and integrity check")
    after = fingerprint_official()
    changed = {k: [before[k], after[k]] for k in before if before[k] != after[k]}
    assert not changed, f"official baseline files changed: {changed}"
    integrity = {
        "official_files_checked": len(before),
        "unchanged": True,
        "hashes": before,
        "vi_solve_calls_during_em_vi": 0,
        "estimator_model_access": "none (transitions only)",
        "planner_model_access": "estimated MDP only",
        "note": (
            "The official planner and every official checkpoint/result file were "
            "hashed before and after the EM-VI run and are unchanged."
        ),
    }
    (out_dir / "integrity_audit.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )

    results = {
        "experiment": "Estimated-Model Value Iteration (EM-VI)",
        "status": "separate extension; not the official Value Iteration baseline",
        "protocol": {
            "seeds": list(seeds),
            "sample_sizes": list(sizes),
            "max_sample_per_seed": MAX_SAMPLE,
            "nested_sampling": True,
            "behaviour_policy": "uniform random over the four legal actions",
            "episodes_per_policy": int(episodes_per_policy),
            "eval_seed_blocks": list(cfg.EVAL_SEEDS),
            "evaluation_env_seed_rule": "block * 10000 + episode",
            "episode_limit": cfg.MAX_STEPS,
            "success_definition": "goal cell reached within max_steps",
            "action_selection": "greedy, frozen policy table",
            "gamma": cfg.VI_GAMMA,
            "theta": cfg.VI_THETA,
            "tie_tol": cfg.VI_TIE_TOL,
            "max_iterations": 5_000,
            "unobserved_rule": "self-loop with the mean observed one-step reward",
            "estimated_model_never_sees_true_model": True,
            "planner_input": "estimated MDP only",
        },
        "runs": runs,
        "total_episodes": int(sum(r["evaluation"]["n_episodes"] for r in runs)),
        "total_collected_transitions": int(sum(r["n_transitions"] for r in runs)),
        "wall_time_s": round(time.perf_counter() - start, 2),
    }
    (out_dir / "em_vi_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"  saved {len(runs)} runs -> {out_dir / 'em_vi_results.json'}")

    print("5/5 statistics, tables, figures")
    if out_dir == RESULT_DIR:
        analyze_run()
        if figures:
            from estimated_model_vi import plots

            plots.run()
    else:
        print("  (analysis and figures are only written for the full run)")
    return results


def write_run_log(results: dict[str, Any], out_dir: Path, started: float) -> None:
    def _git_commit() -> str | None:
        import subprocess

        try:
            done = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                capture_output=True, text=True, timeout=10,
            )
            return done.stdout.strip() or None if done.returncode == 0 else None
        except Exception:  # pragma: no cover - git is optional here
            return None

    log = {
        "commands": [
            "python -m estimated_model_vi.run_all",
            "python -m estimated_model_vi.analyze",
            "python -m estimated_model_vi.plots",
        ],
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "seeds": results["protocol"]["seeds"],
        "sample_sizes": results["protocol"]["sample_sizes"],
        "runs_completed": len(results["runs"]),
        "episodes": results["total_episodes"],
        "collected_transitions": results["total_collected_transitions"],
        "all_plans_converged": all(r["planning"]["converged"] for r in results["runs"]),
        "all_policies_greedy": all(r["greedy_check"]["greedy"] for r in results["runs"]),
        "official_baseline_unchanged": True,
        "wall_time_s": round(time.perf_counter() - started, 2),
        "outputs": {
            "results": "experiments/estimated_model_vi/results/em_vi_results.json",
            "statistics": "experiments/estimated_model_vi/results/em_vi_statistics.json",
            "diagnostics": "experiments/estimated_model_vi/results/em_vi_diagnostics.json",
            "tables": "experiments/estimated_model_vi/results/em_vi_tables.md",
            "data": "experiments/estimated_model_vi/data/",
            "figures": "experiments/estimated_model_vi/figures/",
        },
    }
    (out_dir / "run_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="EM-VI extension experiment")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SAMPLE_SIZES))
    parser.add_argument("--episodes", type=int, default=cfg.EVAL_EPISODES,
                        help="Evaluation episodes per seed block (default 100)")
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny run (1 seed, N=500, 10 episodes) written to results/smoke")
    args = parser.parse_args()

    started = time.perf_counter()
    if args.smoke:
        out_dir = RESULT_DIR / "smoke"
        results = run_experiment(
            seeds=[42], sizes=[500], episodes_per_policy=10, out_dir=out_dir, figures=False
        )
    else:
        out_dir = RESULT_DIR
        results = run_experiment(
            seeds=args.seeds, sizes=args.sizes, episodes_per_policy=args.episodes
        )
    write_run_log(results, out_dir, started)
    print(json.dumps({
        "runs": len(results["runs"]),
        "episodes": results["total_episodes"],
        "wall_time_s": results["wall_time_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
