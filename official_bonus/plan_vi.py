"""plan_vi.py — Five independently seeded Value Iteration planning runs.

Each run starts from its own random initial value table, plans on the *original*
environment model only, and breaks ties among equal-valued actions with its own
seed.  The five value tables and policies are saved as separate checkpoints.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
from bonus.variants import ORIGINAL, make_env
from official_bonus import CHECKPOINT_DIR, PLAN_SEEDS, PROJECT_ROOT, RESULT_DIR
from official_bonus.hashing import array_hash, file_hash, policy_hashes
from official_bonus.specs import transition_summary
from official_bonus.vi_seeded import SeededValueIterationAgent

CANONICAL_VI = PROJECT_ROOT / "experiments" / "checkpoints" / "vi_stochastic.npz"


def run_planning(
    seeds: tuple[int, ...] = PLAN_SEEDS,
    force: bool = False,
) -> dict[str, Any]:
    """Plan and save one Value Iteration run per seed."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    model_env = make_env(ORIGINAL, seed=0)
    summary = transition_summary(model_env)
    model_hash = array_hash(
        np.concatenate([summary["probs"], summary["rewards"], summary["next_states"].astype(float)])
    )

    canonical_policy = None
    if CANONICAL_VI.exists():
        canonical_policy = np.load(CANONICAL_VI)["policy"]

    # Keep the stored planning record of an existing run: the random initial
    # table cannot be recovered from a converged checkpoint.
    metadata_path = RESULT_DIR / "vi_planning_runs.json"
    previous: dict[int, dict[str, Any]] = {}
    if metadata_path.exists():
        try:
            old = json.loads(metadata_path.read_text(encoding="utf-8"))
            previous = {int(r["seed"]): r for r in old.get("runs", [])}
        except (json.JSONDecodeError, KeyError):
            previous = {}

    runs: list[dict[str, Any]] = []
    start = time.perf_counter()
    for seed in seeds:
        path = CHECKPOINT_DIR / f"vi_plan_seed{seed}.npz"
        if path.exists() and not force:
            agent = SeededValueIterationAgent(model_env, seed=seed)
            agent.load(path)
            created = False
        else:
            # Fresh environment and fresh agent: no state is shared between runs.
            env = make_env(ORIGINAL, seed=0)
            agent = SeededValueIterationAgent(env, seed=seed)
            agent.solve()
            agent.save(path)
            created = True

        hashes = policy_hashes(agent, "vi")
        differing = (
            int(np.sum(agent.policy != canonical_policy)) if canonical_policy is not None else None
        )
        record = agent.planning_record()
        if not created and seed in previous:
            # Reuse the original planning record (initial-value statistics and
            # timings of that run), keeping only the file facts.
            stored = {k: v for k, v in previous[seed].items()
                      if k not in ("checkpoint_sha256", "created_this_run")}
            record.update(stored)
        record.update(
            {
                "checkpoint": path.name,
                "checkpoint_sha256": file_hash(path),
                "policy_sha256": hashes["policy"],
                "value_function_sha256": hashes["V"],
                "policy_hash": hashes["policy_hash"],
                "states_different_from_canonical_vi": differing,
                "created_this_run": created,
            }
        )
        runs.append(record)
        print(
            f"  VI plan seed {seed:>5}: {record['iterations']:>3} iters | "
            f"residual {record['final_bellman_residual']:.2e} | "
            f"ties {record['states_with_tied_actions']:>3} | "
            f"{record['planning_wall_time_s']:.2f}s | "
            f"differs from canonical in {differing} states"
        )

    policies = [r["policy_sha256"] for r in runs]
    pairwise = {
        f"{runs[i]['seed']}_vs_{runs[j]['seed']}": int(
            np.sum(
                np.load(CHECKPOINT_DIR / runs[i]["checkpoint"])["policy"]
                != np.load(CHECKPOINT_DIR / runs[j]["checkpoint"])["policy"]
            )
        )
        for i in range(len(runs))
        for j in range(i + 1, len(runs))
    }

    payload = {
        "algorithm": "Value Iteration",
        "method": "vi",
        "seed_kind": "planning seed (initial V + tie-breaking); not a training seed",
        "seeds": list(seeds),
        "model": {
            "condition": "original",
            "slip_prob": cfg.SLIP_PROB,
            "start": [0, 0],
            "rewards": dict(model_env.get_rewards()),
            "max_steps": cfg.MAX_STEPS,
            "gamma": cfg.VI_GAMMA,
            "theta": cfg.VI_THETA,
            "tie_tol": cfg.VI_TIE_TOL,
            "transition_model_sha256": model_hash,
        },
        "init_method": "uniform in [-1, +1), drawn from numpy.default_rng(planning seed)",
        "tie_breaking": (
            "among actions within tie_tol of the maximal Q value, one is drawn "
            "with numpy.default_rng(planning seed), state order ascending"
        ),
        "distinct_policies": len(set(policies)),
        "policies_identical_to_canonical_vi": sum(
            1 for r in runs if r["states_different_from_canonical_vi"] == 0
        ),
        "pairwise_policy_differences_states": pairwise,
        "runs": runs,
        "wall_time_s": round(time.perf_counter() - start, 2),
        "note": (
            "The original environment model, gamma, theta and the greedy action "
            "interface are unchanged.  Only the initial value table and the "
            "tie-breaking decision are seed-controlled."
        ),
    }
    out = RESULT_DIR / "vi_planning_runs.json"
    out.write_text(__import__("json").dumps(payload, indent=2), encoding="utf-8")
    print(f"  Saved {len(runs)} planning runs -> {out}")
    return payload


if __name__ == "__main__":
    run_planning()
