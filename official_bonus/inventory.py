"""inventory.py — What already exists, and what is missing, per algorithm.

The inventory is built from the stored training summaries and the checkpoint
files.  A run counts as an independent training run only when it has its own
seed, its own checkpoint and its own training summary.  Evaluation blocks are
never counted as runs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
from official_bonus import CHECKPOINT_DIR, PLAN_SEEDS, PROJECT_ROOT, REUSED_SEEDS, RESULT_DIR
from official_bonus.hashing import file_hash, policy_hashes
from official_bonus.specs import verify_original_environment
from official_bonus.vi_seeded import SeededValueIterationAgent
from bonus.variants import ORIGINAL, make_env

SUMMARY_PATH = PROJECT_ROOT / "experiments" / "results" / "training_summaries.json"
BASELINE_CKPT = PROJECT_ROOT / "experiments" / "checkpoints"


def _training_environment() -> dict[str, Any]:
    """The single environment every run was trained/planned on."""
    return {
        "condition": "original",
        "grid": "10x10 fixed map (16 walls, 5 treasures, 2 traps)",
        "slip_prob": cfg.SLIP_PROB,
        "start": [0, 0],
        "rewards": verify_original_environment()["rewards"],
        "max_steps": cfg.MAX_STEPS,
        "gamma": cfg.GAMMA,
    }


def _ql_runs() -> list[dict[str, Any]]:
    summaries = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    rows = []
    for item in summaries["ql"]:
        seed = int(item["seed"])
        path = BASELINE_CKPT / f"ql_seed{seed}.npz"
        agent_path = path
        Q = np.load(path)["Q"]
        rows.append(
            {
                "method": "ql",
                "label": "Q-Learning",
                "run_id": f"ql_seed{seed}",
                "seed": seed,
                "seed_kind": "training seed",
                "training_environment": _training_environment(),
                "hyperparameters": {
                    "alpha": item["alpha"],
                    "gamma": item["gamma"],
                    "epsilon_start": cfg.QL_EPSILON_START,
                    "epsilon_min": cfg.QL_EPSILON_MIN,
                    "epsilon_decay": item["epsilon_decay"],
                    "num_episodes": item["num_episodes"],
                },
                "episodes_trained": int(item["num_episodes"]),
                "final_epsilon": item["final_epsilon"],
                "convergence_status": (
                    "completed: full episode budget; epsilon reached minimum"
                    if int(item["num_episodes"]) == cfg.QL_NUM_EPISODES
                    and item["final_epsilon"] <= cfg.QL_EPSILON_MIN + 1e-12
                    else "incomplete"
                ),
                "training_wall_time_s": item["wall_time_s"],
                "mean_return_last100_training_episodes": item["mean_return_last100"],
                "checkpoint_path": str(agent_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "checkpoint_sha256": file_hash(agent_path),
                "policy_value_hash": policy_hashes(type("_A", (), {"Q": Q})(), "ql"),
                "origin": "reused from the original baseline experiment",
            }
        )
    return rows


def _rf_runs() -> list[dict[str, Any]]:
    from agents.reinforce_agent import ReinforceAgent

    summaries = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    rows = []
    for item in summaries["rf"]:
        seed = int(item["seed"])
        agent = ReinforceAgent(seed=seed)
        agent.load(BASELINE_CKPT / f"rf_seed{seed}")
        path = BASELINE_CKPT / f"rf_seed{seed}.npz"
        rows.append(
            {
                "method": "rf",
                "label": "REINFORCE",
                "run_id": f"rf_seed{seed}",
                "seed": seed,
                "seed_kind": "training seed",
                "training_environment": _training_environment(),
                "hyperparameters": {
                    "encoding": item["encoding"],
                    "input_dim": cfg.RF_INPUT_DIM_ONEHOT,
                    "hidden_size": cfg.RF_HIDDEN_SIZE,
                    "lr": item["lr"],
                    "gamma": item["gamma"],
                    "entropy_beta": item["entropy_beta"],
                    "batch_episodes": item["batch_episodes"],
                    "num_episodes": item["num_episodes"],
                },
                "episodes_trained": int(item["num_episodes"]),
                "convergence_status": (
                    "completed: full episode budget (fixed-length policy gradient, "
                    "no convergence criterion)"
                    if int(item["num_episodes"]) == cfg.RF_NUM_EPISODES
                    else "incomplete"
                ),
                "training_wall_time_s": item["wall_time_s"],
                "mean_return_last100_training_episodes": item["mean_return_last100"],
                "checkpoint_path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "checkpoint_sha256": file_hash(path),
                "policy_value_hash": policy_hashes(agent, "rf"),
                "origin": "reused from the original baseline experiment",
            }
        )
    return rows


def _vi_runs() -> list[dict[str, Any]]:
    """Five seeded planning runs, read from the planning metadata if present."""
    metadata_path = RESULT_DIR / "vi_planning_runs.json"
    if not metadata_path.exists():
        return []
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    rows = []
    for run in metadata["runs"]:
        path = CHECKPOINT_DIR / run["checkpoint"]
        if not path.exists():
            continue
        agent = SeededValueIterationAgent(make_env(ORIGINAL, seed=0), seed=run["seed"])
        agent.load(path)
        rows.append(
            {
                "method": "vi",
                "label": "Value Iteration",
                "run_id": f"vi_plan_seed{run['seed']}",
                "seed": run["seed"],
                "seed_kind": "planning seed (initial V + tie-breaking)",
                "training_environment": _training_environment(),
                "hyperparameters": {
                    "gamma": run["gamma"],
                    "theta": run["theta"],
                    "tie_tol": run["tie_tol"],
                    "init_method": run["init_method"],
                    "init_scale": run["init_scale"],
                },
                "episodes_trained": 0,
                "convergence_status": (
                    "converged: final Bellman residual below theta"
                    if run["final_bellman_residual"] < run["theta"]
                    else "not converged"
                ),
                "planning_iterations": run["iterations"],
                "final_bellman_residual": run["final_bellman_residual"],
                "states_with_tied_actions": run["states_with_tied_actions"],
                "training_wall_time_s": run["planning_wall_time_s"],
                "checkpoint_path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "checkpoint_sha256": file_hash(path),
                "policy_value_hash": policy_hashes(agent, "vi"),
                "origin": "newly planned for the official bonus",
            }
        )
    return rows


def build_inventory() -> dict[str, Any]:
    """Full inventory: five runs per algorithm, or the missing list."""
    rows = _ql_runs() + _rf_runs() + _vi_runs()
    by_method: dict[str, list[dict[str, Any]]] = {"vi": [], "ql": [], "rf": []}
    for row in rows:
        by_method[row["method"]].append(row)

    expected = {"vi": PLAN_SEEDS, "ql": REUSED_SEEDS, "rf": REUSED_SEEDS}
    counts = {method: len(by_method[method]) for method in by_method}
    missing = {
        method: [s for s in expected[method] if s not in {r["seed"] for r in by_method[method]}]
        for method in by_method
    }
    unique_policy_hashes = {
        method: len({r["policy_value_hash"]["policy_hash"] for r in by_method[method]})
        for method in by_method
    }

    inventory = {
        "requirement": "at least five independent training/planning seeds per method",
        "expected_seeds": {k: list(v) for k, v in expected.items()},
        "counts": counts,
        "missing": missing,
        "complete": all(not v for v in missing.values()),
        "distinct_policy_hashes": unique_policy_hashes,
        "runs": by_method,
        "notes": [
            "Q-Learning and REINFORCE runs are reused unchanged from the original "
            "baseline experiment (experiments/checkpoints, Nov 2026).",
            "Value Iteration has no training seed.  Its five runs are seeded "
            "planning runs: different initial value tables and seed-controlled "
            "tie-breaking, on the original model only.",
            "Evaluation seed blocks are not counted as training runs.",
        ],
    }
    return inventory


def save_inventory(inventory: dict[str, Any] | None = None) -> Path:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    inventory = build_inventory() if inventory is None else inventory
    path = RESULT_DIR / "training_inventory.json"
    path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    return path
