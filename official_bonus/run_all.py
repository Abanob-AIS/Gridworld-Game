"""run_all.py — Run the complete official bonus experiment.

Steps: verify variants -> plan five seeded VI runs -> inventory -> freeze and
evaluate -> statistics -> figures -> run log.

Usage:
    python -m official_bonus.run_all
    python -m official_bonus.run_all --force-planning
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
from official_bonus import PROJECT_ROOT, RESULT_DIR
from official_bonus.analyze import run as analyze_run
from official_bonus.evaluate import run_evaluation
from official_bonus.inventory import build_inventory, save_inventory
from official_bonus.plan_vi import run_planning
from official_bonus.plots import run as plots_run
from official_bonus.specs import (
    EXPLORATORY_CONDITIONS,
    OFFICIAL_VARIANTS,
    spec as spec_fn,
    verify_single_factor,
)


def spec_payload(key: str) -> dict:
    return spec_fn(key).to_dict()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Official AIE322 bonus experiment")
    parser.add_argument("--force-planning", action="store_true",
                        help="Re-run the five VI planning runs even if checkpoints exist")
    parser.add_argument("--episodes", type=int, default=cfg.EVAL_EPISODES,
                        help="Episodes per evaluation seed block (default 100)")
    args = parser.parse_args()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("1/6 verify the official single-factor variants")
    variant_check = verify_single_factor()
    variant_payload = {
        "official_conditions": ["original", "variant1_start", "variant2_transition", "variant3b_treasure_only"],
        "original": spec_payload("original"),
        "official_variants": {k: spec_payload(k) for k in OFFICIAL_VARIANTS},
        "exploratory_only": {k: spec_payload(k) for k in EXPLORATORY_CONDITIONS},
        "verification": variant_check,
        "note": (
            "V3 (variant3_reward) changes three reward values and is kept as an "
            "exploratory experiment. V3b is the official single-reward variant."
        ),
    }
    (RESULT_DIR / "official_variants.json").write_text(
        json.dumps(variant_payload, indent=2), encoding="utf-8"
    )

    print("2/6 five seeded Value Iteration planning runs")
    planning = run_planning(force=args.force_planning)

    print("3/6 training-run inventory")
    inventory = build_inventory()
    save_inventory(inventory)
    print(f"  counts: {inventory['counts']} | missing: {inventory['missing']}")

    print("4/6 frozen-policy evaluation")
    results = run_evaluation(episodes_per_seed=args.episodes)

    print("5/6 statistics and tables")
    stats = analyze_run()

    print("6/6 figures")
    plots_run()

    log: dict[str, Any] = {
        "commands": [
            "python -m official_bonus.run_all",
            "python -m official_bonus.plan_vi",
            "python -m official_bonus.evaluate",
            "python -m official_bonus.analyze",
            "python -m official_bonus.plots",
        ],
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "variants_verified": variant_check["variants"].keys() and list(variant_check["variants"]),
        "planning_runs": len(planning["runs"]),
        "distinct_vi_policies": planning["distinct_policies"],
        "inventory_counts": inventory["counts"],
        "inventory_missing": inventory["missing"],
        "episodes": results["total_episodes"],
        "freeze_verified": results["freeze"]["verified"],
        "vi_solve_calls_during_evaluation": results["freeze"]["vi_solve_calls_during_evaluation"],
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "statistics_protocol_checks": stats["protocol_checks"],
        "outputs": {
            "results": "experiments/official_bonus/results/official_bonus_results.json",
            "raw": "experiments/official_bonus/results/official_bonus_raw.npz",
            "statistics": "experiments/official_bonus/results/official_bonus_statistics.json",
            "tables": "experiments/official_bonus/results/official_bonus_tables.md",
            "inventory": "experiments/official_bonus/results/training_inventory.json",
            "planning": "experiments/official_bonus/results/vi_planning_runs.json",
        },
    }
    (RESULT_DIR / "run_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps({k: log[k] for k in ("episodes", "freeze_verified", "wall_time_s")}, indent=2))


if __name__ == "__main__":
    main()
