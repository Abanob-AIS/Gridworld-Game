"""analysis.py — Analysis of the robustness bonus results.

Produces the numbers quoted in the report:

  * per-condition / per-method tables with variability,
  * performance change against the original-environment baseline,
  * ranking of the three methods per condition and whether it changes,
  * retention ratios (variant mean / original mean),
  * failure-case statistics (looping behaviour, visited-cell diversity),
  * reward-schedule arithmetic for the third variant,
  * deterministic counterfactual rollouts of the frozen policies.

Usage:
    python -m bonus.analysis
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Windows consoles default to cp1252 and cannot print the Δ / ± symbols used
# in the generated tables.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config as cfg
from bonus.variants import (
    CONDITIONS,
    METHOD_LABELS,
    METHODS,
    POLICY_SEEDS,
    load_frozen_policy,
    make_env,
    save_json,
)
from environment.grid_map import CELL_WALL, MAP_INFO

BONUS_DIR = Path("experiments/results/bonus")


# ══════════════════════════════════════════════════════════════
# Small helpers
# ══════════════════════════════════════════════════════════════

def bfs_shortest_path(
    start: tuple[int, int] = MAP_INFO.start_pos,
    goal: tuple[int, int] = MAP_INFO.goal_pos,
) -> int:
    """Shortest 4-neighbour path length between two cells (walls blocked)."""
    from collections import deque

    queue: deque[tuple[tuple[int, int], int]] = deque([(start, 0)])
    seen = {start}
    while queue:
        (r, c), dist = queue.popleft()
        if (r, c) == goal:
            return dist
        for dr, dc in cfg.ACTION_DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < cfg.GRID_SIZE and 0 <= nc < cfg.GRID_SIZE:
                if MAP_INFO.grid[nr, nc] != CELL_WALL and (nr, nc) not in seen:
                    seen.add((nr, nc))
                    queue.append(((nr, nc), dist + 1))
    raise RuntimeError("Goal unreachable from start")


def deterministic_rollout(method: str, seed: int, condition: str) -> dict[str, Any]:
    """Roll out a frozen policy with SLIP_PROB=0 (counterfactual, no learning)."""
    spec = CONDITIONS[condition]
    agent = load_frozen_policy(method, seed)
    env = make_env(spec, seed=0)
    env.slip_prob = 0.0  # counterfactual only: removes environment noise
    env._rng = np.random.default_rng(0)  # noqa: SLF001  (deterministic anyway)
    state = env.reset()
    total = 0.0
    steps = 0
    treasures = 0
    traps = 0
    done = False
    info: dict[str, Any] = {"goal_reached": False, "truncated": False}
    while not done and steps < cfg.MAX_STEPS:
        if method == "rf":
            action = int(agent.select_action(state, greedy=True, env=env))
        else:
            action = int(agent.select_action(state, greedy=True))
        state, reward, done, info = env.step(action)
        total += reward
        steps += 1
        treasures += int(info.get("treasure_collected", False))
        traps += int(info.get("trap_hit", False))
    return {
        "method": method,
        "policy_seed": seed,
        "condition": condition,
        "return": round(total, 2),
        "steps": steps,
        "treasures": treasures,
        "traps": traps,
        "goal_reached": bool(info.get("goal_reached")),
        "final_position": list(env.get_agent_pos()),
    }


def markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str, str]]) -> str:
    """Render a list of dicts as a GitHub-markdown table."""
    header = "| " + " | ".join(label for label, _, _ in columns) + " |"
    sep = "|" + "|".join("---" for _ in columns) + "|"
    body = []
    for row in rows:
        cells = []
        for _, key, fmt in columns:
            value = row.get(key, "")
            cells.append(fmt.format(value) if isinstance(value, (int, float)) else str(value))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *body])


# ══════════════════════════════════════════════════════════════
# Main analysis
# ══════════════════════════════════════════════════════════════

def run() -> dict[str, Any]:
    with open(BONUS_DIR / "robustness_results.json", encoding="utf-8") as handle:
        results = json.load(handle)
    with open(BONUS_DIR / "failure_cases.json", encoding="utf-8") as handle:
        failure_cases = json.load(handle)

    conditions = results["conditions"]
    baseline = conditions["original"]["methods"]

    # ── 1. Master table ──
    table_rows: list[dict[str, Any]] = []
    for spec_key in CONDITIONS:
        for method in METHODS:
            agg = conditions[spec_key]["methods"][method]
            table_rows.append(
                {
                    "condition": CONDITIONS[spec_key].label,
                    "method": METHOD_LABELS[method],
                    "mean": agg["mean_return"],
                    "ci": agg["ci95_return"],
                    "sd": agg["std_return"],
                    "succ": 100.0 * agg["success_rate"],
                    "steps": agg["mean_steps"],
                    "trap": agg["mean_traps"],
                    "delta": agg.get("delta_return", 0.0),
                    "delta_pct": agg.get("delta_return_pct", 0.0),
                    "rank": agg["rank_return"],
                }
            )

    # ── 2. Rankings and rank changes ──
    rankings = {k: conditions[k]["ranking"] for k in CONDITIONS}
    rank_changes = []
    base_order = rankings["original"]
    for spec_key in CONDITIONS:
        if spec_key == "original":
            continue
        order = rankings[spec_key]
        rank_changes.append(
            {
                "condition": CONDITIONS[spec_key].label,
                "order": [METHOD_LABELS[m] for m in order],
                "changed": order != base_order,
                "positions": {
                    METHOD_LABELS[m]: base_order.index(m) + 1 for m in base_order
                },
                "new_positions": {
                    METHOD_LABELS[m]: order.index(m) + 1 for m in base_order
                },
            }
        )

    # ── 3. Retention ratios ──
    retention = {}
    for spec_key in CONDITIONS:
        retention[spec_key] = {}
        for method in METHODS:
            agg = conditions[spec_key]["methods"][method]
            retention[spec_key][method] = agg["mean_return"] / baseline[method]["mean_return"]

    # ── 4. Failure-case analysis ──
    by_group = Counter((c["condition"], c["method"]) for c in failure_cases)
    loop_stats = []
    for (condition, method), count in sorted(by_group.items()):
        group = [c for c in failure_cases if c["condition"] == condition and c["method"] == method]
        diversity = [c["distinct_cells_visited"] for c in group]
        dominance = [
            c["most_visited_count"] / max(c["steps"], 1) for c in group
        ]
        loop_stats.append(
            {
                "condition": CONDITIONS[condition].label,
                "method": METHOD_LABELS[method],
                "n_cases": count,
                "median_distinct_cells": float(np.median(diversity)),
                "max_share_single_cell": round(float(max(dominance)), 3),
                "example_start": str(group[0]["start_position"]),
                "example_most_visited": str(group[0]["most_visited_cell"]),
                "example_visits": group[0]["most_visited_count"],
                "example_steps": group[0]["steps"],
                "example_return": group[0]["return"],
            }
        )

    # ── 5. Reward-schedule arithmetic (variant 3) ──
    shortest = bfs_shortest_path()
    r_orig = {"goal": cfg.REWARD_GOAL, "treasure": cfg.REWARD_TREASURE,
              "trap": cfg.REWARD_TRAP, "step": cfg.REWARD_STEP}
    r_var3 = CONDITIONS["variant3_reward"].rewards

    def path_return(
        steps: int,
        treasures: int,
        rewards: dict[str, float],
        traps: int = 0,
        goal: bool = True,
    ) -> float:
        """Undiscounted return of a path.

        The step that enters the goal pays the goal reward *instead of* the
        step cost, and every treasure/trap cell pays its own reward instead of
        the step cost, so the number of plain step-cost transitions is
        ``steps - treasures - traps - goal``.
        """
        plain_steps = steps - treasures - traps - (1 if goal else 0)
        return (
            (rewards["goal"] if goal else 0.0)
            + treasures * rewards["treasure"]
            + traps * rewards["trap"]
            + plain_steps * rewards["step"]
        )

    reward_arithmetic = {
        "shortest_path_steps": shortest,
        "shortest_path_return_original": path_return(shortest, 0, r_orig),
        "shortest_path_return_variant3": path_return(shortest, 0, r_var3),
        "explanation": (
            "The goal transition pays +100 instead of the step cost, so a path "
            "with n steps, T treasures and no traps returns "
            "100 + T*R_treasure + (n-1-T)*R_step."
        ),
    }

    # ── 6. Deterministic counterfactuals ──
    deterministic = []
    for spec_key in CONDITIONS:
        for method in METHODS:
            seeds = POLICY_SEEDS[method]
            for seed in seeds:
                row = deterministic_rollout(method, seed, spec_key)
                deterministic.append(row)

    det_summary: dict[str, dict[str, dict[str, float]]] = {}
    for spec_key in CONDITIONS:
        det_summary[spec_key] = {}
        for method in METHODS:
            rows = [r for r in deterministic if r["condition"] == spec_key and r["method"] == method]
            det_summary[spec_key][method] = {
                "mean_return": float(np.mean([r["return"] for r in rows])),
                "mean_steps": float(np.mean([r["steps"] for r in rows])),
                "mean_treasures": float(np.mean([r["treasures"] for r in rows])),
                "goal_reached_fraction": float(np.mean([r["goal_reached"] for r in rows])),
            }

    # Marginal value of the extra detour taken by the treasure-collecting
    # policies (VI route vs the shortest REINFORCE route), under both schedules.
    vi_det = det_summary["variant3_reward"]["vi"]
    rf_det = det_summary["variant3_reward"]["rf"]
    extra_steps = vi_det["mean_steps"] - rf_det["mean_steps"]
    extra_treasures = vi_det["mean_treasures"] - rf_det["mean_treasures"]
    reward_arithmetic.update({
        "detour_extra_steps": extra_steps,
        "detour_extra_treasures": extra_treasures,
        "detour_marginal_original": (
            extra_treasures * r_orig["treasure"] + extra_steps * r_orig["step"]
        ),
        "detour_marginal_variant3": (
            extra_treasures * r_var3["treasure"] + extra_steps * r_var3["step"]
        ),
        "detour_note": (
            "The frozen VI route walks about ten further steps than the "
            "REINFORCE route to collect two more treasures. Under the training "
            "schedule that detour is worth about +30; under variant 3 it is "
            "worth about -10, so the very same policy is no longer reward-optimal."
        ),
    })

    analysis = {
        "table": table_rows,
        "rankings": rankings,
        "rank_changes": rank_changes,
        "retention": retention,
        "failure_loop_stats": loop_stats,
        "reward_arithmetic": reward_arithmetic,
        "deterministic_counterfactual": deterministic,
        "deterministic_summary": det_summary,
        "most_robust": {
            # Worst-case retention across the three variants: the method whose
            # worst-case relative performance is highest is the most robust.
            "worst_case_retention": {
                method: min(retention[k][method] for k in CONDITIONS if k != "original")
                for method in METHODS
            },
            "by_worst_case_retention": max(
                METHODS,
                key=lambda m: min(retention[k][m] for k in CONDITIONS if k != "original"),
            ),
            "by_success_preservation": max(
                (
                    (method, min(conditions[k]["methods"][method]["success_rate"] for k in CONDITIONS))
                    for method in METHODS
                ),
                key=lambda item: item[1],
            )[0],
            "note": (
                "VI has the best worst-case retention and the only method whose "
                "success rate never drops. Under variant 3 it nevertheless has "
                "the lowest absolute return, because its frozen policy keeps "
                "optimising the training reward."
            ),
        },
    }
    save_json(analysis, BONUS_DIR / "analysis.json")

    # ── 7. Markdown tables for the report ──
    master_md = markdown_table(
        table_rows,
        [
            ("Condition", "condition", "{}"),
            ("Method", "method", "{}"),
            ("Mean return", "mean", "{:.2f}"),
            ("95% CI", "ci", "{:.2f}"),
            ("SD (pooled)", "sd", "{:.2f}"),
            ("Success (%)", "succ", "{:.1f}"),
            ("Steps", "steps", "{:.1f}"),
            ("Traps", "trap", "{:.2f}"),
            ("Δ vs original", "delta", "{:+.2f}"),
            ("Δ %", "delta_pct", "{:+.1f}"),
            ("Rank", "rank", "{}"),
        ],
    )
    loop_md = markdown_table(
        loop_stats,
        [
            ("Condition", "condition", "{}"),
            ("Method", "method", "{}"),
            ("Cases", "n_cases", "{}"),
            ("Median distinct cells", "median_distinct_cells", "{:.1f}"),
            ("Max share of one cell", "max_share_single_cell", "{:.3f}"),
            ("Example start", "example_start", "{}"),
            ("Example cell", "example_most_visited", "{}"),
            ("Visits", "example_visits", "{}"),
        ],
    )
    retention_md = markdown_table(
        [
            {
                "condition": CONDITIONS[k].label,
                **{METHOD_LABELS[m]: retention[k][m] for m in METHODS},
            }
            for k in CONDITIONS
        ],
        [("Condition", "condition", "{}")]
        + [(METHOD_LABELS[m], METHOD_LABELS[m], "{:.3f}") for m in METHODS],
    )

    with open(BONUS_DIR / "analysis_tables.md", "w", encoding="utf-8") as handle:
        handle.write("# Bonus robustness — generated tables\n\n")
        handle.write("## Master table\n\n" + master_md + "\n\n")
        handle.write("## Retention ratios (variant mean / original mean)\n\n" + retention_md + "\n\n")
        handle.write("## Failure-case loop statistics\n\n" + loop_md + "\n\n")
        handle.write("## Reward arithmetic\n\n")
        for key, value in reward_arithmetic.items():
            handle.write(f"- `{key}`: {value}\n")
        handle.write("\n## Deterministic counterfactual (SLIP_PROB = 0)\n\n")
        det_md = markdown_table(
            [
                {
                    "condition": CONDITIONS[k].label,
                    "method": METHOD_LABELS[m],
                    "return": det_summary[k][m]["mean_return"],
                    "steps": det_summary[k][m]["mean_steps"],
                    "treasures": det_summary[k][m]["mean_treasures"],
                }
                for k in CONDITIONS for m in METHODS
            ],
            [
                ("Condition", "condition", "{}"),
                ("Method", "method", "{}"),
                ("Return", "return", "{:.1f}"),
                ("Steps", "steps", "{:.1f}"),
                ("Treasures", "treasures", "{:.2f}"),
            ],
        )
        handle.write(det_md + "\n")
        handle.write("\n## Rank orders\n\n")
        for spec_key, order in rankings.items():
            handle.write(
                f"- {CONDITIONS[spec_key].label}: "
                + " > ".join(METHOD_LABELS[m] for m in order) + "\n"
            )

    print(master_md)
    print("\nRetention ratios:\n" + retention_md)
    print("\nFailure-case loop statistics:\n" + loop_md)
    print(f"\nWorst-case retention: {analysis['most_robust']['worst_case_retention']}")
    print(f"Most robust (worst-case retention): {analysis['most_robust']['by_worst_case_retention']}")
    print(f"Most robust by success preservation: {analysis['most_robust']['by_success_preservation']}")
    print(f"\nSaved: {BONUS_DIR / 'analysis.json'}")
    print(f"Saved: {BONUS_DIR / 'analysis_tables.md'}")
    return analysis


if __name__ == "__main__":
    run()
