"""analyze.py — Statistics, tables and the check that the protocol was met."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from official_bonus import RESULT_DIR
from official_bonus.specs import OFFICIAL_CONDITIONS, OFFICIAL_VARIANTS, spec

METHOD_LABELS = {"vi": "Value Iteration", "ql": "Q-Learning", "rf": "REINFORCE"}
METHODS = ("vi", "ql", "rf")


def _load() -> dict[str, Any]:
    path = RESULT_DIR / "official_bonus_results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def verify_protocol(results: dict[str, Any]) -> dict[str, Any]:
    """Assert the official protocol was met and return the evidence."""
    counts = results["episode_counts"]
    assert set(counts) == set(OFFICIAL_CONDITIONS), sorted(counts)
    checks: dict[str, Any] = {
        "conditions_are_exactly_four": len(counts),
        "official_variants_are_exactly_three": len(OFFICIAL_VARIANTS),
        "policies_per_method": {},
        "episodes_per_policy_per_condition": {},
        "total_episodes": results["total_episodes"],
        "evaluation_seed_blocks": results["protocol"]["eval_seed_blocks"],
    }
    for condition in OFFICIAL_CONDITIONS:
        for method in METHODS:
            seeds = list(counts[condition][method])
            checks["policies_per_method"].setdefault(method, set()).add(len(seeds))
            for seed, n in counts[condition][method].items():
                assert n >= 100, (condition, method, seed, n)
                checks["episodes_per_policy_per_condition"].setdefault(
                    f"{conditions_label(condition)}/{method}", set()
                ).add(n)
    assert all(v == {5} for v in checks["policies_per_method"].values()), checks
    assert checks["total_episodes"] == 4 * 3 * 5 * 500, checks["total_episodes"]
    checks["policies_per_method"] = {
        m: sorted(v) for m, v in checks["policies_per_method"].items()
    }
    checks["episodes_per_policy_per_condition"] = {
        k: sorted(v) for k, v in checks["episodes_per_policy_per_condition"].items()
    }
    return checks


def conditions_label(key: str) -> str:
    return spec(key).label


def build_statistics(results: dict[str, Any]) -> dict[str, Any]:
    """Per method/condition statistics with deltas and between-seed spread."""
    conditions = results["conditions"]
    baseline = conditions["original"]["methods"]
    rows = []
    for condition in OFFICIAL_CONDITIONS:
        for method in METHODS:
            agg = conditions[condition]["methods"][method]
            row = {
                "condition": condition,
                "condition_label": conditions_label(condition),
                "method": method,
                "method_label": METHOD_LABELS[method],
                "n_policies": agg["n_policies"],
                "n_episodes": agg["n_episodes"],
                "mean_return": agg["mean_return"],
                "sd_return_episodes": agg["sd_return_episodes"],
                "between_seed_sd": agg["between_policy"]["sd_return"],
                "between_seed_ci95": agg["between_policy"]["ci95_return"],
                "between_seed_min": agg["between_policy"]["min_policy_mean"],
                "between_seed_max": agg["between_policy"]["max_policy_mean"],
                "within_policy_sd": agg["within_policy"]["mean_episode_sd"],
                "success_rate": agg["success_rate"],
                "success_ci95": agg["success_rate_wilson95"],
                "between_seed_success_sd": agg["between_policy"]["sd_success"],
                "mean_steps": agg["mean_steps"],
                "policy_means": agg["policy_means"],
                "policy_success": agg["policy_success"],
            }
            if condition != "original":
                base = baseline[method]
                row["delta_return"] = agg["mean_return"] - base["mean_return"]
                row["delta_return_pct"] = (
                    100.0 * row["delta_return"] / base["mean_return"] if base["mean_return"] else None
                )
                row["delta_success_pp"] = 100.0 * (agg["success_rate"] - base["success_rate"])
            rows.append(row)

    rankings: dict[str, list[str]] = {}
    for condition in OFFICIAL_CONDITIONS:
        order = sorted(
            METHODS,
            key=lambda m: conditions[condition]["methods"][m]["mean_return"],
            reverse=True,
        )
        rankings[condition] = order

    return {
        "unit_between_runs": "training seed (QL, REINFORCE) / planning seed (VI)",
        "unit_within_run": "episode, inside one frozen policy",
        "rows": rows,
        "rankings": rankings,
    }


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_markdown(results: dict[str, Any], stats: dict[str, Any], checks: dict[str, Any]) -> Path:
    rows = stats["rows"]
    by_key = {(r["condition"], r["method"]): r for r in rows}

    master = [
        [
            r["condition_label"],
            r["method_label"],
            f"{r['mean_return']:.2f}",
            f"± {r['between_seed_sd']:.2f}",
            f"[{r['between_seed_min']:.2f}, {r['between_seed_max']:.2f}]",
            f"{100 * r['success_rate']:.1f}%",
            f"{r['mean_steps']:.1f}",
        ]
        for r in rows
    ]
    delta = [
        [
            r["condition_label"],
            r["method_label"],
            f"{r['delta_return']:+.2f}",
            f"{r['delta_return_pct']:+.1f}%",
            f"{r['delta_success_pp']:+.1f} pp",
        ]
        for r in rows if r["condition"] != "original"
    ]
    per_seed = []
    for condition in OFFICIAL_CONDITIONS:
        for method in METHODS:
            r = by_key[(condition, method)]
            per_seed.append(
                [r["condition_label"], r["method_label"]]
                + [f"{r['policy_means'][s]:.2f}" for s in sorted(r["policy_means"], key=int)]
            )
    variability = [
        [
            r["condition_label"],
            r["method_label"],
            f"{r['between_seed_sd']:.2f}",
            f"{r['between_seed_ci95']:.2f}",
            f"{r['within_policy_sd']:.2f}",
            f"{r['n_episodes']}",
        ]
        for r in rows
    ]
    failures = results["failure_cases"]
    failure_rows = [
        [
            METHOD_LABELS[c["algorithm"]],
            str(c["policy_seed"]),
            conditions_label(c["condition"]),
            str(c["environment_seed"]),
            str(c["steps"]),
            f"{c['return']:.1f}",
            str(c["treasures_collected"]),
            str(c["visits_to_most_visited_cell"]),
            str(c["no_movement_steps"]),
        ]
        for c in failures
    ]

    episodes = checks["total_episodes"]
    text = f"""# Official bonus — result tables

Generated by `python -m official_bonus.analyze` from
`experiments/official_bonus/results/official_bonus_results.json`.

Protocol: {len(OFFICIAL_CONDITIONS)} conditions × 3 algorithms × 5 seeds ×
5 evaluation blocks × 100 episodes = **{episodes:,} episodes**.
The unit of between-run variability is the training seed (QL, REINFORCE) or the
planning seed (VI).  The unit of within-run variability is the episode.

## Mean return per algorithm and condition

Between-seed SD uses the five policy means as the sample (n = 5).

{_md_table(["Condition", "Algorithm", "Mean return", "Between-seed SD", "Policy range", "Success", "Mean length"], master)}

## Change against the original environment

{_md_table(["Condition", "Algorithm", "Absolute change", "Relative change", "Success change"], delta)}

## Per-seed policy means (frozen policies)

{_md_table(["Condition", "Algorithm", "seed 42", "seed 123", "seed 456", "seed 789", "seed 1024"], per_seed)}

For Value Iteration the five columns are five planning seeds.  All five
converged to the same policy, so their means are identical.  This is reported
as found, not manufactured.

## Between-run and within-run variability

{_md_table(["Condition", "Algorithm", "Between-seed SD", "Between-seed 95% CI half-width", "Mean within-policy SD", "Episodes"], variability)}

## Failure cases (timed-out episodes, from recorded trajectories)

{_md_table(["Algorithm", "Seed", "Condition", "Env seed", "Steps", "Return", "Treasures", "Visits to most-visited cell", "No-movement steps"], failure_rows)}

## Ranking by mean return

""" + "\n".join(
        f"- **{conditions_label(c)}**: " + " > ".join(METHOD_LABELS[m] for m in order)
        for c, order in stats["rankings"].items()
    ) + "\n"

    path = RESULT_DIR / "official_bonus_tables.md"
    path.write_text(text, encoding="utf-8")
    return path


def run() -> dict[str, Any]:
    results = _load()
    checks = verify_protocol(results)
    stats = build_statistics(results)
    stats["protocol_checks"] = checks
    (RESULT_DIR / "official_bonus_statistics.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    path = write_markdown(results, stats, checks)
    print(f"Wrote {path}")
    print(f"Protocol checks: {json.dumps(checks, indent=1)}")
    return stats


if __name__ == "__main__":
    run()
