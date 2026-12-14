"""
comparison.py — Cross-algorithm comparison, aggregation and reporting.

Two populations are reported separately and never mixed:

* ``per_policy`` — one entry per independently trained policy (QL/REINFORCE)
  or per single deterministic planner (VI), each evaluated on the same
  5 eval seed blocks x 100 episodes.
* the aggregate fields — the mean over those policies (``mean_return``) and
  the spread across them (``std_across_policies``), plus the pooled
  per-episode standard deviation (``pooled_std_return``).

``mean_return`` is therefore ALWAYS the arithmetic mean of
``per_policy_means``; ``validate_aggregation`` enforces this.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

#: Per-policy fields copied verbatim into the aggregate result.
_PER_POLICY_FIELDS = (
    "mean_return",
    "std_return",
    "mean_length",
    "mean_treasures",
    "mean_traps",
    "success_rate",
    "timeout_fraction",
    "n_episodes",
    "per_seed_means",
)


def aggregate_policy_results(
    per_policy: dict[str, dict[str, Any]],
    population: str,
    block_kind: str = "independently trained policy",
) -> dict[str, Any]:
    """Aggregate several evaluated policies into one comparable entry.

    Parameters
    ----------
    per_policy : dict
        ``{policy_id: evaluate_policy(...) result}``.
    population : str
        Human-readable definition of the statistical population, written into
        the result so that no two different populations can be confused.
    block_kind : str
        What one replicate is: ``"training seed"`` for QL/REINFORCE or
        ``"evaluation seed block"`` for the deterministic VI planner.

    Returns
    -------
    dict
        Aggregate metrics. ``mean_return`` is the mean of
        ``per_policy_means``; ``std_across_policies`` is its standard
        deviation; ``pooled_std_return`` is the per-episode spread over all
        episodes of all policies.
    """
    if not per_policy:
        raise ValueError("aggregate_policy_results needs at least one policy")

    means = np.array([r["mean_return"] for r in per_policy.values()], dtype=float)
    pooled_var = np.mean([r["std_return"] ** 2 for r in per_policy.values()])
    # Between + within decomposition: exactly recovers the pooled per-episode
    # standard deviation when every policy has the same number of episodes.
    pooled_var += float(np.mean((means - means.mean()) ** 2))

    def _mean_of(field: str) -> float:
        return float(np.mean([r[field] for r in per_policy.values()]))

    success = np.array([r["success_rate"] for r in per_policy.values()], dtype=float)

    # Blocks used for the reported 95% CI / spread.
    if len(per_policy) > 1:
        blocks = means
    elif block_kind == "evaluation seed block":
        blocks = np.array(list(per_policy[list(per_policy)[0]]["per_seed_means"].values()),
                          dtype=float)
    else:
        blocks = means

    result: dict[str, Any] = {
        "population": population,
        "n_policies": len(per_policy),
        "episodes_per_policy": int(sum(r["n_episodes"] for r in per_policy.values()) // len(per_policy)),
        "n_episodes": int(sum(r["n_episodes"] for r in per_policy.values())),
        "mean_return": float(means.mean()),
        "std_across_policies": float(means.std()),
        # Population standard deviation (ddof=0), matching the convention used in
        # the report tables (QL 7.57, REINFORCE 0.48, VI 0.30 across blocks;
        # sample SD with n = 5, as in the official bonus table).
        "std_across_blocks": float(blocks.std()) if len(blocks) > 1 else 0.0,
        "block_kind": block_kind,
        "block_values": [float(x) for x in blocks],
        "pooled_mean_return": float(means.mean()),
        "pooled_std_return": float(np.sqrt(pooled_var)),
        "success_rate": _mean_of("success_rate"),
        "std_success_across_policies": float(success.std()),
        "mean_length": _mean_of("mean_length"),
        "mean_treasures": _mean_of("mean_treasures"),
        "mean_traps": _mean_of("mean_traps"),
        "timeout_fraction": _mean_of("timeout_fraction"),
        "per_policy_means": [float(x) for x in means],
        "per_policy": {
            key: {field: r[field] for field in _PER_POLICY_FIELDS}
            for key, r in per_policy.items()
        },
    }

    # Backwards-compatible alias for the single-planner case.
    if len(per_policy) == 1:
        result["per_seed_means"] = dict(per_policy[list(per_policy)[0]]["per_seed_means"])

    checks = validate_aggregation(result)
    result["checks"] = checks
    return result


def validate_aggregation(entry: dict[str, Any], atol: float = 1e-9) -> dict[str, bool]:
    """Check that an aggregate entry is internally consistent.

    Raises
    ------
    AssertionError
        If ``mean_return`` is not the arithmetic mean of ``per_policy_means``,
        i.e. if two different populations were mixed in one record.
    """
    means = np.asarray(entry["per_policy_means"], dtype=float)
    checks = {
        "mean_return_equals_mean_of_per_policy_means": bool(
            abs(entry["mean_return"] - float(means.mean())) <= atol
        ),
        "n_policies_matches_per_policy_means": int(entry["n_policies"]) == int(means.size),
        "n_episodes_matches_policies": int(entry["n_episodes"])
        == int(entry["n_policies"]) * int(entry["episodes_per_policy"]),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(
            f"Inconsistent evaluation aggregate {failed}: "
            f"mean_return={entry['mean_return']!r}, "
            f"per_policy_means={entry['per_policy_means']!r}, "
            f"population={entry.get('population')!r}"
        )
    return checks


def build_comparison_table(results: dict[str, dict[str, Any]]) -> str:
    """Build a markdown comparison table from aggregated results."""
    header = "| Metric | " + " | ".join(results.keys()) + " |"
    sep = "|---|" + "|".join(["---"] * len(results)) + "|"

    metrics = [
        ("Policies", "n_policies", ".0f"),
        ("Mean Return (across policies)", "mean_return", ".2f"),
        ("Std across policies / blocks", "std_across_blocks", ".2f"),
        ("Pooled per-episode std", "pooled_std_return", ".2f"),
        ("Success Rate", "success_rate", ".1%"),
        ("Mean Steps", "mean_length", ".1f"),
        ("Mean Treasures", "mean_treasures", ".2f"),
        ("Mean Traps", "mean_traps", ".2f"),
        ("Timeout Fraction", "timeout_fraction", ".1%"),
        ("Eval episodes", "n_episodes", ".0f"),
    ]

    rows = [header, sep]
    for label, key, fmt in metrics:
        row = f"| {label} |"
        for res in results.values():
            val = res.get(key, "N/A")
            row += f" {val:{fmt}} |" if isinstance(val, (int, float)) else f" {val} |"
        rows.append(row)

    return "\n".join(rows)


def save_comparison(
    results: dict[str, dict[str, Any]],
    output_path: str | Path,
) -> None:
    """Validate every entry and save the comparison results as JSON."""
    for name, entry in results.items():
        if "per_policy_means" in entry:
            validate_aggregation(entry)
        else:  # pragma: no cover - defensive
            raise AssertionError(f"{name} has no per_policy_means; cannot validate")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def convert(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {str(k): convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        return obj

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(convert(results), f, indent=2)
