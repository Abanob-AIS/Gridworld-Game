"""analyze.py — Statistics, tables and the offline model-error diagnostic.

Two scales are kept apart, as in the official analysis:

  * between-seed variability: the data seed is the unit (n = 5 per budget),
    because each seed produces its own dataset, its own estimated model and its
    own policy;
  * within-policy variability: episodes of one frozen policy.

The model-error diagnostic is **offline and post-hoc**.  It rebuilds the
estimated model from the saved transitions and compares it with the true model
after planning and evaluation are finished.  The estimator and the planner
never see it, and no reported result depends on it.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from bonus.variants import ORIGINAL, make_env
from estimated_model_vi import RESULT_DIR, SAMPLE_SIZES
from estimated_model_vi.collect import load_dataset
from estimated_model_vi.evaluate import wilson_interval
from estimated_model_vi.model import estimate_mdp, EstimatedMDP
from environment.grid_map import NUM_STATES

#: Two-sided 95% Student-t critical values, indexed by degrees of freedom.
_T_CRIT: dict[int, float] = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}

METHOD_KNOWLEDGE: dict[str, str] = {
    "vi": "known/original MDP (model given)",
    "em_vi": "estimated MDP from random transitions",
    "ql": "model-free, interaction",
    "rf": "model-free, interaction",
}


def load_results() -> dict[str, Any]:
    path = RESULT_DIR / "em_vi_results.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run the experiment first")
    return json.loads(path.read_text(encoding="utf-8"))


def load_official() -> dict[str, Any]:
    """Read-only access to the official bonus results (never written)."""
    path = RESULT_DIR.parents[1] / "official_bonus" / "results" / "official_bonus_results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def t_critical_95(n: int) -> float:
    return _T_CRIT.get(max(n - 1, 1), 1.960)


def _seed_block(means: list[float]) -> dict[str, Any]:
    values = np.asarray(means, dtype=float)
    n = values.size
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    return {
        "n_seeds": int(n),
        "mean": float(values.mean()),
        "sd": sd,
        "ci95_half_width": float(t_critical_95(n) * sd / np.sqrt(n)) if n > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
        "values": [float(v) for v in values],
    }


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-run records by transition budget."""
    by_budget: dict[str, dict[str, Any]] = {}
    for n in SAMPLE_SIZES:
        subset = [r for r in runs if int(r["n_transitions"]) == int(n)]
        if not subset:
            continue
        subset.sort(key=lambda r: int(r["seed"]))
        returns = [r["evaluation"]["mean_return"] for r in subset]
        success = [r["evaluation"]["success_rate"] for r in subset]
        lengths = [r["evaluation"]["mean_length"] for r in subset]
        state_cov = [r["estimated_model"]["observed_states"] / NUM_STATES for r in subset]
        sa_cov = [r["estimated_model"]["state_action_coverage_fraction"] for r in subset]
        episodes = sum(r["evaluation"]["n_episodes"] for r in subset)
        successes = sum(r["evaluation"]["successes"] for r in subset)

        by_budget[str(n)] = {
            "n_transitions": int(n),
            "n_seeds": len(subset),
            "seeds": [int(r["seed"]) for r in subset],
            "episodes_total": int(episodes),
            "policy_returns": _seed_block(returns),
            "policy_success": _seed_block(success),
            "policy_lengths": _seed_block(lengths),
            "pooled_mean_return": float(
                np.mean([r["evaluation"]["mean_return"] for r in subset])
            ),
            "pooled_success_rate": float(successes / episodes) if episodes else 0.0,
            "pooled_success_wilson95": wilson_interval(int(successes), int(episodes)),
            "mean_within_policy_sd": float(
                np.mean([r["evaluation"]["sd_return_episodes"] for r in subset])
            ),
            "state_coverage": _seed_block(state_cov),
            "state_action_coverage": _seed_block(sa_cov),
            "observed_states": _seed_block(
                [r["estimated_model"]["observed_states"] for r in subset]
            ),
            "observed_state_action_pairs": _seed_block(
                [r["estimated_model"]["observed_state_action_pairs"] for r in subset]
            ),
            "unobserved_state_action_pairs": _seed_block(
                [
                    r["estimated_model"]["unobserved_state_action_pairs_in_observed_states"]
                    for r in subset
                ]
            ),
            "vi_iterations": _seed_block([r["planning"]["iterations"] for r in subset]),
            "all_converged": all(r["planning"]["converged"] for r in subset),
            "planning_wall_time_s": _seed_block(
                [r["planning"]["planning_wall_time_s"] for r in subset]
            ),
            "collection_env_steps": int(n * len(subset)),
            "evaluation_env_steps": int(
                sum(r["evaluation"]["environment_steps"] for r in subset)
            ),
        }

    return {
        "unit_between_seeds": "data seed (own dataset, own model, own policy)",
        "unit_within_seed": "episode, inside one frozen policy",
        "by_sample_size": by_budget,
        "official_vi_reference": {
            "note": "official known-model VI, read from the official result file",
        },
    }


# ══════════════════════════════════════════════════════════════
# Offline model-error diagnostic (post-estimation only)
# ══════════════════════════════════════════════════════════════

def _true_model() -> dict[int, dict[int, list[tuple[int, float, float]]]]:
    return make_env(ORIGINAL, seed=0).get_transition_model()


def model_error_for(
    seed: int,
    n_transitions: int,
    true_model: dict[int, dict[int, list[tuple[int, float, float]]]] | None = None,
) -> dict[str, Any]:
    """Total-variation distance between estimated and true transitions.

    Computed only after the estimated model has been built; used as a
    diagnostic and never fed back into estimation or planning.
    """
    if true_model is None:
        true_model = _true_model()
    arrays = load_dataset(seed, n_transitions)
    mdp = estimate_mdp(
        arrays["states"],
        arrays["actions"],
        arrays["next_states"],
        arrays["rewards"],
        n_states=NUM_STATES,
        n_actions=4,
    )
    return compare_models(mdp, true_model)


def compare_models(
    mdp: EstimatedMDP,
    true_model: dict[int, dict[int, list[tuple[int, float, float]]]],
) -> dict[str, Any]:
    """TV distance and reward error over the observed state-action pairs."""
    tv_values: list[float] = []
    reward_errors: list[float] = []
    pairs_compared = 0
    for state in range(mdp.n_states):
        if state not in true_model:
            continue
        for action in range(mdp.n_actions):
            if mdp.counts[state, action] == 0:
                continue
            true_map = {int(ns): float(p) for ns, p, _r in true_model[state][action]}
            est_map = {
                int(mdp.next_states[state, action, k]): float(mdp.probs[state, action, k])
                for k in range(mdp.probs.shape[2])
                if mdp.probs[state, action, k] > 0
            }
            support = set(true_map) | set(est_map)
            tv = 0.5 * sum(abs(est_map.get(s, 0.0) - true_map.get(s, 0.0)) for s in support)
            tv_values.append(float(tv))
            pairs_compared += 1
            for ns, p_true, r_true in true_model[state][action]:
                if p_true > 0 and int(ns) in est_map:
                    k = int(np.flatnonzero(mdp.next_states[state, action] == int(ns))[0])
                    reward_errors.append(abs(float(mdp.rewards[state, action, k]) - float(r_true)))

    tv = np.asarray(tv_values, dtype=float)
    return {
        "state_action_pairs_compared": int(pairs_compared),
        "mean_total_variation": float(tv.mean()) if tv.size else 0.0,
        "median_total_variation": float(np.median(tv)) if tv.size else 0.0,
        "max_total_variation": float(tv.max()) if tv.size else 0.0,
        "fraction_exact_match": float(np.mean(tv < 1e-12)) if tv.size else 0.0,
        "fraction_within_0_05": float(np.mean(tv <= 0.05)) if tv.size else 0.0,
        "mean_abs_reward_error": float(np.mean(reward_errors)) if reward_errors else 0.0,
        "note": "offline diagnostic; computed after planning and evaluation",
    }


def build_diagnostics(
    runs: list[dict[str, Any]], seeds: tuple[int, ...]
) -> dict[str, Any]:
    true_model = _true_model()
    out: dict[str, Any] = {
        "label": "offline post-estimation diagnostic (true model used only here)",
        "by_sample_size": {},
    }
    for n in SAMPLE_SIZES:
        rows = []
        for seed in seeds:
            if not any(int(r["seed"]) == seed and int(r["n_transitions"]) == n for r in runs):
                continue
            rows.append({"seed": int(seed), **model_error_for(seed, n, true_model)})
        if not rows:
            continue
        out["by_sample_size"][str(n)] = {
            "n_seeds": len(rows),
            "mean_total_variation": _seed_block([r["mean_total_variation"] for r in rows]),
            "fraction_exact_match": _seed_block([r["fraction_exact_match"] for r in rows]),
            "fraction_within_0_05": _seed_block([r["fraction_within_0_05"] for r in rows]),
            "mean_abs_reward_error": _seed_block(
                [r["mean_abs_reward_error"] for r in rows]
            ),
            "runs": rows,
        }
    return out


# ══════════════════════════════════════════════════════════════
# Markdown tables
# ══════════════════════════════════════════════════════════════

def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_markdown(
    results: dict[str, Any],
    stats: dict[str, Any],
    diagnostics: dict[str, Any],
    official: dict[str, Any] | None,
) -> Any:
    by_n = stats["by_sample_size"]
    order = [str(n) for n in SAMPLE_SIZES if str(n) in by_n]

    main_rows = [
        [
            n,
            str(by_n[n]["n_seeds"]),
            f"{by_n[n]['policy_returns']['mean']:.2f}",
            f"± {by_n[n]['policy_returns']['sd']:.2f}",
            f"± {by_n[n]['policy_returns']['ci95_half_width']:.2f}",
            f"{100 * by_n[n]['policy_success']['mean']:.1f}%",
            f"± {100 * by_n[n]['policy_success']['sd']:.1f} pp",
            f"{by_n[n]['policy_lengths']['mean']:.1f}",
            f"{by_n[n]['episodes_total']}",
        ]
        for n in order
    ]
    coverage_rows = [
        [
            n,
            f"{by_n[n]['observed_states']['mean']:.0f} / {NUM_STATES}",
            f"{100 * by_n[n]['state_coverage']['mean']:.1f}%",
            f"{100 * by_n[n]['state_action_coverage']['mean']:.1f}%",
            f"{by_n[n]['observed_state_action_pairs']['mean']:.0f}",
            f"{by_n[n]['unobserved_state_action_pairs']['mean']:.0f}",
            f"{by_n[n]['vi_iterations']['mean']:.0f}",
            "yes" if by_n[n]["all_converged"] else "no",
        ]
        for n in order
    ]
    per_seed_rows = []
    for n in order:
        for seed, value in zip(by_n[n]["seeds"], by_n[n]["policy_returns"]["values"]):
            per_seed_rows.append([n, str(seed), f"{value:.2f}"])

    diag_rows = [
        [
            n,
            f"{diagnostics['by_sample_size'][n]['mean_total_variation']['mean']:.3f}",
            f"± {diagnostics['by_sample_size'][n]['mean_total_variation']['sd']:.3f}",
            f"{100 * diagnostics['by_sample_size'][n]['fraction_exact_match']['mean']:.1f}%",
            f"{diagnostics['by_sample_size'][n]['mean_abs_reward_error']['mean']:.4f}",
        ]
        for n in order
        if n in diagnostics["by_sample_size"]
    ]

    comparison_rows: list[list[str]] = []
    if official is not None:
        base = official["conditions"]["original"]["methods"]
        comparison_rows.append(
            [
                "Value Iteration (official, known model)",
                "known/original MDP",
                "0 collected",
                f"{base['vi']['mean_return']:.2f}",
                f"{100 * base['vi']['success_rate']:.1f}%",
            ]
        )
        for n in order:
            comparison_rows.append(
                [
                    f"EM-VI (N = {n})",
                    "estimated MDP",
                    n,
                    f"{by_n[n]['policy_returns']['mean']:.2f}",
                    f"{100 * by_n[n]['policy_success']['mean']:.1f}%",
                ]
            )
        comparison_rows.append(
            [
                "Q-Learning (official, model-free)",
                "none",
                "training only",
                f"{base['ql']['mean_return']:.2f}",
                f"{100 * base['ql']['success_rate']:.1f}%",
            ]
        )
        comparison_rows.append(
            [
                "REINFORCE (official, model-free)",
                "none",
                "training only",
                f"{base['rf']['mean_return']:.2f}",
                f"{100 * base['rf']['success_rate']:.1f}%",
            ]
        )

    text = f"""# EM-VI — result tables

Generated by `python -m estimated_model_vi.analyze` from
`experiments/estimated_model_vi/results/em_vi_results.json`.

Protocol: {len(order)} transition budgets × {stats['by_sample_size'][order[0]]['n_seeds'] if order else 0} data seeds ×
{results['protocol']['episodes_per_policy']} evaluation episodes per frozen policy.
Each seed has its own dataset, its own estimated model and its own policy.

## Mean return and success rate per transition budget

Between-seed columns use the {stats['by_sample_size'][order[0]]['n_seeds'] if order else 0} data seeds as the sample
(SD with ddof=1, 95% CI = t(0.975, n-1) · SD / √n).

{_table(["N", "Seeds", "Mean return", "SD across seeds", "95% CI", "Success", "SD (pp)", "Mean length", "Episodes"], main_rows)}

## Model coverage and planning per budget

Coverage is counted on the observed data only.  `unobserved (s,a)` are the pairs
inside observed states that the estimator fills with the documented prior.

{_table(["N", "Observed states", "State coverage", "(s,a) coverage", "Observed (s,a)", "Unobserved (s,a)", "VI iterations", "All converged"], coverage_rows)}

## Per-seed policy means

{_table(["N", "Seed", "Mean return"], per_seed_rows)}

Within-policy episode SD (mean over seeds) per budget:
""" + "\n".join(
        f"- N = {n}: {by_n[n]['mean_within_policy_sd']:.2f}"
        for n in order
    ) + f"""

## Offline model-error diagnostic

Total variation between the estimated and the true transition distribution,
over the observed (s, a) pairs only.  This is a post-estimation diagnostic; it
is not used by the estimator, the planner or the evaluation.

{_table(["N", "Mean TV distance", "SD", "Pairs matched exactly", "Mean |reward error|"], diag_rows)}

## Comparison with the official methods (different information assumptions)

{_table(["Method", "Model knowledge", "Environment samples", "Mean return", "Success"], comparison_rows) if comparison_rows else "_official results not found_"}

The table does not compare equal cost.  Official VI receives the exact model.
EM-VI needs a separate data-collection phase (N environment steps) and then
plans on an estimate.  Q-Learning and REINFORCE learn from interaction and have
no model at all.  Planning time and environment-sampling cost are different
resources and are reported separately.
"""
    path = RESULT_DIR / "em_vi_tables.md"
    path.write_text(text, encoding="utf-8")
    return path


def run() -> dict[str, Any]:
    results = load_results()
    runs = results["runs"]
    stats = aggregate(runs)
    diagnostics = build_diagnostics(runs, tuple(results["protocol"]["seeds"]))
    try:
        official = load_official()
    except FileNotFoundError:
        official = None
    stats["official_reference"] = (
        {
            "vi_mean_return": official["conditions"]["original"]["methods"]["vi"]["mean_return"],
            "vi_success": official["conditions"]["original"]["methods"]["vi"]["success_rate"],
            "ql_mean_return": official["conditions"]["original"]["methods"]["ql"]["mean_return"],
            "ql_success": official["conditions"]["original"]["methods"]["ql"]["success_rate"],
            "rf_mean_return": official["conditions"]["original"]["methods"]["rf"]["mean_return"],
            "rf_success": official["conditions"]["original"]["methods"]["rf"]["success_rate"],
        }
        if official is not None else None
    )
    (RESULT_DIR / "em_vi_statistics.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    (RESULT_DIR / "em_vi_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    path = write_markdown(results, stats, diagnostics, official)
    print(f"Wrote {path}")
    return stats


if __name__ == "__main__":
    run()
