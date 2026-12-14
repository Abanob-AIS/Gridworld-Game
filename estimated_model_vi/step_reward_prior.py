"""step_reward_prior.py — sensitivity variant with the design step reward.

Why this variant exists
-----------------------
The primary EM-VI rule fills an unobserved ``(s, a)`` pair with a self-loop
that pays the **mean observed reward**.  That mean mixes the ordinary −1 step
cost with the +20 and +100 events, so the artificial "wait" action ends up
cheaper than a real move.  The previous review measured the effect: the prior
action is greedy exactly when ``V(s) < prior_reward / (1 - gamma)``, which was
−62 to −100 in the saved runs.

This variant keeps the self-loop (no invented outcome) but pays the
**documented ordinary step reward** ``cfg.REWARD_STEP`` = −1.0 instead of the
dataset mean.

What information this uses
--------------------------
The reward schedule is part of the published game design, not something the
agent has to learn:

    goal +100, treasure +20, trap -15, ordinary step -1        (config.py)

The variant uses that one documented constant.  It does **not** use the true
transition model, it does not copy anything from the environment object, and it
does not change any observed transition or reward estimate.  The step reward is
also the most frequent reward in the sampled data (checked per run and stored
as ``design_equals_modal``), so the design value and the data agree.

What this variant does NOT fix
------------------------------
Unknown states still keep V = 0, which is the correct value only for the
terminal goal.  That optimism is a property of the planner, not of the reward
constant, and it remains.  It is reported, not hidden.

Outputs are written to ``experiments/estimated_model_vi/sensitivity/
step_reward_prior/`` only.  The primary results and the earlier sensitivity
results are read, never written.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
from environment.game_env import DEFAULT_REWARDS, TreasureHunterEnv
from environment.grid_map import NUM_STATES
from estimated_model_vi import EXTENSION_DIR, SAMPLE_SIZES, SEEDS
from estimated_model_vi.collect import load_dataset
from estimated_model_vi.evaluate import rollout_policy
from estimated_model_vi.model import EstimatedMDP, estimate_mdp
from estimated_model_vi.plan import _bellman_q, plan, policy_digest
from estimated_model_vi.sensitivity import (
    load_primary,
    modal_reward,
    terminal_mask_from_data,
    truncation_mask,
)

OUT_DIR: Path = EXTENSION_DIR / "sensitivity" / "step_reward_prior"
SENS_DIR: Path = EXTENSION_DIR / "sensitivity"

RULE: str = "step_reward_self_loop"


# ══════════════════════════════════════════════════════════════
# 1. Reward design evidence
# ══════════════════════════════════════════════════════════════

def reward_design() -> dict[str, Any]:
    """Read the documented reward schedule from the project itself."""
    env = TreasureHunterEnv(seed=0)
    documented = env.get_rewards()
    return {
        "source": "config.py (REWARD_* constants) via environment.game_env.DEFAULT_REWARDS",
        "config_values": {
            "goal": float(cfg.REWARD_GOAL),
            "treasure": float(cfg.REWARD_TREASURE),
            "trap": float(cfg.REWARD_TRAP),
            "step": float(cfg.REWARD_STEP),
        },
        "env_get_rewards": {k: float(v) for k, v in documented.items()},
        "default_rewards": {k: float(v) for k, v in DEFAULT_REWARDS.items()},
        "consistent": all(
            float(documented[key]) == float(DEFAULT_REWARDS[key]) == value
            for key, value in {
                "goal": cfg.REWARD_GOAL,
                "treasure": cfg.REWARD_TREASURE,
                "trap": cfg.REWARD_TRAP,
                "step": cfg.REWARD_STEP,
            }.items()
        ),
        "ordinary_move_reward": float(cfg.REWARD_STEP),
        "special_rewards": {
            "treasure": float(cfg.REWARD_TREASURE),
            "trap": float(cfg.REWARD_TRAP),
        },
        "terminal_reward": float(cfg.REWARD_GOAL),
        "applies_to_every_ordinary_move": True,
        "blocked_move_also_pays_step_cost": True,
        "note": (
            "The schedule is a design constant, not an estimated quantity. The "
            "estimated model still uses only observed rewards for observed "
            "(s, a, s') cells."
        ),
    }


# ══════════════════════════════════════════════════════════════
# 2. The variant
# ══════════════════════════════════════════════════════════════

def step_reward_model(mdp: EstimatedMDP) -> EstimatedMDP:
    """Replace the prior reward by the documented step reward.

    Only the reward slot of an unobserved-pair self-loop changes.  Counts,
    probabilities, next states and every observed reward stay as they are.
    """
    prior_pairs = (~mdp.observed_sa) & mdp.observed_states[:, None]
    rewards = mdp.rewards.copy()
    rewards[prior_pairs, 0] = float(cfg.REWARD_STEP)
    metadata = dict(mdp.metadata)
    metadata["unobserved_rule"] = RULE
    metadata["unobserved_reward"] = float(cfg.REWARD_STEP)
    metadata["unobserved_reward_source"] = "documented step reward (config.REWARD_STEP)"
    metadata["observed_estimates_changed"] = False
    return replace(
        mdp,
        rewards=rewards,
        prior_reward=float(cfg.REWARD_STEP),
        metadata=metadata,
    )


def validate_variant(base: EstimatedMDP, variant: EstimatedMDP, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Check that the variant is still a valid probability model."""
    observed_sa = base.observed_sa
    prior_pairs = (~observed_sa) & base.observed_states[:, None]
    terminal = terminal_mask_from_data(arrays)
    unknown = ~base.observed_states
    unknown[terminal] = False

    sums = variant.probs.sum(axis=2)
    checks = {
        "probabilities_finite": bool(np.all(np.isfinite(variant.probs))),
        "probabilities_non_negative": bool(np.all(variant.probs >= 0.0)),
        "rewards_finite": bool(np.all(np.isfinite(variant.rewards))),
        "observed_pairs_sum_to_one": bool(
            np.allclose(sums[observed_sa], 1.0, atol=1e-9)
        ),
        "prior_pairs_sum_to_one": bool(np.allclose(sums[prior_pairs], 1.0, atol=1e-9)),
        "unknown_states_have_no_outcomes": bool(np.all(sums[unknown] == 0.0)),
        "terminal_states_have_no_outcomes": bool(np.all(sums[terminal] == 0.0)),
        "terminal_rewards_zero": bool(np.all(variant.rewards[terminal] == 0.0)),
        "prior_is_a_single_outcome": bool(
            np.all((variant.probs[prior_pairs] == 0.0) | (variant.probs[prior_pairs] == 1.0))
        ),
        "prior_self_loops": bool(
            np.all(
                variant.next_states[prior_pairs, 0]
                == np.flatnonzero(prior_pairs) // base.n_actions
            )
        ),
        "prior_reward_is_step_cost": bool(
            np.all(variant.rewards[prior_pairs, 0] == float(cfg.REWARD_STEP))
        ),
        "observed_probabilities_unchanged": bool(
            np.array_equal(variant.probs[observed_sa], base.probs[observed_sa])
        ),
        "observed_rewards_unchanged": bool(
            np.array_equal(variant.rewards[observed_sa], base.rewards[observed_sa])
        ),
        "counts_unchanged": bool(np.array_equal(variant.counts, base.counts)),
        "next_states_unchanged": bool(np.array_equal(variant.next_states, base.next_states)),
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "max_probability_sum_deviation": float(
            np.abs(sums[observed_sa] - 1.0).max() if observed_sa.any() else 0.0
        ),
        "prior_pairs": int(prior_pairs.sum()),
        "unknown_states": int(unknown.sum()),
        "terminal_states": [int(s) for s in np.flatnonzero(terminal)],
        "planner_receives": "EstimatedMDP only (TypeError guard inside plan())",
    }


def _mdp_from_dataset(seed: int, n: int) -> tuple[dict[str, np.ndarray], EstimatedMDP]:
    arrays = load_dataset(seed, n)
    mdp = estimate_mdp(
        arrays["states"], arrays["actions"], arrays["next_states"], arrays["rewards"],
        n_states=NUM_STATES, n_actions=cfg.NUM_ACTIONS,
    )
    return arrays, mdp


# ══════════════════════════════════════════════════════════════
# 3. Evaluation
# ══════════════════════════════════════════════════════════════

def run_variant() -> dict[str, Any]:
    primary = load_primary()
    rows: list[dict[str, Any]] = []
    validations: list[dict[str, Any]] = []
    started = time.perf_counter()

    for run in primary["runs"]:
        seed, n = int(run["seed"]), int(run["n_transitions"])
        arrays, mdp = _mdp_from_dataset(seed, n)
        variant = step_reward_model(mdp)
        validation = validate_variant(mdp, variant, arrays)
        validations.append({"seed": seed, "n_transitions": n, **validation})
        if not validation["all_passed"]:
            raise RuntimeError(f"step-reward variant is not a valid model: {seed}, {n}")

        result = plan(variant, seed=seed)
        evaluation = rollout_policy(result.policy)

        observed = mdp.observed_states
        q = _bellman_q(variant, variant.expected_reward(), result.V, cfg.VI_GAMMA)
        observed_sa = variant.counts > 0
        prior_greedy = int(
            np.count_nonzero(
                (~observed_sa[np.arange(NUM_STATES), result.policy]) & observed
            )
        )
        best = q.max(axis=1, keepdims=True)
        prior_in_tie = int(
            np.count_nonzero(((~observed_sa) & observed[:, None]) & (q >= best - result.tie_window))
        )
        q_observed = np.where(observed_sa, q, -np.inf).max(axis=1)
        q_prior = np.where(~observed_sa, q, -np.inf).max(axis=1)
        prior_strict = int(
            np.count_nonzero(observed & (q_prior > q_observed + result.tie_window))
        )

        primary_policy = _primary_policy(run)

        rows.append({
            "seed": seed,
            "n_transitions": n,
            "design_equals_modal": bool(modal_reward(arrays) == float(cfg.REWARD_STEP)),
            "prior_pairs": int(validation["prior_pairs"]),
            "truncated_transitions": int(truncation_mask(arrays).sum()),
            "step_prior": {
                "mean_return": evaluation["mean_return"],
                "sd_return_episodes": evaluation["sd_return_episodes"],
                "success_rate": evaluation["success_rate"],
                "successes": evaluation["successes"],
                "n_episodes": evaluation["n_episodes"],
                "mean_length": evaluation["mean_length"],
                "timeout_fraction": evaluation["timeout_fraction"],
                "mean_treasures": evaluation["mean_treasures"],
                "mean_traps": evaluation["mean_traps"],
                "policy_digest": policy_digest(result.policy),
                "greedy_prior_actions": prior_greedy,
                "prior_actions_within_tie": prior_in_tie,
                "prior_strictly_preferred": prior_strict,
                "max_value_where_prior_is_greedy": (
                    float(q[np.arange(NUM_STATES), result.policy][
                        (~observed_sa[np.arange(NUM_STATES), result.policy]) & observed
                    ].max())
                    if prior_greedy else None
                ),
                "visited_states": int(observed.sum()),
                "policy_agreement_with_primary": float(
                    np.mean(result.policy[observed] == primary_policy[observed])
                ),
                "planned_states": int(result.states_planned),
                "converged": bool(result.converged),
                "iterations": int(result.iterations),
            },
            "primary": {
                "mean_return": run["evaluation"]["mean_return"],
                "success_rate": run["evaluation"]["success_rate"],
                "mean_length": run["evaluation"]["mean_length"],
                "timeout_fraction": run["evaluation"]["timeout_fraction"],
            },
        })
        print(
            f"  seed {seed:>5} N {n:>6}: primary {run['evaluation']['mean_return']:8.2f} | "
            f"step prior {evaluation['mean_return']:8.2f} | "
            f"success {100 * evaluation['success_rate']:5.1f}% | "
            f"prior picks {prior_greedy}"
        )

    by_n: dict[str, dict[str, Any]] = {}
    for n in SAMPLE_SIZES:
        subset = [r for r in rows if r["n_transitions"] == n]
        if not subset:
            continue
        returns = [r["step_prior"]["mean_return"] for r in subset]
        primary_returns = [r["primary"]["mean_return"] for r in subset]
        success = [r["step_prior"]["success_rate"] for r in subset]
        by_n[str(n)] = {
            "n_seeds": len(subset),
            "episodes_total": int(sum(r["step_prior"]["n_episodes"] for r in subset)),
            "mean_return": float(np.mean(returns)),
            "sd_between_seeds": float(np.std(returns, ddof=1)),
            "min_return": float(np.min(returns)),
            "max_return": float(np.max(returns)),
            "mean_success": float(np.mean(success)),
            "sd_success": float(np.std(success, ddof=1)),
            "pooled_success": float(
                sum(r["step_prior"]["successes"] for r in subset)
                / sum(r["step_prior"]["n_episodes"] for r in subset)
            ),
            "mean_within_policy_sd": float(
                np.mean([r["step_prior"]["sd_return_episodes"] for r in subset])
            ),
            "mean_length": float(np.mean([r["step_prior"]["mean_length"] for r in subset])),
            "mean_timeout_fraction": float(
                np.mean([r["step_prior"]["timeout_fraction"] for r in subset])
            ),
            "primary_mean_return": float(np.mean(primary_returns)),
            "delta_vs_primary": float(np.mean(returns) - np.mean(primary_returns)),
            "delta_vs_primary_sd": float(
                np.std([r["step_prior"]["mean_return"] - r["primary"]["mean_return"] for r in subset], ddof=1)
            ),
            "primary_mean_success": float(np.mean([r["primary"]["success_rate"] for r in subset])),
            "delta_success": float(
                np.mean(success) - np.mean([r["primary"]["success_rate"] for r in subset])
            ),
            "primary_mean_length": float(
                np.mean([r["primary"]["mean_length"] for r in subset])
            ),
            "primary_mean_timeout_fraction": float(
                np.mean([r["primary"]["timeout_fraction"] for r in subset])
            ),
            "greedy_prior_actions": [r["step_prior"]["greedy_prior_actions"] for r in subset],
            "prior_actions_within_tie": [r["step_prior"]["prior_actions_within_tie"] for r in subset],
            "prior_strictly_preferred": [r["step_prior"]["prior_strictly_preferred"] for r in subset],
            "total_prior_strictly_preferred": int(
                sum(r["step_prior"]["prior_strictly_preferred"] for r in subset)
            ),
            "mean_policy_agreement_with_primary": float(
                np.mean([r["step_prior"]["policy_agreement_with_primary"] for r in subset])
            ),
            "all_design_equals_modal": all(r["design_equals_modal"] for r in subset),
            "all_converged": all(r["step_prior"]["converged"] for r in subset),
        }

    return {
        "variant": "step_reward_prior",
        "rule": RULE,
        "not_the_primary_result": True,
        "separate_from_primary_outputs": True,
        "protocol": {
            "datasets": "already saved; no new transitions collected",
            "seeds": list(SEEDS),
            "sample_sizes": list(SAMPLE_SIZES),
            "episodes_per_policy": cfg.EVAL_EPISODES,
            "eval_seed_blocks": list(cfg.EVAL_SEEDS),
            "evaluation_env_seed_rule": "block * 10000 + episode",
            "episode_limit": cfg.MAX_STEPS,
            "success_definition": "goal cell reached within max_steps",
            "gamma": cfg.VI_GAMMA,
            "theta": cfg.VI_THETA,
            "tie_tol": cfg.VI_TIE_TOL,
            "planner": "estimated_model_vi.plan.plan (same as primary)",
        },
        "assumptions": [
            "The reward schedule is a documented design constant (config.py).",
            "An unobserved action in an observed state leaves the state unchanged.",
            "That self-loop pays the ordinary step reward -1, not the mean reward.",
            "A state never seen as a source keeps V = 0 (primary planner unchanged).",
            "The true transition model is never used.",
        ],
        "design_basis": reward_design(),
        "checks": {
            "all_models_valid": all(v["all_passed"] for v in validations),
            "all_plans_converged": all(b["all_converged"] for b in by_n.values()),
            "per_check": {
                name: all(v["checks"][name] for v in validations)
                for name in validations[0]["checks"]
            },
            "design_equals_modal_reward": all(r["design_equals_modal"] for r in rows),
            "planner_input": "EstimatedMDP only",
        },
        "validations": validations,
        "runs": rows,
        "by_sample_size": by_n,
        "wall_time_s": round(time.perf_counter() - started, 2),
    }


def _primary_policy(run: dict[str, Any]) -> np.ndarray:
    path = EXTENSION_DIR.parent.parent / run["policy_file"]
    with np.load(path) as data:
        return np.asarray(data["policy"], dtype=np.int32)


# ══════════════════════════════════════════════════════════════
# 4. Comparison and markdown
# ══════════════════════════════════════════════════════════════

def compare_with_earlier_variants(results: dict[str, Any]) -> dict[str, Any]:
    path = SENS_DIR / "sensitivity_results.json"
    if not path.exists():
        return {"available": False}
    earlier = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"available": True, "by_sample_size": {}}
    for n, entry in results["by_sample_size"].items():
        old = earlier["by_sample_size"].get(n)
        if not old:
            continue
        out["by_sample_size"][n] = {
            "step_prior": entry["mean_return"],
            "primary": old["primary_return"],
            "modal_prior": old["modal_return"],
            "absorbing_unknown": old["absorbing_return"],
            "restricted_policy": old["restricted_return"],
            "step_equals_modal": abs(entry["mean_return"] - old["modal_return"]) < 1e-9,
        }
    out["note"] = (
        "The modal prior re-estimates the step reward from the data; the step "
        "prior takes it from the documented schedule. Both give the same policy."
    )
    return out


def write_markdown(results: dict[str, Any], comparison: dict[str, Any]) -> Path:
    rows = []
    for n in [str(n) for n in SAMPLE_SIZES if str(n) in results["by_sample_size"]]:
        e = results["by_sample_size"][n]
        rows.append([
            n, f"{e['mean_return']:.2f}", f"± {e['sd_between_seeds']:.2f}",
            f"{100 * e['mean_success']:.1f}%", f"{e['mean_length']:.1f}",
            f"{100 * e['mean_timeout_fraction']:.1f}%",
            f"{e['primary_mean_length']:.1f}",
            f"{e['primary_mean_return']:.2f}", f"{e['delta_vs_primary']:+.2f}",
            f"{100 * e['mean_policy_agreement_with_primary']:.1f}%",
            f"{sum(e['prior_strictly_preferred'])}",
            f"{sum(e['greedy_prior_actions'])}",
        ])

    cmp_rows = []
    if comparison.get("available"):
        for n in [str(n) for n in SAMPLE_SIZES if str(n) in comparison["by_sample_size"]]:
            c = comparison["by_sample_size"][n]
            cmp_rows.append([
                n, f"{c['primary']:.2f}", f"{c['step_prior']:.2f}",
                f"{c['modal_prior']:.2f}", f"{c['absorbing_unknown']:.2f}",
                f"{c['restricted_policy']:.2f}",
            ])

    validation = results["checks"]["per_check"]
    validation_rows = "\n".join(
        f"| `{name}` | {'pass' if ok else 'FAIL'} |" for name, ok in validation.items()
    )

    text = f"""# EM-VI — step-reward prior variant (sensitivity only)

Separate from `results/` and from the earlier sensitivity files.  No transition
was collected again and no primary number was changed.

## Why the step reward is a defensible prior

The reward schedule is a published design constant, not an estimated quantity:

| Event | Reward | Source |
|---|---|---|
| Goal (terminal) | +{results['design_basis']['config_values']['goal']:.0f} | `config.REWARD_GOAL` |
| Treasure | +{results['design_basis']['config_values']['treasure']:.0f} | `config.REWARD_TREASURE` |
| Trap | {results['design_basis']['config_values']['trap']:.0f} | `config.REWARD_TRAP` |
| Ordinary move | {results['design_basis']['config_values']['step']:.0f} | `config.REWARD_STEP` |

The environment pays the ordinary move reward on every non-event move,
including a blocked move.  `config.py` is the single source: the environment
reads the same numbers (`consistent = {results['design_basis']['consistent']}`).
The step reward is also the most frequent reward in the sampled data in every
run (`design_equals_modal = {results['checks']['design_equals_modal_reward']}`),
so the design value and the data agree.  The variant therefore uses known
design information for the *unobserved* pairs only, and keeps every observed
transition and reward estimate unchanged.

## Results (same datasets, seeds, budgets and 500 evaluation episodes)

| N | Mean return | SD (seeds) | Success | Mean length | Timeout | Primary length | Primary | Delta | Policy agreement | Prior strictly better | Prior picked |
|---|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in rows)}

"Prior strictly better" counts visited states where the unobserved-pair prior
has a strictly higher value (outside the tie window) than every observed
action.  "Prior picked" counts visited states where the seeded tie-break chose
an unobserved action; with the step reward these are ties at the value floor,
not an incentive.  "Policy agreement" compares the action with the primary
policy on visited states.

## Comparison with the earlier sensitivity variants

| N | Primary | Step prior | Modal prior | Absorbing unknown | Restricted policy |
|---|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in cmp_rows) if cmp_rows else '_earlier results not found_'}

## Validation of the estimated model

| Check | Result |
|---|---|
{validation_rows}

The planner receives an `EstimatedMDP` only; `plan()` raises `TypeError` for
anything else.  No true transition model is read during estimation or
planning.

## Limitations

* Unknown non-goal states still keep V = 0.  The planner only updates states
  that carry an estimate, so this optimism remains.
* The self-loop for an unobserved action is still an assumption, not data.
* The step reward is a design constant; if the reward schedule changes the
  constant must change with it.
"""
    path = OUT_DIR / "STEP_REWARD_PRIOR.md"
    path.write_text(text, encoding="utf-8")
    return path


def run() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("step-reward prior variant")
    results = run_variant()
    results["comparison"] = compare_with_earlier_variants(results)
    (OUT_DIR / "step_reward_prior_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    write_markdown(results, results["comparison"])
    print(f"Wrote {OUT_DIR}")
    return results


if __name__ == "__main__":
    run()
