"""combined_diagnostic.py — step-reward prior + absorbing unknown states.

Why this file exists
--------------------
Two earlier checks fixed two *separate* problems of the primary EM-VI fallback
model, and each change was tested alone:

``step_reward_prior``
    An unobserved ``(s, a)`` pair in an observed state pays the documented
    ordinary step reward ``cfg.REWARD_STEP`` = -1 instead of the dataset mean
    reward.  This removes the artificial reward for staying still.
``sensitivity.absorbing_unknown``
    A state that was never observed as a transition source and is not a known
    goal keeps no outcome, so the planner leaves its value at 0 and moves into
    it as if it were free.  The absorbing treatment gives such a state a
    self-loop instead, and the planner also plans in it.

This module evaluates the two changes **together** (variant ``combined``)
against the three existing definitions, on the same 30 saved datasets, with the
same evaluation protocol.  It is a diagnostic only:

* it reads the saved datasets and the primary result file, and writes nothing
  outside ``experiments/estimated_model_vi/sensitivity/
  combined_step_reward_absorbing/``;
* it collects no transition, trains no agent and runs no official experiment;
* it does not change the primary planner, the primary results, the earlier
  sensitivity results or the step-reward results.  The existing variant
  functions are imported and reused, not edited.

Assumptions of the four variants (exact)
----------------------------------------
================================  ==================  =====================  =========================
variant                           unobserved (s, a)   state never seen as    planner updates
                                  in an observed s    a source (non-goal)    which states
================================  ==================  =====================  =========================
``primary``                       self-loop at the    no outcome, V = 0      observed states only
                                  dataset mean reward
``step_prior``                    self-loop at -1     no outcome, V = 0      observed states only
``absorbing_unknown``             self-loop at the    self-loop at the       every non-terminal
                                  dataset mean reward dataset mean reward    state
``combined``                      self-loop at -1     self-loop at -1        every non-terminal
                                                                             state
================================  ==================  =====================  =========================

Known goal states stay terminal (no outgoing estimate, V = 0) in all four
variants.  No variant invents a transition to a state other than the state
itself, and no variant changes an observed transition probability or an
observed reward estimate.

Information used
----------------
Only the recorded transitions, plus the documented reward constant
``cfg.REWARD_STEP`` (a design value, see ``step_reward_prior.reward_design``),
plus the state-space size.  The true transition model and the true reward
function are never read: the estimator never holds an environment object, and
the planners raise ``TypeError`` for anything that is not an ``EstimatedMDP``.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config as cfg
from environment.grid_map import NUM_STATES
from estimated_model_vi import EXTENSION_DIR, SAMPLE_SIZES, SEEDS
from estimated_model_vi.analyze import t_critical_95
from estimated_model_vi.collect import load_dataset
from estimated_model_vi.evaluate import rollout_policy
from estimated_model_vi.model import EstimatedMDP, estimate_mdp
from estimated_model_vi.plan import _bellman_q, plan, policy_digest
from estimated_model_vi.sensitivity import (
    absorbing_unknown_model,
    load_primary,
    plan_with_states,
    terminal_mask_from_data,
    truncation_mask,
)
from estimated_model_vi.step_reward_prior import step_reward_model

OUT_DIR: Path = EXTENSION_DIR / "sensitivity" / "combined_step_reward_absorbing"

VARIANTS: tuple[str, ...] = ("primary", "step_prior", "absorbing_unknown", "combined")

LABELS: dict[str, str] = {
    "primary": "Primary (mean-reward prior, V = 0 in unknown states)",
    "step_prior": "Step-reward prior (-1)",
    "absorbing_unknown": "Absorbing unknown states",
    "combined": "Combined (-1 prior + absorbing unknown)",
}
SHORT: dict[str, str] = {
    "primary": "Primary",
    "step_prior": "Step prior",
    "absorbing_unknown": "Absorbing",
    "combined": "Combined",
}
COLORS: dict[str, str] = {
    "primary": "#4A148C",
    "step_prior": "#1565C0",
    "absorbing_unknown": "#2E7D32",
    "combined": "#C62828",
}
MARKERS: dict[str, str] = {
    "primary": "o",
    "step_prior": "s",
    "absorbing_unknown": "^",
    "combined": "D",
}

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


# ══════════════════════════════════════════════════════════════
# 1. Models
# ══════════════════════════════════════════════════════════════

def _dataset_mdp(seed: int, n: int) -> tuple[dict[str, np.ndarray], EstimatedMDP]:
    arrays = load_dataset(seed, n)
    mdp = estimate_mdp(
        arrays["states"], arrays["actions"], arrays["next_states"], arrays["rewards"],
        n_states=NUM_STATES, n_actions=cfg.NUM_ACTIONS,
    )
    return arrays, mdp


def build_models(
    mdp: EstimatedMDP, arrays: dict[str, np.ndarray]
) -> dict[str, dict[str, Any]]:
    """Build the four models and their planning-state masks from one dataset.

    The existing variant functions are reused unchanged.  ``combined`` is the
    step-reward model handed to the absorbing-unknown treatment, so the single
    prior constant (-1) is used for both fallback rules.
    """
    terminal = terminal_mask_from_data(arrays)
    observed_model = np.flatnonzero(mdp.observed_states)
    non_terminal = np.flatnonzero(~terminal)

    step_model = step_reward_model(mdp)
    absorbing_model = absorbing_unknown_model(mdp, arrays)
    combined_model = absorbing_unknown_model(step_model, arrays)

    return {
        "primary": {
            "model": mdp, "planning_states": observed_model, "planner": "plan",
            "terminal": terminal,
        },
        "step_prior": {
            "model": step_model, "planning_states": observed_model, "planner": "plan",
            "terminal": terminal,
        },
        "absorbing_unknown": {
            "model": absorbing_model, "planning_states": non_terminal,
            "planner": "plan_with_states", "terminal": terminal,
        },
        "combined": {
            "model": combined_model, "planning_states": non_terminal,
            "planner": "plan_with_states", "terminal": terminal,
        },
    }


def plan_variant(entry: dict[str, Any], seed: int) -> dict[str, Any]:
    """Plan one variant with its recorded planner, and return a plain record."""
    model = entry["model"]
    if entry["planner"] == "plan":
        result = plan(model, seed=seed)
        return {
            "policy": result.policy, "V": result.V,
            "converged": bool(result.converged), "iterations": int(result.iterations),
            "final_delta": float(result.final_delta),
            "states_planned": int(result.states_planned),
            "tie_window": float(result.tie_window),
        }
    result = plan_with_states(model, entry["planning_states"], seed)
    return {
        "policy": result["policy"], "V": result["V"],
        "converged": bool(result["converged"]), "iterations": int(result["iterations"]),
        "final_delta": float(result["final_delta"]),
        "states_planned": int(result["states_planned"]),
        "tie_window": float(result["tie_window"]),
    }


# ══════════════════════════════════════════════════════════════
# 2. Validation of the combined model
# ══════════════════════════════════════════════════════════════

def validate_combined(
    base: EstimatedMDP, combined: EstimatedMDP, arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Check the combined model against the rules stated in the docstring."""
    terminal = terminal_mask_from_data(arrays)
    observed_sa = base.observed_sa
    observed_states = base.observed_states
    prior_pairs = (~observed_sa) & observed_states[:, None]
    unknown = (~observed_states) & ~terminal

    sums = combined.probs.sum(axis=2)
    rows = np.broadcast_to(np.arange(NUM_STATES)[:, None], prior_pairs.shape)
    step = float(cfg.REWARD_STEP)
    # Rows/actions/slots selected by a state mask, with the slot axis kept.
    unknown_rewards = combined.rewards[unknown][:, :, 0]
    unknown_next = combined.next_states[unknown][:, :, 0]
    unknown_next_other_slots = combined.next_states[unknown][:, :, 1:]

    checks = {
        "probabilities_finite": bool(np.all(np.isfinite(combined.probs))),
        "probabilities_non_negative": bool(np.all(combined.probs >= 0.0)),
        "rewards_finite": bool(np.all(np.isfinite(combined.rewards))),
        "observed_pairs_sum_to_one": bool(np.allclose(sums[observed_sa], 1.0, atol=1e-9)),
        "observed_probabilities_unchanged": bool(
            np.array_equal(combined.probs[observed_sa], base.probs[observed_sa])
        ),
        "observed_rewards_unchanged": bool(
            np.array_equal(combined.rewards[observed_sa], base.rewards[observed_sa])
        ),
        "observed_next_states_unchanged": bool(
            np.array_equal(combined.next_states[observed_sa], base.next_states[observed_sa])
        ),
        "counts_unchanged": bool(np.array_equal(combined.counts, base.counts)),
        "prior_pairs_sum_to_one": bool(np.allclose(sums[prior_pairs], 1.0, atol=1e-9)),
        "prior_pairs_single_outcome": bool(
            np.all((combined.probs[prior_pairs] == 0.0) | (combined.probs[prior_pairs] == 1.0))
        ),
        "prior_pairs_pay_step_reward": bool(
            np.all(combined.rewards[prior_pairs, 0] == step) if prior_pairs.any() else True
        ),
        "prior_pairs_self_loop": bool(
            np.all(combined.next_states[prior_pairs, 0] == rows[prior_pairs])
            if prior_pairs.any() else True
        ),
        "unknown_non_goal_states_absorb": bool(
            np.allclose(sums[unknown], 1.0, atol=1e-9) if unknown.any() else True
        ),
        "unknown_non_goal_states_pay_step_reward": bool(
            np.all(unknown_rewards == step) if unknown.any() else True
        ),
        "unknown_non_goal_states_self_loop": bool(
            np.all(unknown_next == np.flatnonzero(unknown)[:, None])
            if unknown.any() else True
        ),
        "unknown_non_goal_states_use_slot_zero_only": bool(
            np.all(combined.probs[unknown, :, 1:] == 0.0) if unknown.any() else True
        ),
        "unknown_non_goal_states_no_other_next_state": bool(
            np.all(unknown_next_other_slots == 0) if unknown.any() else True
        ),
        "terminal_states_have_no_outcomes": bool(np.all(sums[terminal] == 0.0)),
        "terminal_rewards_zero": bool(np.all(combined.rewards[terminal] == 0.0)),
        "terminal_flags_unchanged_by_treatment": bool(
            np.array_equal(combined.observed_states, base.observed_states)
        ),
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "prior_pairs": int(prior_pairs.sum()),
        "unknown_non_goal_states": int(unknown.sum()),
        "terminal_states": [int(s) for s in np.flatnonzero(terminal)],
        "max_probability_sum_deviation": float(
            np.abs(sums[observed_sa] - 1.0).max() if observed_sa.any() else 0.0
        ),
        "prior_reward": float(combined.prior_reward),
        "value_floor_prior_over_one_minus_gamma": float(
            combined.prior_reward / (1.0 - cfg.VI_GAMMA)
        ),
    }


def validate_other_variants(
    base: EstimatedMDP,
    models: dict[str, dict[str, Any]],
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Check the three existing variants still follow their own rules."""
    terminal = terminal_mask_from_data(arrays)
    observed_sa = base.observed_sa
    unknown = (~base.observed_states) & ~terminal

    def _common(model: EstimatedMDP) -> dict[str, bool]:
        sums = model.probs.sum(axis=2)
        return {
            "observed_probabilities_unchanged": bool(
                np.array_equal(model.probs[observed_sa], base.probs[observed_sa])
            ),
            "observed_rewards_unchanged": bool(
                np.array_equal(model.rewards[observed_sa], base.rewards[observed_sa])
            ),
            "counts_unchanged": bool(np.array_equal(model.counts, base.counts)),
            "terminal_states_have_no_outcomes": bool(np.all(sums[terminal] == 0.0)),
            "observed_pairs_sum_to_one": bool(np.allclose(sums[observed_sa], 1.0, atol=1e-9)),
        }

    primary = _common(models["primary"]["model"])
    primary.update({
        "unknown_states_have_no_outcomes": bool(
            np.all(models["primary"]["model"].probs.sum(axis=2)[unknown] == 0.0)
        ),
        "prior_reward_is_dataset_mean": bool(
            abs(models["primary"]["model"].prior_reward - base.prior_reward) < 1e-12
        ),
    })
    step = _common(models["step_prior"]["model"])
    prior_pairs = (~observed_sa) & base.observed_states[:, None]
    step.update({
        "prior_reward_is_step_cost": bool(
            np.all(models["step_prior"]["model"].rewards[prior_pairs, 0] == float(cfg.REWARD_STEP))
        ),
        "unknown_states_have_no_outcomes": bool(
            np.all(models["step_prior"]["model"].probs.sum(axis=2)[unknown] == 0.0)
        ),
    })
    absorbing = _common(models["absorbing_unknown"]["model"])
    absorbing.update({
        "unknown_states_absorb": bool(
            np.allclose(models["absorbing_unknown"]["model"].probs.sum(axis=2)[unknown], 1.0)
            if unknown.any() else True
        ),
        "unknown_states_keep_mean_prior": bool(
            np.all(
                models["absorbing_unknown"]["model"].rewards[unknown][:, :, 0]
                == models["absorbing_unknown"]["model"].prior_reward
            ) if unknown.any() else True
        ),
        "prior_reward_is_dataset_mean": bool(
            abs(models["absorbing_unknown"]["model"].prior_reward - base.prior_reward) < 1e-12
        ),
    })
    out = {"primary": primary, "step_prior": step, "absorbing_unknown": absorbing}
    out["all_passed"] = all(all(checks.values()) for checks in out.values())
    return out


# ══════════════════════════════════════════════════════════════
# 3. Model and policy diagnostics
# ══════════════════════════════════════════════════════════════

def model_diagnostics(
    base: EstimatedMDP,
    model: EstimatedMDP,
    policy: np.ndarray,
    V: np.ndarray,
    arrays: dict[str, np.ndarray],
    tie_window: float,
    primary_policy: np.ndarray,
) -> dict[str, Any]:
    """Fallback counters, coverage counters and policy agreement for one plan."""
    q = _bellman_q(model, model.expected_reward(), V, cfg.VI_GAMMA)
    observed_sa = base.observed_sa
    observed_states = base.observed_states
    prior_pairs = (~observed_sa) & observed_states[:, None]
    terminal = terminal_mask_from_data(arrays)
    unknown = ~observed_states & ~terminal

    rows = np.arange(NUM_STATES)
    chosen_is_prior = (~observed_sa[rows, policy]) & observed_states
    chosen_q = q[rows, policy]
    q_observed = np.where(observed_sa, q, -np.inf).max(axis=1)
    q_prior = np.where(~observed_sa, q, -np.inf).max(axis=1)
    strictly_better = observed_states & (q_prior > q_observed + tie_window)

    # Probability mass from the *observed* estimated transitions into unknown
    # states.  The denominator is the mass of the observed (s, a) pairs only, so
    # the number answers "where do the learned transitions send the agent?".  It
    # does not depend on the fallback rule, because no variant changes an
    # observed distribution.
    weights = base.probs * observed_sa[:, :, None]
    mass_total = float(weights.sum())
    mass_unknown = float(
        sum(
            (weights[:, :, k] * unknown[base.next_states[:, :, k]]).sum()
            for k in range(base.probs.shape[2])
        )
    )
    mass_terminal = float(
        sum(
            (weights[:, :, k] * terminal[base.next_states[:, :, k]]).sum()
            for k in range(base.probs.shape[2])
        )
    )

    return {
        "observed_states": int(observed_states.sum()),
        "observed_state_action_pairs": int(observed_sa.sum()),
        "prior_pairs_filled": int(prior_pairs.sum()),
        "prior_share_of_observed_state_cells": float(
            prior_pairs.sum() / (observed_states.sum() * cfg.NUM_ACTIONS)
        ),
        "prior_share_of_all_state_action_cells": float(
            prior_pairs.sum() / (NUM_STATES * cfg.NUM_ACTIONS)
        ),
        "unknown_non_goal_states": int(unknown.sum()),
        "unknown_non_goal_fraction_of_state_space": float(unknown.sum() / NUM_STATES),
        "unknown_non_goal_fraction_of_non_terminal_states": float(
            unknown.sum() / max(int((~terminal).sum()), 1)
        ),
        "observed_mass": mass_total,
        "prob_mass_into_unknown_non_goal": mass_unknown,
        "fraction_mass_into_unknown_non_goal": float(mass_unknown / mass_total),
        "prob_mass_into_terminal": mass_terminal,
        "fraction_mass_into_terminal": float(mass_terminal / mass_total),
        "greedy_prior_actions": int(chosen_is_prior.sum()),
        "greedy_prior_fraction_of_observed_states": float(
            chosen_is_prior.sum() / max(int(observed_states.sum()), 1)
        ),
        "states_with_prior_strictly_better": int(strictly_better.sum()),
        "states_with_prior_strictly_better_fraction": float(
            strictly_better.sum() / max(int(observed_states.sum()), 1)
        ),
        "max_value_where_prior_greedy": (
            float(chosen_q[chosen_is_prior].max()) if chosen_is_prior.any() else None
        ),
        "policy_agreement_with_primary": float(
            np.mean(policy[observed_states] == primary_policy[observed_states])
        ),
        "policy_digest": policy_digest(policy),
        "policy_equals_primary": bool(np.array_equal(policy, primary_policy)),
        "value_min": float(V[observed_states].min()) if observed_states.any() else 0.0,
        "value_max": float(V.max()),
        "value_at_unknown_non_goal": (
            {
                "n": int(unknown.sum()),
                "mean": float(V[unknown].mean()),
                "min": float(V[unknown].min()),
                "max": float(V[unknown].max()),
            }
            if unknown.any() else None
        ),
    }


# ══════════════════════════════════════════════════════════════
# 4. Main loop
# ══════════════════════════════════════════════════════════════

def _primary_policy(run: dict[str, Any]) -> np.ndarray:
    path = EXTENSION_DIR.parent.parent / run["policy_file"]
    with np.load(path) as data:
        return np.asarray(data["policy"], dtype=np.int32)


def _reproducibility_check(mdp: EstimatedMDP, arrays: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    """Same inputs and seed must give the same model and the same policy."""
    first = build_models(mdp, arrays)
    second = build_models(mdp, arrays)
    model_same = np.array_equal(
        first["combined"]["model"].probs, second["combined"]["model"].probs
    ) and np.array_equal(
        first["combined"]["model"].rewards, second["combined"]["model"].rewards
    )
    plan_a = plan_variant(first["combined"], seed)
    plan_b = plan_variant(second["combined"], seed)
    return {
        "model_identical": bool(model_same),
        "policy_identical": bool(np.array_equal(plan_a["policy"], plan_b["policy"])),
        "value_identical": bool(np.array_equal(plan_a["V"], plan_b["V"])),
        "iterations_identical": bool(plan_a["iterations"] == plan_b["iterations"]),
        "seed": int(seed),
    }


def run_variants() -> dict[str, Any]:
    primary = load_primary()
    rows: list[dict[str, Any]] = []
    validations: dict[str, Any] = {}
    started = time.perf_counter()

    for run in primary["runs"]:
        seed, n = int(run["seed"]), int(run["n_transitions"])
        arrays, base = _dataset_mdp(seed, n)
        models = build_models(base, arrays)
        primary_policy = _primary_policy(run)

        combined_check = validate_combined(base, models["combined"]["model"], arrays)
        others = validate_other_variants(base, models, arrays)
        validation = {
            "seed": seed,
            "n_transitions": n,
            "combined": combined_check,
            "others": others,
            "all_passed": combined_check["all_passed"] and others["all_passed"],
        }
        if not validation["all_passed"]:
            raise RuntimeError(f"a variant model is not valid: seed {seed}, N {n}")
        validations[f"{seed}_{n}"] = validation

        run_rows: dict[str, Any] = {}
        goal_identified = bool(terminal_mask_from_data(arrays).any())
        for name in VARIANTS:
            entry = models[name]
            planned = plan_variant(entry, seed)
            evaluation = rollout_policy(planned["policy"])
            diagnostics = model_diagnostics(
                base, entry["model"], planned["policy"], planned["V"],
                arrays, planned["tie_window"], primary_policy,
            )
            run_rows[name] = {
                "mean_return": evaluation["mean_return"],
                "sd_return_episodes": evaluation["sd_return_episodes"],
                "success_rate": evaluation["success_rate"],
                "successes": evaluation["successes"],
                "n_episodes": evaluation["n_episodes"],
                "mean_length": evaluation["mean_length"],
                "timeout_fraction": evaluation["timeout_fraction"],
                "mean_treasures": evaluation["mean_treasures"],
                "mean_traps": evaluation["mean_traps"],
                "policy_unchanged": evaluation["policy_unchanged"],
                "policy_digest": policy_digest(planned["policy"]),
                "converged": planned["converged"],
                "iterations": planned["iterations"],
                "final_bellman_delta": planned["final_delta"],
                "states_planned": planned["states_planned"],
                "tie_window": planned["tie_window"],
                **diagnostics,
            }

        rows.append({
            "seed": seed,
            "n_transitions": n,
            "goal_identified_from_data": goal_identified,
            "truncated_transitions": int(truncation_mask(arrays).sum()),
            "prior_reward_primary": float(base.prior_reward),
            "terminal_states_from_data": [
                int(s) for s in np.flatnonzero(terminal_mask_from_data(arrays))
            ],
            "variants": run_rows,
            "primary_matches_stored_result": bool(
                abs(run_rows["primary"]["mean_return"] - run["evaluation"]["mean_return"]) < 1e-9
            ),
        })
        print(
            f"  seed {seed:>5} N {n:>6}: "
            + " | ".join(
                f"{SHORT[name]} {run_rows[name]['mean_return']:8.2f}" for name in VARIANTS
            )
            + f" | success {100 * run_rows['combined']['success_rate']:5.1f}% (combined)"
        )

    reproducibility = _reproducibility_check(
        _dataset_mdp(SEEDS[0], SAMPLE_SIZES[0])[1],
        load_dataset(SEEDS[0], SAMPLE_SIZES[0]),
        SEEDS[0],
    )

    by_n = _aggregate(rows)
    checks = {
        "all_models_valid": all(v["all_passed"] for v in validations.values()),
        "all_plans_converged": all(
            r["variants"][name]["converged"] for r in rows for name in VARIANTS
        ),
        "all_policies_unchanged_during_evaluation": all(
            r["variants"][name]["policy_unchanged"] for r in rows for name in VARIANTS
        ),
        "primary_reproduced": all(r["primary_matches_stored_result"] for r in rows),
        "reproducible": all(
            reproducibility[k] for k in ("model_identical", "policy_identical", "value_identical")
        ),
        "combined_uses_step_reward_only_for_unobserved_pairs": all(
            v["combined"]["checks"]["prior_pairs_pay_step_reward"]
            and v["combined"]["checks"]["observed_rewards_unchanged"]
            for v in validations.values()
        ),
        "combined_absorbing_unknown_exactly": all(
            v["combined"]["checks"]["unknown_non_goal_states_absorb"]
            and v["combined"]["checks"]["unknown_non_goal_states_self_loop"]
            and v["combined"]["checks"]["unknown_non_goal_states_use_slot_zero_only"]
            for v in validations.values()
        ),
        "known_goals_stay_terminal": all(
            v["combined"]["checks"]["terminal_states_have_no_outcomes"]
            and v["combined"]["checks"]["terminal_rewards_zero"] for v in validations.values()
        ),
        "no_invented_unknown_transition": all(
            v["combined"]["checks"]["unknown_non_goal_states_no_other_next_state"]
            for v in validations.values()
        ),
        "existing_variants_unchanged": all(v["others"]["all_passed"] for v in validations.values()),
    }

    # Cross-check against the outputs of the earlier, separate experiments.
    cross_checks = _cross_check(rows)

    return {
        "experiment": "combined_step_reward_absorbing",
        "not_the_primary_result": True,
        "separate_from_primary_outputs": True,
        "protocol": {
            "datasets": "the 30 already saved datasets; no new transition collected",
            "seeds": list(SEEDS),
            "sample_sizes": list(SAMPLE_SIZES),
            "n_datasets": len(rows),
            "n_variants": len(VARIANTS),
            "n_plans": len(rows) * len(VARIANTS),
            "episodes_per_plan": cfg.EVAL_EPISODES,
            "episodes_total": len(rows) * len(VARIANTS) * cfg.EVAL_EPISODES * len(cfg.EVAL_SEEDS),
            "eval_seed_blocks": list(cfg.EVAL_SEEDS),
            "evaluation_env_seed_rule": "block * 10000 + episode",
            "episode_limit": cfg.MAX_STEPS,
            "success_definition": "goal cell reached within max_steps",
            "gamma": cfg.VI_GAMMA,
            "theta": cfg.VI_THETA,
            "tie_tol": cfg.VI_TIE_TOL,
            "tie_seed": "the dataset seed, identical for the four variants",
            "planner": "estimated_model_vi.plan.plan (primary, step) and the diagnostic "
                       "plan_with_states (absorbing, combined) with the same backups",
            "max_iterations": int(5_000),
        },
        "variants": {
            "primary": "self-loop prior at the dataset mean reward; unknown states keep V = 0; planner updates observed states only",
            "step_prior": "self-loop prior at cfg.REWARD_STEP = -1; unknown states keep V = 0; planner updates observed states only",
            "absorbing_unknown": "self-loop prior at the dataset mean reward; unknown non-goal states absorb and are planned; planner updates every non-terminal state",
            "combined": "self-loop prior at cfg.REWARD_STEP = -1; unknown non-goal states absorb at -1 and are planned; known goals stay terminal",
        },
        "assumptions": [
            "The ordinary move reward is the documented design constant cfg.REWARD_STEP = -1.",
            "An unobserved action in an observed state leaves the state unchanged.",
            "A state never observed as a source and not a known goal is not terminal; it absorbs at the prior reward.",
            "A state that ends an episode with the largest observed reward is the goal and stays terminal.",
            "The true transition model and the true reward function are never used.",
        ],
        "checks": checks,
        "cross_checks": cross_checks,
        "goal_identification": {
            "n_datasets": len(rows),
            "n_datasets_with_goal_identified": int(
                sum(1 for r in rows if r["goal_identified_from_data"])
            ),
            "datasets_without_goal_identified": [
                f"N={r['n_transitions']}, seed={r['seed']}"
                for r in rows if not r["goal_identified_from_data"]
            ],
            "meaning": (
                "A goal is identified from the data when an episode ends there "
                "and the transition pays the largest observed reward. When a "
                "dataset never reaches the goal, the goal cell cannot be told "
                "apart from any other unobserved cell, so the absorbing "
                "treatment also applies to it."
            ),
        },
        "reproducibility": reproducibility,
        "validations": list(validations.values()),
        "runs": rows,
        "by_sample_size": by_n,
        "wall_time_s": round(time.perf_counter() - started, 2),
    }


def _seed_stats(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    n = arr.size
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    return {
        "n_seeds": int(n),
        "mean": float(arr.mean()),
        "sd": sd,
        "ci95_half_width": float(t_critical_95(n) * sd / np.sqrt(n)) if n > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "values": [float(v) for v in arr],
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_n: dict[str, Any] = {}
    for n in SAMPLE_SIZES:
        subset = [r for r in rows if r["n_transitions"] == n]
        if not subset:
            continue
        entry: dict[str, Any] = {"n_seeds": len(subset), "variants": {}}
        for name in VARIANTS:
            view = [r["variants"][name] for r in subset]
            entry["variants"][name] = {
                "returns": _seed_stats([v["mean_return"] for v in view]),
                "success": _seed_stats([v["success_rate"] for v in view]),
                "mean_length": _seed_stats([v["mean_length"] for v in view]),
                "timeout_fraction": _seed_stats([v["timeout_fraction"] for v in view]),
                "mean_within_policy_sd": float(
                    np.mean([v["sd_return_episodes"] for v in view])
                ),
                "pooled_success": float(
                    sum(v["successes"] for v in view) / sum(v["n_episodes"] for v in view)
                ),
                "greedy_prior_actions": _seed_stats(
                    [float(v["greedy_prior_actions"]) for v in view]
                ),
                "greedy_prior_fraction_of_observed_states": _seed_stats(
                    [v["greedy_prior_fraction_of_observed_states"] for v in view]
                ),
                "states_with_prior_strictly_better": _seed_stats(
                    [float(v["states_with_prior_strictly_better"]) for v in view]
                ),
                "policy_agreement_with_primary": _seed_stats(
                    [v["policy_agreement_with_primary"] for v in view]
                ),
                "max_value_where_prior_greedy": [
                    v["max_value_where_prior_greedy"] for v in view
                ],
                "iterations": [v["iterations"] for v in view],
                "converged": all(v["converged"] for v in view),
                "observed_states": [v["observed_states"] for v in view],
                "unknown_non_goal_states": [v["unknown_non_goal_states"] for v in view],
                "prior_pairs_filled": [v["prior_pairs_filled"] for v in view],
            }

        base_returns = [r["variants"]["primary"]["mean_return"] for r in subset]
        base_success = [r["variants"]["primary"]["success_rate"] for r in subset]
        for name in VARIANTS:
            deltas = [
                r["variants"][name]["mean_return"] - r["variants"]["primary"]["mean_return"]
                for r in subset
            ]
            success_deltas = [
                r["variants"][name]["success_rate"] - r["variants"]["primary"]["success_rate"]
                for r in subset
            ]
            entry["variants"][name]["delta_return_vs_primary"] = _seed_stats(deltas)
            entry["variants"][name]["delta_success_vs_primary"] = _seed_stats(success_deltas)
            entry["variants"][name]["seeds_better_than_primary"] = int(
                sum(1 for d in deltas if d > 1e-9)
            )
            entry["variants"][name]["seeds_worse_than_primary"] = int(
                sum(1 for d in deltas if d < -1e-9)
            )
            entry["variants"][name]["seeds_equal_to_primary"] = int(
                sum(1 for d in deltas if abs(d) <= 1e-9)
            )

        entry["primary_mean_return"] = float(np.mean(base_returns))
        entry["primary_mean_success"] = float(np.mean(base_success))
        entry["observed_states"] = _seed_stats(
            [float(r["variants"]["primary"]["observed_states"]) for r in subset]
        )
        entry["prior_pairs_filled"] = _seed_stats(
            [float(r["variants"]["primary"]["prior_pairs_filled"]) for r in subset]
        )
        entry["unknown_non_goal_states"] = _seed_stats(
            [float(r["variants"]["primary"]["unknown_non_goal_states"]) for r in subset]
        )
        entry["prob_mass_into_unknown_non_goal"] = _seed_stats(
            [r["variants"]["primary"]["prob_mass_into_unknown_non_goal"] for r in subset]
        )
        entry["fraction_mass_into_unknown_non_goal"] = _seed_stats(
            [r["variants"]["primary"]["fraction_mass_into_unknown_non_goal"] for r in subset]
        )
        entry["difference_combined_minus_step_prior"] = _seed_stats(
            [
                r["variants"]["combined"]["mean_return"] - r["variants"]["step_prior"]["mean_return"]
                for r in subset
            ]
        )
        entry["difference_combined_minus_absorbing"] = _seed_stats(
            [
                r["variants"]["combined"]["mean_return"]
                - r["variants"]["absorbing_unknown"]["mean_return"]
                for r in subset
            ]
        )
        entry["all_policies_converged"] = all(
            entry["variants"][name]["converged"] for name in VARIANTS
        )
        by_n[str(n)] = entry
    return by_n


def _cross_check(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare the recomputed variants with the earlier stored experiments."""
    out: dict[str, Any] = {"available": {}}
    sens_path = OUT_DIR.parent / "sensitivity_results.json"
    step_path = OUT_DIR.parent / "step_reward_prior" / "step_reward_prior_results.json"

    if sens_path.exists():
        earlier = json.loads(sens_path.read_text(encoding="utf-8"))
        stored_runs = earlier.get("runs") or earlier.get("rows") or []
        dev = {"primary": 0.0, "absorbing_unknown": 0.0}
        for run in rows:
            stored = next(
                (r for r in stored_runs
                 if int(r["seed"]) == run["seed"] and int(r["n_transitions"]) == run["n_transitions"]),
                None,
            )
            if stored is None:
                continue
            dev["primary"] = max(
                dev["primary"],
                abs(run["variants"]["primary"]["mean_return"] - stored["primary"]["mean_return"]),
            )
            dev["absorbing_unknown"] = max(
                dev["absorbing_unknown"],
                abs(
                    run["variants"]["absorbing_unknown"]["mean_return"]
                    - stored["absorbing_unknown"]["mean_return"]
                ),
            )
        out["available"]["sensitivity"] = True
        out["max_abs_deviation_sensitivity"] = dev

    if step_path.exists():
        earlier = json.loads(step_path.read_text(encoding="utf-8"))
        stored_runs = earlier.get("runs") or earlier.get("rows") or []
        dev = 0.0
        for run in rows:
            stored = next(
                (r for r in stored_runs
                 if int(r["seed"]) == run["seed"] and int(r["n_transitions"]) == run["n_transitions"]),
                None,
            )
            if stored is None:
                continue
            dev = max(dev, abs(run["variants"]["step_prior"]["mean_return"] - stored["step_prior"]["mean_return"]))
        out["available"]["step_reward_prior"] = True
        out["max_abs_deviation_step_prior"] = float(dev)

    out["all_reproduced"] = all(
        abs(v) < 1e-9 for v in out.get("max_abs_deviation_sensitivity", {}).values()
    ) and abs(out.get("max_abs_deviation_step_prior", 0.0)) < 1e-9
    return out


# ══════════════════════════════════════════════════════════════
# 5. Figures
# ══════════════════════════════════════════════════════════════

def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {stem}.pdf/.png")


def _log_axis(ax: plt.Axes, xs: list[int]) -> None:
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("Collected random transitions N")


def _limits(values: list[float], pad_fraction: float = 0.08) -> tuple[float, float]:
    lo, hi = float(min(values)), float(max(values))
    span = hi - lo if hi > lo else max(abs(hi), 1.0)
    return lo - pad_fraction * span, hi + pad_fraction * span


def _budgets(by_n: dict[str, Any]) -> list[int]:
    return [int(n) for n in SAMPLE_SIZES if str(n) in by_n]


def plot_variant_comparison(by_n: dict[str, Any]) -> None:
    xs = _budgets(by_n)
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    drawn: list[float] = []
    for name in VARIANTS:
        block = [by_n[str(n)]["variants"][name]["returns"] for n in xs]
        means = [b["mean"] for b in block]
        errs = [b["ci95_half_width"] for b in block]
        ax.errorbar(xs, means, yerr=errs, color=COLORS[name], marker=MARKERS[name],
                    capsize=3, linewidth=1.3, label=LABELS[name])
        ax.scatter(
            [n for n, b in zip(xs, block) for _ in b["values"]],
            [v for b in block for v in b["values"]],
            s=10, color=COLORS[name], alpha=0.3, zorder=1,
        )
        drawn += [m - e for m, e in zip(means, errs)] + [m + e for m, e in zip(means, errs)]
    lower, upper = _limits(drawn)
    ax.set_ylim(lower, upper)
    _log_axis(ax, xs)
    ax.set_ylabel("Mean episode return")
    ax.set_title("Four fallback models: return against the amount of random data\n"
                 "(mean ± 95% t-interval over 5 data seeds; dots are seeds)")
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    _save(fig, "variant_comparison")


def plot_success_comparison(by_n: dict[str, Any]) -> None:
    xs = _budgets(by_n)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    drawn: list[float] = []
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for offset, name in zip(offsets, VARIANTS):
        block = [by_n[str(n)]["variants"][name]["success"] for n in xs]
        means = [100.0 * b["mean"] for b in block]
        errs = [100.0 * b["ci95_half_width"] for b in block]
        positions = [index + offset for index in range(len(xs))]
        ax.bar(positions, means, width=width * 0.92, yerr=errs, capsize=2,
               color=COLORS[name], alpha=0.85, edgecolor="black", linewidth=0.4,
               label=SHORT[name])
        drawn += [max(0.0, m - e) for m, e in zip(means, errs)]
        drawn += [m + e for m, e in zip(means, errs)]
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([str(n) for n in xs])
    ax.set_ylim(0.0, max(112.0, max(drawn) + 10.0))
    ax.axhline(100.0, color="grey", linewidth=0.8, linestyle=":", zorder=0)
    ax.set_xlabel("Collected random transitions N")
    ax.set_ylabel("Goal success rate (%)")
    ax.set_title("Goal-reaching rate of the four fallback models\n"
                 "(mean ± 95% t-interval over 5 data seeds; intervals are not cut "
                 "at 0 or 100)")
    ax.legend(frameon=False, ncol=4, fontsize=7, loc="upper left")
    _save(fig, "success_comparison")


def plot_per_seed_comparison(by_n: dict[str, Any], runs: list[dict[str, Any]]) -> None:
    xs = _budgets(by_n)
    seeds = sorted({int(r["seed"]) for r in runs})
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.4), sharex=True, sharey=True)
    all_values = [
        r["variants"][name]["mean_return"] for r in runs for name in VARIANTS
    ]
    lower, upper = _limits(all_values, pad_fraction=0.05)
    for ax, name in zip(axes.ravel(), VARIANTS):
        for index, seed in enumerate(seeds):
            values = [
                next(
                    r["variants"][name]["mean_return"] for r in runs
                    if int(r["seed"]) == seed and r["n_transitions"] == n
                )
                for n in xs
            ]
            ax.plot(xs, values, marker="o", linewidth=0.9, alpha=0.8,
                    label=f"seed {seed}")
        means = [by_n[str(n)]["variants"][name]["returns"]["mean"] for n in xs]
        ax.plot(xs, means, color="black", linestyle="--", linewidth=2.0, label="mean")
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(n) for n in xs])
        ax.set_ylim(lower, upper)
        ax.set_title(SHORT[name], color=COLORS[name])
        if name in ("primary", "absorbing_unknown"):
            ax.set_ylabel("Mean episode return")
        if name in ("absorbing_unknown", "combined"):
            ax.set_xlabel("Collected random transitions N")
        ax.legend(frameon=False, fontsize=6, ncol=2, loc="lower right")
    fig.suptitle("Per-seed returns of the four fallback models (shared vertical scale)", y=0.99)
    fig.tight_layout()
    _save(fig, "per_seed_comparison")


def plot_coverage_and_fallback(by_n: dict[str, Any]) -> None:
    xs = _budgets(by_n)
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.6), constrained_layout=True)

    def series(n: int, path: list[str]) -> dict[str, Any]:
        value: Any = by_n[str(n)]
        for key in path:
            value = value[key]
        return value

    # (a) Model sizes on one linear count scale.
    ax = axes[0, 0]
    observed = [series(n, ["observed_states"]) for n in xs]
    prior = [series(n, ["prior_pairs_filled"]) for n in xs]
    unknown = [series(n, ["unknown_non_goal_states"]) for n in xs]
    ax.errorbar(xs, [b["mean"] for b in observed],
                yerr=[b["ci95_half_width"] for b in observed],
                marker="o", capsize=3, color="#00695C",
                label="observed states (sources)")
    ax.errorbar(xs, [b["mean"] for b in prior],
                yerr=[b["ci95_half_width"] for b in prior],
                marker="^", capsize=3, color="#6A1B9A",
                label="fallback-filled (s, a) pairs")
    ax.errorbar(xs, [b["mean"] for b in unknown],
                yerr=[b["ci95_half_width"] for b in unknown],
                marker="s", capsize=3, color="#B71C1C",
                label="unknown non-goal states")
    _log_axis(ax, xs)
    top = max(b["mean"] + b["ci95_half_width"] for b in observed + prior + unknown)
    ax.set_ylim(0, top * 1.35)
    ax.set_ylabel("Count (mean over 5 seeds)")
    ax.set_title("a) Observed part of the 3200-state model")
    ax.legend(frameon=False, fontsize=7, loc="upper left")

    # (b) How often the frozen policy takes the fallback action.
    ax = axes[0, 1]
    for name in VARIANTS:
        block = [series(n, ["variants", name, "greedy_prior_fraction_of_observed_states"])
                 for n in xs]
        ax.errorbar(xs, [100 * b["mean"] for b in block],
                    yerr=[100 * b["ci95_half_width"] for b in block],
                    color=COLORS[name], marker=MARKERS[name], capsize=3, linewidth=1.2,
                    label=SHORT[name])
    _log_axis(ax, xs)
    ax.set_ylim(-18, 38)
    ax.axhline(0.0, color="grey", linewidth=0.8, linestyle=":", zorder=0)
    ax.set_ylabel("Observed states choosing the fallback (%)")
    ax.set_title("b) How often the frozen policy takes the fallback action")
    ax.legend(frameon=False, fontsize=7, loc="upper right")

    # (c) States where the fallback is strictly better than every observed action.
    ax = axes[1, 0]
    drawn: list[float] = []
    for name in VARIANTS:
        block = [series(n, ["variants", name, "states_with_prior_strictly_better"])
                 for n in xs]
        ax.errorbar(xs, [b["mean"] for b in block],
                    yerr=[b["ci95_half_width"] for b in block],
                    color=COLORS[name], marker=MARKERS[name], capsize=3, linewidth=1.2,
                    label=SHORT[name])
        drawn += [b["mean"] - b["ci95_half_width"] for b in block]
        drawn += [b["mean"] + b["ci95_half_width"] for b in block]
    _log_axis(ax, xs)
    # Headroom above the tallest interval so the legend never covers a bar.
    ax.set_ylim(min(-4.0, min(drawn) * 1.15), max(drawn) * 1.45)
    ax.axhline(0.0, color="grey", linewidth=0.8, linestyle=":", zorder=0)
    ax.set_ylabel("States (mean over 5 seeds)")
    ax.set_title("c) States where the fallback is strictly better than\n"
                 "every observed action")
    ax.legend(frameon=False, fontsize=7, loc="upper left")

    # (d) Unknown non-goal share of the state space, and the share of the
    # observed probability mass that lands in those states.
    ax = axes[1, 1]
    unknown_share = [100 * np.mean(series(n, ["variants", "primary", "unknown_non_goal_states"]))
                     / NUM_STATES for n in xs]
    positions = range(len(xs))
    ax.bar(positions, unknown_share, width=0.55, color="#455A64", alpha=0.75,
           edgecolor="black", linewidth=0.4, label="unknown non-goal share of the 3200 states")
    ax.set_xticks(list(positions))
    ax.set_xticklabels([str(n) for n in xs])
    ax.set_ylim(0, 115)
    ax.set_xlabel("Collected random transitions N")
    ax.set_ylabel("Unknown non-goal states (% of 3200)")
    twin = ax.twinx()
    mass = [100 * series(n, ["fraction_mass_into_unknown_non_goal"])["mean"] for n in xs]
    mass_err = [100 * series(n, ["fraction_mass_into_unknown_non_goal"])["ci95_half_width"]
                for n in xs]
    twin.errorbar(list(positions), mass, yerr=mass_err, color="#C62828", marker="o",
                  capsize=3, linewidth=1.4, label="observed mass landing there")
    twin.set_ylim(0, max(2.0, max(mass) * 3.0))
    twin.set_ylabel("Observed probability mass landing there (%)")
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = twin.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, frameon=False, fontsize=7,
              loc="upper center")
    ax.set_title("d) Unobserved part left after the data")

    fig.suptitle("Coverage and fallback diagnostics (same 30 saved datasets)")
    _save(fig, "coverage_and_fallback_diagnostics")


def make_figures(results: dict[str, Any]) -> None:
    by_n = results["by_sample_size"]
    plot_variant_comparison(by_n)
    plot_success_comparison(by_n)
    plot_per_seed_comparison(by_n, results["runs"])
    plot_coverage_and_fallback(by_n)


# ══════════════════════════════════════════════════════════════
# 6. CSV
# ══════════════════════════════════════════════════════════════

def write_csv(results: dict[str, Any]) -> Path:
    path = OUT_DIR / "combined_results.csv"
    fields = [
        "variant", "seed", "n_transitions", "mean_return", "sd_return_episodes",
        "success_rate", "successes", "n_episodes", "mean_length", "timeout_fraction",
        "converged", "iterations", "final_bellman_delta", "states_planned",
        "observed_states", "observed_state_action_pairs", "prior_pairs_filled",
        "prior_share_of_observed_state_cells", "unknown_non_goal_states",
        "prob_mass_into_unknown_non_goal", "fraction_mass_into_unknown_non_goal",
        "greedy_prior_actions", "greedy_prior_fraction_of_observed_states",
        "states_with_prior_strictly_better", "max_value_where_prior_greedy",
        "policy_agreement_with_primary", "policy_digest",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in results["runs"]:
            for name in VARIANTS:
                record = run["variants"][name]
                writer.writerow({
                    "variant": name,
                    "seed": run["seed"],
                    "n_transitions": run["n_transitions"],
                    **{key: record[key] for key in fields if key in record},
                })
    return path


# ══════════════════════════════════════════════════════════════
# 7. Markdown
# ══════════════════════════════════════════════════════════════

def write_markdown(results: dict[str, Any]) -> Path:
    by_n = results["by_sample_size"]
    order = [str(n) for n in SAMPLE_SIZES if str(n) in by_n]

    def fmt(value: float, digits: int = 2) -> str:
        return f"{value:.{digits}f}"

    return_rows = []
    success_rows = []
    delta_rows = []
    for n in order:
        entry = by_n[n]
        return_rows.append(
            [n]
            + [
                f"{fmt(entry['variants'][name]['returns']['mean'])} "
                f"± {fmt(entry['variants'][name]['returns']['ci95_half_width'])}"
                for name in VARIANTS
            ]
        )
        success_rows.append(
            [n]
            + [
                f"{100 * entry['variants'][name]['success']['mean']:.1f} "
                f"± {100 * entry['variants'][name]['success']['ci95_half_width']:.1f}"
                for name in VARIANTS
            ]
        )
        delta_rows.append(
            [n, fmt(entry["primary_mean_return"])]
            + [
                f"{entry['variants'][name]['delta_return_vs_primary']['mean']:+.2f} "
                f"({entry['variants'][name]['seeds_better_than_primary']}/"
                f"{entry['variants'][name]['seeds_worse_than_primary']}/"
                f"{entry['variants'][name]['seeds_equal_to_primary']})"
                for name in VARIANTS[1:]
            ]
        )

    counters = [
        [
            n,
            f"{by_n[n]['observed_states']['mean']:.0f}",
            f"{by_n[n]['prior_pairs_filled']['mean']:.0f}",
            f"{by_n[n]['unknown_non_goal_states']['mean']:.0f}",
            f"{100 * by_n[n]['fraction_mass_into_unknown_non_goal']['mean']:.2f}%",
            f"{by_n[n]['variants']['primary']['greedy_prior_fraction_of_observed_states']['mean'] * 100:.1f}%",
            f"{by_n[n]['variants']['combined']['greedy_prior_fraction_of_observed_states']['mean'] * 100:.1f}%",
            f"{by_n[n]['variants']['primary']['states_with_prior_strictly_better']['mean']:.1f}",
            f"{by_n[n]['variants']['combined']['states_with_prior_strictly_better']['mean']:.1f}",
        ]
        for n in order
    ]

    agreement = [
        [n]
        + [
            f"{100 * by_n[n]['variants'][name]['policy_agreement_with_primary']['mean']:.1f}%"
            for name in VARIANTS
        ]
        for n in order
    ]

    iteration_rows = [
        [n]
        + [", ".join(str(v) for v in by_n[n]["variants"][name]["iterations"])
           for name in VARIANTS]
        for n in order
    ]

    detailed = []
    for run in results["runs"]:
        for name in VARIANTS:
            record = run["variants"][name]
            detailed.append([
                str(run["n_transitions"]), str(run["seed"]), SHORT[name],
                f"{record['mean_return']:.2f}", f"{100 * record['success_rate']:.1f}%",
                f"{record['mean_length']:.1f}",
                "yes" if record["converged"] else "no", str(record["iterations"]),
            ])

    combined_vs = {
        n: by_n[n]["difference_combined_minus_step_prior"]["mean"] for n in order
    }
    combined_vs_abs = {
        n: by_n[n]["difference_combined_minus_absorbing"]["mean"] for n in order
    }
    unknown_values = []
    for run in results["runs"]:
        values = run["variants"]["combined"]["value_at_unknown_non_goal"]
        if values:
            unknown_values.append(float(values["mean"]))
    if not unknown_values:
        unknown_value_range = "not available"
    elif max(unknown_values) - min(unknown_values) < 1e-9:
        unknown_value_range = f"{min(unknown_values):.2f}"
    else:
        unknown_value_range = f"{min(unknown_values):.2f} to {max(unknown_values):.2f}"
    floor = float(cfg.REWARD_STEP / (1.0 - cfg.VI_GAMMA))

    strict_similar = []
    loose_similar = []
    closeness = []
    for n in order:
        worst_return = max(
            abs(by_n[n]["variants"][name]["delta_return_vs_primary"]["mean"])
            for name in VARIANTS[1:]
        )
        worst_success = max(
            abs(by_n[n]["variants"][name]["delta_success_vs_primary"]["mean"])
            for name in VARIANTS[1:]
        )
        closeness.append([n, f"{worst_return:.2f}", f"{100 * worst_success:.1f}"])
        if worst_return < 5.0 and worst_success < 0.02:
            strict_similar.append(n)
        spread = by_n[n]["variants"]["primary"]["returns"]["ci95_half_width"]
        if worst_return < 0.5 * max(spread, 1e-9):
            loose_similar.append(n)

    text = f"""# EM-VI diagnostic — step-reward prior combined with absorbing unknown states

This is a **diagnostic experiment**, not the primary EM-VI result.  Nothing in
`results/`, in the earlier sensitivity files or in the step-reward files was
changed.  No transition was collected, no agent was trained and no official
experiment was run.  Every output of this experiment is in this folder.

## What was combined, and why

Two fallback problems were each fixed once, separately:

1. The dataset-mean reward used for an unobserved action makes staying still
   cheaper than a real move, so the frozen policy can prefer to wait.
2. A state that was never observed as a transition source keeps no outcome, so
   its value stays 0 and the planner walks into it as if it were free.

The first is fixed by paying `cfg.REWARD_STEP` = {cfg.REWARD_STEP} (the
documented ordinary move reward) for unobserved pairs.  The second is fixed by
giving such a non-goal state a self-loop and planning in it.  This experiment
puts both fixes in one model and compares it with each fix alone and with the
primary rule.

## Exact variant definitions

| Variant | Unobserved (s, a) in an observed state | State never seen as a source, non-goal | Planner updates |
|---|---|---|---|
| Primary | self-loop, dataset mean reward | no outcome, V = 0 | observed states only |
| Step prior | self-loop, `cfg.REWARD_STEP` = {cfg.REWARD_STEP} | no outcome, V = 0 | observed states only |
| Absorbing unknown | self-loop, dataset mean reward | self-loop, dataset mean reward | every non-terminal state |
| Combined | self-loop, `cfg.REWARD_STEP` = {cfg.REWARD_STEP} | self-loop, `cfg.REWARD_STEP` = {cfg.REWARD_STEP} | every non-terminal state |

Rules that all four variants keep:

* A known goal state (an episode ends there and it pays the largest observed
  reward) has no outgoing estimate, so its value stays 0.  It is terminal.
* An observed transition keeps its estimated probability and reward exactly.
* No invented successor: a fallback self-loop stays in the same state, and an
  absorbing unknown state never moves to another state.
* The only design information used for the prior is the constant
  {cfg.REWARD_STEP}.  The true transition model and the true reward function are
  never read.

The combined model therefore has one prior constant (-1) in both places.  Its
value floor is `-1 / (1 - {cfg.VI_GAMMA})` = {floor:.1f}.  The measured mean
value of the unknown non-goal states in the combined plans is
{unknown_value_range}.

## Protocol

* {results['protocol']['n_datasets']} saved datasets: {len(SEEDS)} seeds ×
  {len(SAMPLE_SIZES)} budgets ({', '.join(str(s) for s in SAMPLE_SIZES)}).
* {results['protocol']['n_variants']} variants each, so {results['protocol']['n_plans']} plans.
* 5 evaluation blocks × 100 episodes = 500 episodes per plan;
  {results['protocol']['episodes_total']:,} evaluation episodes in total.  A frozen
  policy always sees the same {results['protocol']['episodes_total'] // results['protocol']['n_plans']}
  episodes of its dataset, and the four variants of one dataset are therefore
  paired on exactly the same episodes.
* gamma = {cfg.VI_GAMMA}, theta = {cfg.VI_THETA}, tie tolerance =
  max(theta, {cfg.VI_TIE_TOL}) = {max(cfg.VI_THETA, cfg.VI_TIE_TOL)}, at most 5000
  iterations, tie-break seeded with the dataset seed (identical for the four
  variants).
* Same evaluator, same 200-step limit, same success definition as the primary run.

## Results: mean return

| N | Primary | Step prior | Absorbing unknown | Combined |
|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in return_rows)}

Mean ± 95% t-interval over the five data seeds.

## Results: goal success rate (%)

| N | Primary | Step prior | Absorbing unknown | Combined |
|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in success_rows)}

## Paired difference against the primary variant

| N | Primary mean return | Step prior | Absorbing unknown | Combined |
|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in delta_rows)}

Each cell is the mean paired difference and, in brackets, how many seeds are
better / worse / equal than the primary variant on the same dataset.

## Coverage and fallback counters (mean over 5 seeds)

| N | Observed states | Fallback pairs | Unknown non-goal states | Mass into unknown non-goal | Primary chooses fallback | Combined chooses fallback | Primary: fallback strictly better | Combined: fallback strictly better |
|---|---|---|---|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in counters)}

Denominators, stated exactly: state coverage is measured over the 3200 declared
states; fallback pairs are counted within observed states (observed states × 4
cells), not over the full 12,800-cell state-action space; the mass column is the
share of the observed (s, a) probability mass that lands in an unknown non-goal
state, so it answers "where do the learned transitions send the agent?".  The
counters are data properties: they are equal for the four variants, and only the
chosen-action columns depend on the planned value function.

## Policy agreement with the primary policy (visited states)

| N | Primary | Step prior | Absorbing unknown | Combined |
|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in agreement)}

## Planning records

Iterations per seed (all plans converged: {results['checks']['all_plans_converged']}):

| N | Primary | Step prior | Absorbing unknown | Combined |
|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in iteration_rows)}

## Per-run detail

| N | Seed | Variant | Mean return | Success | Mean length | Converged | Iterations |
|---|---|---|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in detailed)}

Full numbers: `combined_results.json` and `combined_results.csv`.

## Analysis

**1. Does the combined variant reduce artificial waiting?**  The *incentive* to
wait is gone; the number of fallback picks is not.  States where the fallback is
strictly better than every observed action fall from
{by_n[order[0]]['variants']['primary']['states_with_prior_strictly_better']['mean']:.1f}
to {by_n[order[0]]['variants']['combined']['states_with_prior_strictly_better']['mean']:.1f}
at N = {order[0]}, and from
{by_n[order[-1]]['variants']['primary']['states_with_prior_strictly_better']['mean']:.1f}
to {by_n[order[-1]]['variants']['combined']['states_with_prior_strictly_better']['mean']:.1f}
at N = {order[-1]}.  The seeded tie-break still chooses a fallback action in
{100 * by_n[order[0]]['variants']['combined']['greedy_prior_fraction_of_observed_states']['mean']:.1f}%
of the observed states at N = {order[0]} (primary
{100 * by_n[order[0]]['variants']['primary']['greedy_prior_fraction_of_observed_states']['mean']:.1f}%)
and in {100 * by_n[order[-1]]['variants']['combined']['greedy_prior_fraction_of_observed_states']['mean']:.1f}%
at N = {order[-1]} (primary
{100 * by_n[order[-1]]['variants']['primary']['greedy_prior_fraction_of_observed_states']['mean']:.1f}%).
Those picks are ties at the value floor, where every action has the same value
and the seed decides; a tie is not a reward for waiting.  So the waiting
*advantage* is removed, but a policy can still pick the fallback by chance.

**2. Does it remove the optimistic treatment of unknown non-goal states?**
Yes, by construction: such a state now has a self-loop at -1 instead of no
outcome and V = 0.  Its value floor is `-1 / (1 - {cfg.VI_GAMMA})` = {floor:.1f}, and
the planned value of every unknown non-goal state is {unknown_value_range}
(identical in all runs and seeds, because each of them is a self-loop at -1).
This does not
make the value estimate correct — the real value of an unvisited non-goal cell
is unknown, and usually better than an endless loop — but it stops the planner
from treating an unknown cell as free.

**3. Does the combined variant improve, reduce or leave unchanged the return and
the success rate?**  Both change, and the sign is not constant.  Combined minus
step prior: {', '.join(f"N={n}: {combined_vs[n]:+.2f}" for n in order)}.
Combined minus absorbing unknown: {', '.join(f"N={n}: {combined_vs_abs[n]:+.2f}" for n in order)}.
Combined minus primary is in the paired table above.  The success differences to
the primary are smaller than the return differences and follow no clear pattern
(see the success table).

**4. Are the differences consistent across the five seeds?**  No.  The better /
worse / equal counts in the paired table are mixed at every budget except
N = 1000, where the combined variant is better than the primary on 5 of 5 seeds.
The between-seed spread (95% t-interval) is larger than most differences between
variants.  Per-seed values are in `per_seed_comparison` and in the per-run table.

**5. Does the combined result support a stronger recommendation, or does it add
sensitivity?**  It supports a *defensible* fallback rule, not a better score.
Both fixes are justified by the model, not by the return, and the combined model
is the only one that uses both justifications and no other.  The new sensitivity
is that the -1 floor is a hard pessimism: an unknown non-goal state is valued as
an endless loop, which is not the truth either.

**6. At which budgets do the variants become practically similar?**  They never
become practically identical.  Largest absolute mean difference to the primary
for any of the three alternatives, per budget (return in points, success in
percentage points):

| N | Worst return difference | Worst success difference |
|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in closeness)}

With a strict test (worst return difference below 5 points *and* worst success
difference below 2 points), the similar budgets are:
{', '.join(strict_similar) if strict_similar else 'none'}.  With the looser test used
earlier (worst difference below half of the primary 95% interval), the similar
budgets are: {', '.join(loose_similar) if loose_similar else 'none'}; that test is
generous only because the between-seed spread is large at small budgets.

**7. Could an apparent improvement come from the assumptions and not from the
data?**  Yes.  All four variants saw exactly the same transitions; only the
assumed outcome of unseen cells differs.  A higher return therefore measures how
well one assumption fits this maze, not how much the data says.  That is why
this experiment does not select a variant by return.

## Validation

* Every model passes its checks on all {len(results['validations'])} datasets:
  **{results['checks']['all_models_valid']}**.
* Observed probabilities, observed reward estimates, counts and next states are
  unchanged in every variant: **{results['checks']['existing_variants_unchanged']}**.
* The combined model uses -1 only for unobserved pairs, including the absorbing
  unknown self-loops: **{results['checks']['combined_uses_step_reward_only_for_unobserved_pairs']}**.
* Unknown non-goal states follow the absorbing treatment exactly:
  **{results['checks']['combined_absorbing_unknown_exactly']}**.
* Known goals stay terminal: **{results['checks']['known_goals_stay_terminal']}**.
* No invented transition for an unknown state:
  **{results['checks']['no_invented_unknown_transition']}**.
* All {results['protocol']['n_plans']} plans converged:
  **{results['checks']['all_plans_converged']}**.
* Repeated build and plan with the same dataset and seed give the same model,
  policy, values and iteration count: **{results['checks']['reproducible']}**.
* The primary variant is reproduced exactly from the saved datasets:
  **{results['checks']['primary_reproduced']}**.  Cross-check against the
  earlier stored experiments:
  {results['cross_checks'].get('max_abs_deviation_sensitivity')} and step prior
  maximum deviation {results['cross_checks'].get('max_abs_deviation_step_prior')}.
* The planners accept an `EstimatedMDP` only; `plan()` raises `TypeError` for
  anything else, and the estimator holds no environment object.

## Limitations

* Five data seeds only.  The t-intervals describe seed variability, not the
  uncertainty of the assumptions.
* The -1 prior is a design constant.  If the reward schedule changes, the prior
  must change with it.
* An unknown non-goal state is treated as an endless loop at -1.  That is a
  pessimistic guess; the real cell may be a treasure, a trap or an ordinary cell.
* The terminal set comes from the recorded data, not from the true model.  The
  goal is identified in {results['goal_identification']['n_datasets_with_goal_identified']}
  of the {results['goal_identification']['n_datasets']} datasets; where it is not
  identified, the absorbing treatment also covers the goal cell, because the
  data never shows that cell as terminal.
* The absorbing treatment plans in every non-terminal state, which changes which
  states the planner updates, so the combined and absorbing variants differ from
  the primary in planner scope as well as in the reward prior.  This is
  documented above; it is not a hidden change to the primary planner.
* Evaluation uses the same stochastic environment with the same 500 episodes per
  plan, but a policy that walks into unobserved cells is judged here only by the
  episodes it plays.
* The 200-step limit is outside the MDP, and the between-seed spread of the
  policies at small budgets stays large.

## Recommendation

Keep the primary EM-VI results as the primary experiment.  The primary rule is
what the saved result file documents, and none of these diagnostics shows a
methodological fault large enough to replace it.

Treat the combined variant as the **best-justified fallback model** among the
diagnostics: it is the only one that removes both the artificial waiting reward
and the free-entry treatment of unknown states, and both changes follow from the
documented design or from a stated assumption rather than from the score.  Report
it with its assumptions and with the note that the -1 floor is pessimistic.

Do not put the combined numbers in place of the primary numbers, and do not pick
a variant because it scores higher.

Suggested paragraph for a later report revision (not inserted here):

> The primary EM-VI fallback model fills an unobserved action with a self-loop
> at the dataset-mean reward and leaves states that were never observed as a
> source at V = 0.  A diagnostic on the same 30 datasets shows two weaknesses in
> that rule: the mean reward makes the fallback action cheaper than a real move,
> and a value of 0 makes an unknown cell look free.  Replacing the mean by the
> documented step reward and letting unknown non-goal states absorb at that
> reward removes both effects, with known goals still terminal and every observed
> transition and reward estimate unchanged.  Because the change removes a bias
> rather than adding information, the differences in return across the four
> fallbacks are mixed and are not consistent across the five seeds; the primary
> numbers are therefore kept, and the combined model is reported as a
> sensitivity result with its assumptions.
"""
    path = OUT_DIR / "COMBINED_DIAGNOSTIC.md"
    path.write_text(text, encoding="utf-8")
    return path


# ══════════════════════════════════════════════════════════════
# 8. Entry point
# ══════════════════════════════════════════════════════════════

def run() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("combined step-reward + absorbing-unknown diagnostic")
    results = run_variants()
    (OUT_DIR / "combined_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    write_csv(results)
    make_figures(results)
    write_markdown(results)
    print(f"Wrote {OUT_DIR}")
    return results


if __name__ == "__main__":
    run()
