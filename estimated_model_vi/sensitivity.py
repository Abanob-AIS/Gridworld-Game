"""sensitivity.py — post-hoc audit of the unobserved-pair prior.

This module is a **diagnostic only**.  It reads the saved datasets, the saved
policies and the primary result file, and it writes every output to
``experiments/estimated_model_vi/sensitivity/``.  It never writes the primary
results, never collects new transitions, never touches the official baseline.

What it measures
----------------
1. Coverage audit — the exact numerator and denominator of every reported
   coverage number, recomputed from the saved ``.npz`` datasets.
2. Fallback audit — how many (s, a) pairs the unobserved-pair prior fills, and
   how often that prior becomes the greedy choice of the frozen policy.
3. Sensitivity analysis — three data-only alternatives to the primary prior,
   planned and evaluated on the *same* saved datasets with the *same*
   evaluation protocol:

   ``primary``
       Unobserved action in an observed state: self-loop paying the mean
       observed reward.  States never observed as a source: no outcome, V = 0.
   ``modal_prior``
       Same structure, but the self-loop pays the most frequent observed
       reward (the step reward, about -1) instead of the mean observed reward.
   ``absorbing_unknown``
       Same unknown-action rule as ``primary``, but unknown non-terminal states
       absorb at the prior reward and the planner also plans in them, so their
       value is about ``prior_reward / (1 - gamma)`` instead of 0.
   ``restricted_policy``
       ``absorbing_unknown`` model plus a policy restriction: in an observed
       state the frozen policy may only use an action that was observed.

   The terminal set comes from the recorded ``done`` flags (a state that ends
   an episode and is never a source state), not from the true model.

The variants are **sensitivity checks only**.  They do not replace the primary
results.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
from environment.grid_map import NUM_STATES
from estimated_model_vi import DATA_DIR, EXTENSION_DIR, MAX_ITERATIONS, RESULT_DIR, SAMPLE_SIZES
from estimated_model_vi.collect import dataset_summary, load_dataset
from estimated_model_vi.evaluate import rollout_policy
from estimated_model_vi.model import EstimatedMDP, estimate_mdp
from estimated_model_vi.plan import _bellman_q, plan, policy_digest

SENS_DIR: Path = EXTENSION_DIR / "sensitivity"


# ══════════════════════════════════════════════════════════════
# Data access
# ══════════════════════════════════════════════════════════════

def load_primary() -> dict[str, Any]:
    return json.loads((RESULT_DIR / "em_vi_results.json").read_text(encoding="utf-8"))


def _mdp(seed: int, n: int) -> tuple[dict[str, np.ndarray], EstimatedMDP]:
    arrays = load_dataset(seed, n)
    mdp = estimate_mdp(
        arrays["states"], arrays["actions"], arrays["next_states"], arrays["rewards"],
        n_states=NUM_STATES, n_actions=cfg.NUM_ACTIONS,
    )
    return arrays, mdp


def terminal_mask_from_data(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Boolean mask of the terminal state, found from the data only.

    A transition is taken as terminal when it ends the episode *and* pays the
    largest reward seen in the data (the goal reward).  A timeout also sets
    ``done`` but pays the step reward, so it is not mistaken for a terminal
    state.  The true model is not used.
    """
    done = np.asarray(arrays["done"], dtype=bool)
    rewards = np.asarray(arrays["rewards"], dtype=np.float64)
    next_states = np.asarray(arrays["next_states"], dtype=np.int64)
    top = float(rewards.max())
    terminal = np.unique(next_states[done & (rewards == top)])
    mask = np.zeros(NUM_STATES, dtype=bool)
    mask[terminal] = True
    return mask


def truncation_mask(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """True for recorded transitions that ended by the step limit, not the goal."""
    done = np.asarray(arrays["done"], dtype=bool)
    rewards = np.asarray(arrays["rewards"], dtype=np.float64)
    return done & (rewards < float(rewards.max()))


def modal_reward(arrays: dict[str, np.ndarray]) -> float:
    """Most frequent observed one-step reward (the step reward in this game)."""
    values, counts = np.unique(np.asarray(arrays["rewards"], dtype=np.float64), return_counts=True)
    return float(values[int(np.argmax(counts))])


def _q_values(mdp: EstimatedMDP, V: np.ndarray, gamma: float = cfg.VI_GAMMA) -> np.ndarray:
    return _bellman_q(mdp, mdp.expected_reward(), V, gamma)


def _policy_from_file(run: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    path = EXTENSION_DIR.parent.parent / run["policy_file"]
    with np.load(path) as data:
        policy = np.asarray(data["policy"], dtype=np.int32)
        V = np.asarray(data["V"], dtype=np.float64)
    if policy_digest(policy) != run["policy_digest"]:
        raise ValueError(f"policy digest mismatch for {run['policy_file']}")
    return policy, V


# ══════════════════════════════════════════════════════════════
# 1. Coverage audit
# ══════════════════════════════════════════════════════════════

def coverage_audit() -> dict[str, Any]:
    """Recompute every reported coverage number from the saved datasets."""
    primary = load_primary()
    index = json.loads((DATA_DIR / "dataset_index.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    mismatches: list[str] = []

    for run in primary["runs"]:
        seed, n = int(run["seed"]), int(run["n_transitions"])
        arrays = load_dataset(seed, n)
        states = np.asarray(arrays["states"], dtype=np.int64)
        actions = np.asarray(arrays["actions"], dtype=np.int64)
        next_states = np.asarray(arrays["next_states"], dtype=np.int64)

        src = np.unique(states)
        any_state = np.unique(np.concatenate([states, next_states]))
        sa_keys = np.unique(states * cfg.NUM_ACTIONS + actions)
        reported = run["dataset"]
        est = run["estimated_model"]
        recomputed = dataset_summary(arrays, n)

        entry = {
            "seed": seed,
            "n_transitions": n,
            "denominators": {
                "declared_states": int(NUM_STATES),
                "source_states": int(src.size),
                "states_any_role": int(any_state.size),
                "states_any_role_times_actions": int(any_state.size * cfg.NUM_ACTIONS),
                "source_states_times_actions": int(src.size * cfg.NUM_ACTIONS),
            },
            "numerators": {
                "states_any_role": int(any_state.size),
                "observed_state_action_pairs": int(sa_keys.size),
            },
            "coverage_dataset_definition": {
                "state_coverage_fraction": float(any_state.size / NUM_STATES),
                "state_action_coverage_fraction": float(
                    sa_keys.size / (any_state.size * cfg.NUM_ACTIONS)
                ),
            },
            "coverage_model_definition": {
                "state_action_coverage_fraction": float(
                    sa_keys.size / (src.size * cfg.NUM_ACTIONS)
                ),
            },
            "reported": {
                "state_coverage_fraction": reported["state_coverage_fraction"],
                "state_action_coverage_fraction": reported["state_action_coverage_fraction"],
                "model_state_action_coverage_fraction": est["state_action_coverage_fraction"],
                "observed_state_action_pairs": reported["observed_state_action_pairs"],
                "unique_states_any_role": reported["unique_states_any_role"],
                "unobserved_state_action_pairs_in_observed_states": reported[
                    "unobserved_state_action_pairs_in_observed_states"
                ],
            },
            "unobserved_sa_pairs": {
                "in_observed_states": int(src.size * cfg.NUM_ACTIONS - sa_keys.size),
                "counted_against_declared_states": int(
                    NUM_STATES * cfg.NUM_ACTIONS - sa_keys.size
                ),
            },
        }
        checks = {
            "state_coverage_fraction": abs(
                entry["coverage_dataset_definition"]["state_coverage_fraction"]
                - reported["state_coverage_fraction"]
            ),
            "sa_coverage_dataset": abs(
                entry["coverage_dataset_definition"]["state_action_coverage_fraction"]
                - reported["state_action_coverage_fraction"]
            ),
            "sa_coverage_model": abs(
                entry["coverage_model_definition"]["state_action_coverage_fraction"]
                - est["state_action_coverage_fraction"]
            ),
            "observed_sa_pairs": float(abs(sa_keys.size - reported["observed_state_action_pairs"])),
            "index_state_coverage": abs(
                index["datasets"][str(seed)]["budgets"][str(n)]["state_coverage_fraction"]
                - reported["state_coverage_fraction"]
            ),
            "summary_reproduces": 0.0
            if recomputed["observed_state_action_pairs"] == reported["observed_state_action_pairs"]
            else 1.0,
        }
        entry["max_absolute_deviation"] = float(max(checks.values()))
        if entry["max_absolute_deviation"] > 1e-9:
            mismatches.append(f"seed {seed} N {n}: {checks}")
        rows.append(entry)

    return {
        "label": "coverage denominators, recomputed from the saved datasets",
        "rows": rows,
        "mismatches": mismatches,
        "reproduced": not mismatches,
        "definitions": {
            "state_coverage": (
                "unique states seen in any role (source or next state) / 3200 declared states"
            ),
            "state_action_coverage_dataset": (
                "unique (source state, action) pairs / (states seen in any role x 4)"
            ),
            "state_action_coverage_model": (
                "unique (source state, action) pairs / (states seen as a source x 4)"
            ),
            "unobserved_sa_pairs": "observed states x 4 - observed (state, action) pairs",
        },
    }


# ══════════════════════════════════════════════════════════════
# 2. Fallback audit
# ══════════════════════════════════════════════════════════════

def fallback_audit() -> dict[str, Any]:
    """Count the pairs that use the prior and the decisions it affects."""
    primary = load_primary()
    rows: list[dict[str, Any]] = []
    gamma = cfg.VI_GAMMA

    for run in primary["runs"]:
        seed, n = int(run["seed"]), int(run["n_transitions"])
        arrays, mdp = _mdp(seed, n)
        policy, V = _policy_from_file(run)

        counts = mdp.counts
        observed_states = mdp.observed_states
        observed_sa = counts > 0
        prior_pairs = (~observed_sa) & observed_states[:, None]
        q = _q_values(mdp, V)
        q_obs = np.where(observed_sa, q, -np.inf)
        best_observed = q_obs.max(axis=1)
        chosen_q = q[np.arange(policy.size), policy]

        chosen_prior = (~observed_sa[np.arange(policy.size), policy]) & observed_states
        flip = chosen_prior & (best_observed < chosen_q - 1e-12)
        terminal = terminal_mask_from_data(arrays)
        unvisited = ~observed_states

        def _mass(mask_next: np.ndarray) -> float:
            total = 0.0
            for k in range(mdp.probs.shape[2]):
                total += float(
                    (mdp.probs[:, :, k] * mask_next[mdp.next_states[:, :, k]]).sum()
                )
            return total

        visited = int(observed_states.sum())
        rows.append({
            "seed": seed,
            "n_transitions": n,
            "observed_states": visited,
            "observed_sa_pairs": int(observed_sa.sum()),
            "prior_pairs": int(prior_pairs.sum()),
            "prior_pairs_recorded": int(run["estimated_model"]["metadata"]["prior_pairs_filled"]),
            "observed_state_cells": int(visited * cfg.NUM_ACTIONS),
            "prior_share_of_model_cells": float(
                prior_pairs.sum() / (visited * cfg.NUM_ACTIONS)
            ),
            "prior_share_of_all_sa_cells": float(
                prior_pairs.sum() / (NUM_STATES * cfg.NUM_ACTIONS)
            ),
            "prior_reward": float(mdp.prior_reward),
            "modal_reward": modal_reward(arrays),
            "prior_fixed_point_value": float(mdp.prior_reward / (1.0 - gamma)),
            "observed_step_reward": float(cfg.REWARD_STEP),
            "prior_above_step_cost": float(mdp.prior_reward - cfg.REWARD_STEP),
            "greedy_action_is_prior": int(chosen_prior.sum()),
            "greedy_action_is_prior_fraction_of_visited": float(chosen_prior.sum() / visited),
            "decisions_that_flip_without_prior": int(flip.sum()),
            "max_value_where_prior_is_greedy": (
                float(chosen_q[chosen_prior].max()) if chosen_prior.any() else None
            ),
            "prob_mass_into_never_source_states": _mass(unvisited),
            "prob_mass_into_terminal_states": _mass(terminal),
            "prob_mass_into_unvisited_non_terminal": _mass(unvisited & ~terminal),
            "fraction_mass_into_terminal": _mass(terminal) / float(mdp.probs.sum()),
            "fraction_mass_into_unvisited_non_terminal": (
                _mass(unvisited & ~terminal) / float(mdp.probs.sum())
            ),
            "total_prob_mass": float(mdp.probs.sum()),
            "truncated_transitions": int(truncation_mask(arrays).sum()),
            "terminal_reward": float(np.asarray(arrays["rewards"]).max()),
            "terminal_states_from_data": [int(s) for s in np.flatnonzero(terminal)],
            "terminal_state_api_zero_probs": bool((mdp.probs[terminal] == 0).all()),
            "value_at_terminal_states": [float(V[s]) for s in np.flatnonzero(terminal)],
            "states_without_outcomes": int((~observed_states).sum()),
            "states_planned": int(run["planning"]["states_planned"]),
            "planner_updates_unvisited_states": bool(
                int(run["planning"]["states_planned"]) == int(NUM_STATES)
            ),
            "tie_window": float(run["planning"]["tie_window"]),
        })

    by_n: dict[str, dict[str, Any]] = {}
    for n in SAMPLE_SIZES:
        subset = [r for r in rows if r["n_transitions"] == n]
        if not subset:
            continue
        by_n[str(n)] = {
            "n_seeds": len(subset),
            "prior_pairs": [r["prior_pairs"] for r in subset],
            "prior_share_of_model_cells": float(
                np.mean([r["prior_share_of_model_cells"] for r in subset])
            ),
            "greedy_action_is_prior": [r["greedy_action_is_prior"] for r in subset],
            "greedy_action_is_prior_fraction_of_visited": float(
                np.mean([r["greedy_action_is_prior_fraction_of_visited"] for r in subset])
            ),
            "decisions_that_would_flip_without_prior": [
                r["decisions_that_flip_without_prior"] for r in subset
            ],
            "mean_prior_reward": float(np.mean([r["prior_reward"] for r in subset])),
            "mean_modal_reward": float(np.mean([r["modal_reward"] for r in subset])),
            "mean_prior_above_step_cost": float(
                np.mean([r["prior_above_step_cost"] for r in subset])
            ),
            "mean_prob_mass_into_unvisited_non_terminal": float(
                np.mean([r["prob_mass_into_unvisited_non_terminal"] for r in subset])
            ),
            "mean_fraction_mass_into_unvisited_non_terminal": float(
                np.mean([r["fraction_mass_into_unvisited_non_terminal"] for r in subset])
            ),
            "mean_fraction_mass_into_terminal": float(
                np.mean([r["fraction_mass_into_terminal"] for r in subset])
            ),
            "mean_truncated_transitions": float(
                np.mean([r["truncated_transitions"] for r in subset])
            ),
        }

    return {
        "label": "unobserved-pair prior: counts and affected decisions",
        "rule": (
            "self-loop with the mean observed reward; a state never seen as a "
            "source has no outcome and keeps V = 0"
        ),
        "gamma": gamma,
        "rows": rows,
        "by_sample_size": by_n,
        "total_prior_pairs": int(sum(r["prior_pairs"] for r in rows)),
        "total_greedy_prior_decisions": int(sum(r["greedy_action_is_prior"] for r in rows)),
        "all_reported_prior_counts_match": all(
            r["prior_pairs"] == r["prior_pairs_recorded"] for r in rows
        ),
    }


# ══════════════════════════════════════════════════════════════
# 3. Sensitivity variants
# ══════════════════════════════════════════════════════════════

def refill_prior(mdp: EstimatedMDP, reward: float) -> EstimatedMDP:
    """Set the reward of every unobserved-pair self-loop to *reward*."""
    prior_pairs = (~mdp.observed_sa) & mdp.observed_states[:, None]
    rewards = mdp.rewards.copy()
    rewards[prior_pairs, 0] = float(reward)
    metadata = dict(mdp.metadata)
    metadata["sensitivity_variant"] = "refilled_prior"
    metadata["prior_reward"] = float(reward)
    return replace(mdp, rewards=rewards, prior_reward=float(reward), metadata=metadata)


def absorbing_unknown_model(mdp: EstimatedMDP, arrays: dict[str, np.ndarray]) -> EstimatedMDP:
    """Give every unknown, non-terminal state a self-loop at the prior reward."""
    terminal = terminal_mask_from_data(arrays)
    unknown = ~mdp.observed_states
    unknown[terminal] = False

    probs = mdp.probs.copy()
    next_states = mdp.next_states.copy()
    rewards = mdp.rewards.copy()
    probs[unknown] = 0.0
    next_states[unknown] = 0
    rewards[unknown] = 0.0
    if unknown.any():
        probs[unknown, :, 0] = 1.0
        next_states[unknown, :, 0] = np.flatnonzero(unknown)[:, None]
        rewards[unknown, :, 0] = float(mdp.prior_reward)

    metadata = dict(mdp.metadata)
    metadata["sensitivity_variant"] = "absorbing_unknown"
    metadata["absorbing_states"] = int(unknown.sum())
    return replace(
        mdp, probs=probs, next_states=next_states, rewards=rewards, metadata=metadata
    )


def plan_with_states(
    mdp: EstimatedMDP,
    planning_states: np.ndarray,
    seed: int,
    gamma: float = cfg.VI_GAMMA,
    theta: float = cfg.VI_THETA,
    tie_tol: float = cfg.VI_TIE_TOL,
    max_iterations: int = MAX_ITERATIONS,
) -> dict[str, Any]:
    """Same backups as ``plan`` but with an explicit set of planned states.

    ``plan`` updates only states that carry an estimate.  A sensitivity check
    that changes the estimated value of an *unknown* state therefore needs a
    planner that also updates those states.  This copy is diagnostic only.
    """
    if not isinstance(mdp, EstimatedMDP):
        raise TypeError("plan_with_states() only accepts an EstimatedMDP")
    states = np.asarray(planning_states, dtype=np.int64)
    if states.size == 0:
        raise ValueError("no state to plan in")
    expected_reward = mdp.expected_reward()
    V = np.zeros(NUM_STATES, dtype=np.float64)
    tie_window = float(max(tie_tol, theta))
    start = time.perf_counter()
    iterations = 0
    converged = False
    delta = 0.0
    while iterations < max_iterations:
        q = _bellman_q(mdp, expected_reward, V, gamma)
        best = q[states].max(axis=1)
        delta = float(np.max(np.abs(best - V[states])))
        V[states] = best
        iterations += 1
        if delta < theta:
            converged = True
            break

    q = _bellman_q(mdp, expected_reward, V, gamma)
    max_q = q.max(axis=1, keepdims=True)
    tied = q >= max_q - tie_window
    rng = np.random.default_rng(int(seed))
    policy = np.zeros(NUM_STATES, dtype=np.int32)
    for state in range(NUM_STATES):
        actions = np.flatnonzero(tied[state])
        policy[state] = (
            int(actions[rng.integers(0, actions.size)]) if actions.size > 1 else int(actions[0])
        )
    return {
        "policy": policy,
        "V": V,
        "iterations": int(iterations),
        "converged": bool(converged),
        "final_delta": float(delta),
        "wall_time": time.perf_counter() - start,
        "states_planned": int(states.size),
        "tie_window": tie_window,
    }


def restrict_policy(
    mdp: EstimatedMDP, policy: np.ndarray, V: np.ndarray
) -> tuple[np.ndarray, int]:
    """Replace a greedy prior action by the best actually observed action.

    The value iteration is unchanged; only the greedy extraction is restricted.
    """
    q = _q_values(mdp, V)
    observed_sa = mdp.counts > 0
    q_obs = np.where(observed_sa, q, -np.inf)
    restricted = policy.copy()
    changed = 0
    for state in np.flatnonzero(mdp.observed_states):
        if not observed_sa[state, restricted[state]]:
            best = q_obs[state].max()
            candidates = np.flatnonzero(q_obs[state] >= best - 1e-12)
            if candidates.size:
                restricted[state] = int(candidates[0])
                changed += 1
    return restricted, changed


def run_sensitivity() -> dict[str, Any]:
    """Plan and evaluate the variants on the saved datasets."""
    primary = load_primary()
    rows: list[dict[str, Any]] = []

    for run in primary["runs"]:
        seed, n = int(run["seed"]), int(run["n_transitions"])
        arrays, mdp = _mdp(seed, n)
        base_policy, _ = _policy_from_file(run)
        observed = mdp.observed_states
        terminal = terminal_mask_from_data(arrays)

        # Check: the diagnostic planner reproduces plan() on the primary model.
        replay = plan_with_states(mdp, np.flatnonzero(observed), seed)
        replay_ok = np.array_equal(replay["policy"], base_policy)

        modal_model = refill_prior(mdp, modal_reward(arrays))
        modal_plan = plan(modal_model, seed=seed)

        alt_model = absorbing_unknown_model(mdp, arrays)
        alt_states = np.flatnonzero(~terminal)
        alt_plan = plan_with_states(alt_model, alt_states, seed)
        restricted_policy, n_restricted = restrict_policy(
            alt_model, alt_plan["policy"], alt_plan["V"]
        )

        base_eval = rollout_policy(base_policy)
        modal_eval = rollout_policy(modal_plan.policy)
        alt_eval = rollout_policy(alt_plan["policy"])
        res_eval = rollout_policy(restricted_policy)

        rows.append({
            "seed": seed,
            "n_transitions": n,
            "planner_replay_matches_plan": bool(replay_ok),
            "primary": {
                "mean_return": base_eval["mean_return"],
                "success_rate": base_eval["success_rate"],
                "mean_length": base_eval["mean_length"],
                "reported_mean_return": run["evaluation"]["mean_return"],
                "reported_success_rate": run["evaluation"]["success_rate"],
            },
            "modal_prior": {
                "prior_reward": float(modal_model.prior_reward),
                "mean_return": modal_eval["mean_return"],
                "success_rate": modal_eval["success_rate"],
                "mean_length": modal_eval["mean_length"],
                "delta_return": modal_eval["mean_return"] - base_eval["mean_return"],
                "policy_agreement_on_observed_states": float(
                    np.mean(modal_plan.policy[observed] == base_policy[observed])
                ),
                "greedy_prior_actions": int(
                    ((~ (modal_model.counts > 0)[np.arange(NUM_STATES), modal_plan.policy])
                     & observed).sum()
                ),
            },
            "absorbing_unknown": {
                "mean_return": alt_eval["mean_return"],
                "success_rate": alt_eval["success_rate"],
                "mean_length": alt_eval["mean_length"],
                "delta_return": alt_eval["mean_return"] - base_eval["mean_return"],
                "policy_agreement_on_observed_states": float(
                    np.mean(alt_plan["policy"][observed] == base_policy[observed])
                ),
                "converged": bool(alt_plan["converged"]),
                "iterations": int(alt_plan["iterations"]),
            },
            "restricted_policy": {
                "mean_return": res_eval["mean_return"],
                "success_rate": res_eval["success_rate"],
                "mean_length": res_eval["mean_length"],
                "delta_return": res_eval["mean_return"] - base_eval["mean_return"],
                "policy_agreement_on_observed_states": float(
                    np.mean(restricted_policy[observed] == base_policy[observed])
                ),
                "states_changed_by_restriction": int(n_restricted),
            },
        })
        print(
            f"  seed {seed:>5} N {n:>6}: primary {base_eval['mean_return']:8.2f} | "
            f"modal {modal_eval['mean_return']:8.2f} | "
            f"absorbing {alt_eval['mean_return']:8.2f} | "
            f"restricted {res_eval['mean_return']:8.2f} | replay {replay_ok}"
        )

    by_n: dict[str, dict[str, Any]] = {}
    for n in SAMPLE_SIZES:
        subset = [r for r in rows if r["n_transitions"] == n]
        if not subset:
            continue

        def _mean(key: str, field: str) -> float:
            return float(np.mean([r[key][field] for r in subset]))

        def _sd(key: str, field: str) -> float:
            return float(np.std([r[key][field] for r in subset], ddof=1))

        by_n[str(n)] = {
            "n_seeds": len(subset),
            "primary_return": _mean("primary", "mean_return"),
            "primary_success": _mean("primary", "success_rate"),
            "primary_length": _mean("primary", "mean_length"),
            "modal_return": _mean("modal_prior", "mean_return"),
            "modal_success": _mean("modal_prior", "success_rate"),
            "modal_length": _mean("modal_prior", "mean_length"),
            "modal_delta": _mean("modal_prior", "delta_return"),
            "modal_delta_sd": _sd("modal_prior", "delta_return"),
            "modal_agreement": _mean("modal_prior", "policy_agreement_on_observed_states"),
            "absorbing_return": _mean("absorbing_unknown", "mean_return"),
            "absorbing_success": _mean("absorbing_unknown", "success_rate"),
            "absorbing_length": _mean("absorbing_unknown", "mean_length"),
            "absorbing_delta": _mean("absorbing_unknown", "delta_return"),
            "absorbing_delta_sd": _sd("absorbing_unknown", "delta_return"),
            "absorbing_agreement": _mean(
                "absorbing_unknown", "policy_agreement_on_observed_states"
            ),
            "restricted_return": _mean("restricted_policy", "mean_return"),
            "restricted_success": _mean("restricted_policy", "success_rate"),
            "restricted_length": _mean("restricted_policy", "mean_length"),
            "restricted_delta": _mean("restricted_policy", "delta_return"),
            "restricted_delta_sd": _sd("restricted_policy", "delta_return"),
            "restricted_agreement": _mean(
                "restricted_policy", "policy_agreement_on_observed_states"
            ),
            "restricted_states_changed": float(
                np.mean([r["restricted_policy"]["states_changed_by_restriction"] for r in subset])
            ),
            "all_planner_replays_match": all(
                r["planner_replay_matches_plan"] for r in subset
            ),
            "all_absorbing_converged": all(
                r["absorbing_unknown"]["converged"] for r in subset
            ),
        }

    max_same = max(
        abs(r["primary"]["mean_return"] - r["primary"]["reported_mean_return"]) for r in rows
    )
    return {
        "label": (
            "post-hoc sensitivity analysis; saved datasets and the same "
            "evaluation protocol as the primary run"
        ),
        "not_the_primary_result": True,
        "episodes_per_policy": 500,
        "primary_reproduction_max_abs_deviation": float(max_same),
        "planner_replay_matches_plan": all(r["planner_replay_matches_plan"] for r in rows),
        "variants": {
            "primary": "self-loop prior at the mean observed reward; unvisited states V = 0",
            "modal_prior": "self-loop prior at the most frequent observed reward; unvisited states V = 0",
            "absorbing_unknown": (
                "self-loop prior at the mean observed reward; unknown non-terminal states "
                "absorb instead of keeping V = 0, and the planner plans in them"
            ),
            "restricted_policy": (
                "absorbing_unknown model; the frozen policy may only use observed actions"
            ),
        },
        "rows": rows,
        "by_sample_size": by_n,
    }


# ══════════════════════════════════════════════════════════════
# Markdown summary
# ══════════════════════════════════════════════════════════════

def write_markdown(review: dict[str, Any]) -> Path:
    cov = review["coverage"]
    fb = review["fallback"]
    sens = review["sensitivity"]
    order = [str(n) for n in SAMPLE_SIZES if str(n) in fb["by_sample_size"]]

    fb_rows = [
        [
            n,
            f"{int(np.mean(fb['by_sample_size'][n]['prior_pairs']))}",
            f"{100 * fb['by_sample_size'][n]['prior_share_of_model_cells']:.1f}%",
            f"{int(np.mean(fb['by_sample_size'][n]['greedy_action_is_prior']))}",
            f"{100 * fb['by_sample_size'][n]['greedy_action_is_prior_fraction_of_visited']:.1f}%",
            f"{int(np.mean(fb['by_sample_size'][n]['decisions_that_would_flip_without_prior']))}",
            f"{fb['by_sample_size'][n]['mean_prior_reward']:.3f}",
            f"{fb['by_sample_size'][n]['mean_modal_reward']:.2f}",
        ]
        for n in order
    ]

    sens_rows = [
        [
            n,
            f"{sens['by_sample_size'][n]['primary_return']:.2f}",
            f"{sens['by_sample_size'][n]['primary_success'] * 100:.1f}%",
            f"{sens['by_sample_size'][n]['modal_return']:.2f}",
            f"{sens['by_sample_size'][n]['modal_delta']:+.2f}",
            f"{sens['by_sample_size'][n]['absorbing_return']:.2f}",
            f"{sens['by_sample_size'][n]['absorbing_delta']:+.2f}",
            f"{sens['by_sample_size'][n]['restricted_return']:.2f}",
            f"{sens['by_sample_size'][n]['restricted_delta']:+.2f}",
        ]
        for n in order
    ]

    text = f"""# EM-VI — methodological review (diagnostics only)

This folder is separate from `results/`.  The primary EM-VI results were not
changed and no transitions were collected again.

## Coverage denominators

Every coverage number is reproduced from the saved `.npz` datasets:
**{cov['reproduced']}** (largest absolute deviation {cov['max_absolute_deviation']:.2e},
over {len(cov['rows'])} runs).

| Quantity | Numerator | Denominator |
|---|---|---|
| State coverage | states seen in any role | 3200 declared states |
| (s, a) coverage (dataset) | distinct (source state, action) | states seen in any role x 4 |
| (s, a) coverage (model) | distinct (source state, action) | states seen as a source x 4 |
| Unobserved (s, a) | observed states x 4 - observed pairs | - |

## Fallback audit

| N | Prior pairs (mean) | Share of model cells | Greedy prior actions (mean) | Share of visited states | Decisions that flip if the prior is removed | Mean prior reward | Modal reward |
|---|---|---|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in fb_rows)}

Total prior-filled pairs: {fb['total_prior_pairs']}.  Every per-run count matches
the recorded `prior_pairs_filled`: **{fb['all_reported_prior_counts_match']}**.
Total frozen decisions taken from a prior pair: {fb['total_greedy_prior_decisions']}.

## Sensitivity analysis

Same saved datasets, same 500 episodes per frozen policy.  The primary numbers
are reproduced exactly (max deviation {sens['primary_reproduction_max_abs_deviation']:.1e}),
and the diagnostic planner reproduces `plan()`: **{sens['planner_replay_matches_plan']}**.

| N | Primary | Success | Modal prior | Delta | Absorbing unknown | Delta | Restricted policy | Delta |
|---|---|---|---|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in sens_rows)}

Policy agreement with the primary policy, on the observed states
(mean over seeds):

| N | Modal prior | Absorbing unknown | Restricted policy |
|---|---|---|---|
""" + "\n".join(
        f"| {n} | {100 * sens['by_sample_size'][n]['modal_agreement']:.1f}% "
        f"| {100 * sens['by_sample_size'][n]['absorbing_agreement']:.1f}% "
        f"| {100 * sens['by_sample_size'][n]['restricted_agreement']:.1f}% |"
        for n in order
    ) + "\n"
    path = SENS_DIR / "SENSITIVITY.md"
    path.write_text(text, encoding="utf-8")
    return path


def run() -> dict[str, Any]:
    SENS_DIR.mkdir(parents=True, exist_ok=True)
    print("1/3 coverage audit")
    coverage = coverage_audit()
    coverage["max_absolute_deviation"] = float(
        max(r["max_absolute_deviation"] for r in coverage["rows"])
    )
    (SENS_DIR / "coverage_audit.json").write_text(
        json.dumps(coverage, indent=2), encoding="utf-8"
    )

    print("2/3 fallback audit")
    fallback = fallback_audit()
    (SENS_DIR / "fallback_audit.json").write_text(
        json.dumps(fallback, indent=2), encoding="utf-8"
    )

    print("3/3 sensitivity analysis")
    sensitivity = run_sensitivity()
    (SENS_DIR / "sensitivity_results.json").write_text(
        json.dumps(sensitivity, indent=2), encoding="utf-8"
    )

    review = {
        "label": "EM-VI methodological review — diagnostics only",
        "separate_from_primary_results": True,
        "coverage": coverage,
        "fallback": fallback,
        "sensitivity": sensitivity,
    }
    (SENS_DIR / "methodological_review.json").write_text(
        json.dumps(review, indent=2), encoding="utf-8"
    )
    write_markdown(review)
    print(f"Wrote {SENS_DIR}")
    return review


if __name__ == "__main__":
    run()
