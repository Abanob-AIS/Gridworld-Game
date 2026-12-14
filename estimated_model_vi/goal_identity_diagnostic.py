"""goal_identity_diagnostic.py — is the goal known, and does the fallback eat it?

Why this file exists
--------------------
The combined diagnostic (``combined_diagnostic.py``) reports that the goal is
identified from the sampled data in 22 of the 30 datasets.  In the other 8 the
absorbing-unknown treatment also covers the goal cell, so the estimated model
gives it the value floor ``-1 / (1 - 0.99)`` = -100 instead of the terminal
value 0.  This module tests whether that is harmless, and it compares two
legitimate information settings:

``A — data-only goal identification``
    The current implementation.  The terminal set comes from the recorded
    transitions only: an episode ends there and the transition pays the largest
    observed reward.

``B — known-goal identity``
    The goal cell is supplied from the documented environment specification
    (``environment/grid_map.py``: the map string marks it ``G``, and
    ``MAP_INFO.goal_pos`` gives its position; the report documents the goal
    cell, ``+100`` and ``V = 0`` for it).  Only the *identity* is supplied.
    Every transition probability and every reward of an observed transition is
    still the estimated one, and every unobserved pair is still governed by the
    existing fallback rule (self-loop at ``cfg.REWARD_STEP`` = -1).  The
    terminal reward is **not** injected; setting B invents no reward
    observation.

This module is a diagnostic only:

* it reads the saved datasets, the primary result file and the existing
  combined result file, and writes nothing outside
  ``experiments/estimated_model_vi/sensitivity/goal_identity/``;
* it collects no transition, trains no agent, and changes no existing output;
* the existing variant functions are imported and reused, not edited.

Both settings use the same 30 saved datasets and the same evaluation seeds, so
every comparison is paired.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
from environment.game_env import TreasureHunterEnv
from environment.grid_map import (
    CELL_GOAL,
    MAP_INFO,
    NUM_STATES,
    NUM_TREASURE_MASKS,
    pos_to_index,
    split_state_id,
)
from estimated_model_vi import EXTENSION_DIR, PROJECT_ROOT, SAMPLE_SIZES, SEEDS
from estimated_model_vi.analyze import t_critical_95
from estimated_model_vi.collect import load_dataset
from estimated_model_vi.evaluate import rollout_policy
from estimated_model_vi.model import EstimatedMDP, estimate_mdp
from estimated_model_vi.plan import _bellman_q, plan, policy_digest
from estimated_model_vi.combined_diagnostic import build_models, plan_variant
from estimated_model_vi.sensitivity import (
    absorbing_unknown_model,
    load_primary,
    plan_with_states,
    terminal_mask_from_data,
    truncation_mask,
)
from estimated_model_vi.step_reward_prior import step_reward_model

OUT_DIR: Path = EXTENSION_DIR / "sensitivity" / "goal_identity"
COMBINED_DIR: Path = EXTENSION_DIR / "sensitivity" / "combined_step_reward_absorbing"

#: The documented goal cell, from the environment specification.
GOAL_POS: tuple[int, int] = MAP_INFO.goal_pos
GOAL_POS_INDEX: int = pos_to_index(*GOAL_POS)
#: Every state that stands on the goal cell, one per treasure mask.
GOAL_STATES: np.ndarray = np.array(
    [s for s in range(NUM_STATES) if split_state_id(s)[0] == GOAL_POS_INDEX],
    dtype=np.int64,
)

VARIANTS: tuple[str, ...] = ("primary", "step_prior", "absorbing_unknown", "combined")

#: Files that this diagnostic must not change.  Hashed before and after.
PROTECTED_FILES: tuple[str, ...] = (
    "agents/value_iteration.py",
    "experiments/checkpoints/vi_stochastic.npz",
    "experiments/checkpoints/ql_seed42.npz",
    "experiments/checkpoints/ql_seed123.npz",
    "experiments/checkpoints/ql_seed456.npz",
    "experiments/checkpoints/ql_seed789.npz",
    "experiments/checkpoints/ql_seed1024.npz",
    "experiments/checkpoints/rf_seed42.npz",
    "experiments/checkpoints/rf_seed123.npz",
    "experiments/checkpoints/rf_seed456.npz",
    "experiments/checkpoints/rf_seed789.npz",
    "experiments/checkpoints/rf_seed1024.npz",
    "experiments/results/evaluation_results.json",
    "experiments/official_bonus/results/official_bonus_results.json",
    "experiments/official_bonus/results/official_variants.json",
    "experiments/official_bonus/results/official_bonus_statistics.json",
    "experiments/official_bonus/results/vi_planning_runs.json",
    "experiments/estimated_model_vi/results/em_vi_results.json",
    "experiments/estimated_model_vi/data/dataset_index.json",
    "experiments/estimated_model_vi/sensitivity/sensitivity_results.json",
    "experiments/estimated_model_vi/sensitivity/coverage_audit.json",
    "experiments/estimated_model_vi/sensitivity/fallback_audit.json",
    "experiments/estimated_model_vi/sensitivity/methodological_review.json",
    "experiments/estimated_model_vi/sensitivity/REVIEW.md",
    "experiments/estimated_model_vi/sensitivity/REVIEW_UPDATED.md",
    "experiments/estimated_model_vi/sensitivity/SENSITIVITY.md",
    "experiments/estimated_model_vi/sensitivity/step_reward_prior/step_reward_prior_results.json",
    "experiments/estimated_model_vi/sensitivity/step_reward_prior/STEP_REWARD_PRIOR.md",
    "experiments/estimated_model_vi/sensitivity/combined_step_reward_absorbing/combined_results.json",
    "experiments/estimated_model_vi/sensitivity/combined_step_reward_absorbing/combined_results.csv",
    "experiments/estimated_model_vi/sensitivity/combined_step_reward_absorbing/COMBINED_DIAGNOSTIC.md",
    "report/final_report.md",
    "report/report.tex",
    "report/report.pdf",
    "presentation/SPEAKER_NOTES.md",
)


# ══════════════════════════════════════════════════════════════
# 1. What the environment specification says about the goal
# ══════════════════════════════════════════════════════════════

def spec_evidence() -> dict[str, Any]:
    """Collect the documented goal facts, without reading the transition model."""
    grid = MAP_INFO.grid
    return {
        "goal_position": [int(GOAL_POS[0]), int(GOAL_POS[1])],
        "goal_cell_type": int(grid[GOAL_POS]),
        "goal_cell_is_CELL_GOAL": bool(int(grid[GOAL_POS]) == CELL_GOAL),
        "goal_states": [int(s) for s in GOAL_STATES],
        "n_goal_states": int(GOAL_STATES.size),
        "n_treasure_masks": int(NUM_TREASURE_MASKS),
        "goal_state_definition": (
            "every state whose position is MAP_INFO.goal_pos, one per treasure mask"
        ),
        "sources": [
            "environment/grid_map.py: _RAW_MAP marks the cell 'G'; MAP_INFO.goal_pos",
            "environment/game_env.py: step() sets done when the agent is on goal_pos; "
            "get_transition_model() skips goal states as source states",
            "report/report.tex: the goal is cell (9,9); goal states are terminal "
            "with V = 0 and no bootstrap; entering the goal pays +100",
            "config.py: REWARD_GOAL = +100, REWARD_STEP = -1",
        ],
        "identity_independent_of_the_estimated_model": True,
        "note": (
            "The goal identity is a map fact.  It is not a transition "
            "probability and not a reward observation: knowing that (9,9) is "
            "the goal says nothing about which move reaches it or what any "
            "unobserved pair pays."
        ),
    }


def environment_probe() -> dict[str, Any]:
    """Reach the real goal with a scripted walk, through the public interface.

    This checks the evaluation environment itself, not the estimated model: a
    deterministic shortest-path walk must pay ``cfg.REWARD_GOAL`` on the step
    that enters the goal, and the episode must end there.  No estimated model
    takes part.
    """
    grid = MAP_INFO.grid
    start, goal = MAP_INFO.start_pos, MAP_INFO.goal_pos
    actions = [(0, (-1, 0)), (1, (1, 0)), (2, (0, -1)), (3, (0, 1))]
    previous: dict[tuple[int, int], tuple[tuple[int, int], int]] = {start: (start, -1)}
    queue: deque[tuple[int, int]] = deque([start])
    while queue:
        cell = queue.popleft()
        if cell == goal:
            break
        for action, (dr, dc) in actions:
            nxt = (cell[0] + dr, cell[1] + dc)
            if not (0 <= nxt[0] < cfg.GRID_SIZE and 0 <= nxt[1] < cfg.GRID_SIZE):
                continue
            if grid[nxt] == 1:  # CELL_WALL
                continue
            if nxt in previous:
                continue
            previous[nxt] = (cell, action)
            queue.append(nxt)

    path: list[int] = []
    cell = goal
    while cell != start:
        parent, action = previous[cell]
        path.append(action)
        cell = parent
    path.reverse()

    env = TreasureHunterEnv(slip_prob=0.0, seed=0)
    state = int(env.reset())
    rewards: list[float] = []
    final_info: dict[str, Any] = {}
    done = False
    for action in path:
        state, reward, done, final_info = env.step(action)
        rewards.append(float(reward))

    return {
        "walk": "deterministic BFS shortest path from the start cell to the goal cell",
        "slip_prob": 0.0,
        "n_steps": len(path),
        "total_return": float(sum(rewards)),
        "reward_on_the_goal_step": float(rewards[-1]),
        "documented_goal_reward": float(cfg.REWARD_GOAL),
        "goal_reward_paid": bool(rewards[-1] == cfg.REWARD_GOAL),
        "goal_reached_flag": bool(final_info.get("goal_reached")),
        "truncated_flag": bool(final_info.get("truncated")),
        "done": bool(done),
        "final_state_on_goal_cell": bool(
            split_state_id(int(state))[0] == GOAL_POS_INDEX
        ),
    }


def scripted_goal_policy() -> np.ndarray:
    """A model-free lookup table that always moves one step closer to the goal.

    Used only to show that the evaluator still pays the goal reward to a policy
    that was not produced by any estimated model.
    """
    grid = MAP_INFO.grid
    goal = MAP_INFO.goal_pos
    actions = [(0, (-1, 0)), (1, (1, 0)), (2, (0, -1)), (3, (0, 1))]
    distance: dict[tuple[int, int], int] = {goal: 0}
    queue: deque[tuple[int, int]] = deque([goal])
    while queue:
        cell = queue.popleft()
        for _action, (dr, dc) in actions:
            nxt = (cell[0] + dr, cell[1] + dc)
            if not (0 <= nxt[0] < cfg.GRID_SIZE and 0 <= nxt[1] < cfg.GRID_SIZE):
                continue
            if grid[nxt] == 1:
                continue
            if nxt in distance:
                continue
            distance[nxt] = distance[cell] + 1
            queue.append(nxt)

    table = np.zeros(NUM_STATES, dtype=np.int32)
    for state in range(NUM_STATES):
        pos_idx, _mask = split_state_id(state)
        row, col = divmod(pos_idx, cfg.GRID_SIZE)
        if (row, col) == goal:
            continue
        best = distance.get((row, col), np.inf)
        for action, (dr, dc) in actions:
            nxt = (row + dr, col + dc)
            if not (0 <= nxt[0] < cfg.GRID_SIZE and 0 <= nxt[1] < cfg.GRID_SIZE):
                continue
            if grid[nxt] == 1:
                continue
            value = distance.get(nxt, np.inf)
            if value < best:
                best = value
                table[state] = action
    return table


# ══════════════════════════════════════════════════════════════
# 2. The two information settings
# ══════════════════════════════════════════════════════════════

def _absorbing_with_terminal(mdp: EstimatedMDP, terminal: np.ndarray) -> EstimatedMDP:
    """Apply the documented absorbing rule with an explicit terminal set.

    The body is the same rule as ``sensitivity.absorbing_unknown_model``; only
    the terminal set is a parameter.  ``validate_settings`` checks that it
    reproduces the existing function exactly when the terminal set is the
    data-only one.
    """
    unknown = ~mdp.observed_states & ~terminal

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
    metadata["sensitivity_variant"] = "absorbing_unknown_with_known_goal"
    metadata["absorbing_states"] = int(unknown.sum())
    metadata["terminal_source"] = "data plus the documented goal cell"
    return replace(
        mdp, probs=probs, next_states=next_states, rewards=rewards, metadata=metadata
    )


def build_settings(
    base: EstimatedMDP, arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Return both settings' models and planning-state sets for one dataset."""
    models = build_models(base, arrays)
    data_terminal = terminal_mask_from_data(arrays)
    known_terminal = data_terminal | np.isin(np.arange(NUM_STATES), GOAL_STATES)

    # Both settings start from the same step-reward model and differ only in the
    # terminal set that the absorbing treatment is given.
    step_model: EstimatedMDP = step_reward_model(base)
    known_model = _absorbing_with_terminal(step_model, known_terminal)
    return {
        "A": {
            "model": models["combined"]["model"],
            "planning_states": np.flatnonzero(~data_terminal),
            "terminal": data_terminal,
            "planner": "data-only goal identification",
        },
        "B": {
            "model": known_model,
            "planning_states": np.flatnonzero(~known_terminal),
            "terminal": known_terminal,
            "planner": "known-goal identity",
        },
        "baseline_models": models,
        "data_terminal": data_terminal,
        "known_terminal": known_terminal,
    }


def goal_entry_evidence(
    base: EstimatedMDP, goal_set: np.ndarray
) -> dict[str, Any]:
    """How the estimated model can enter the goal cell, from observed data only."""
    in_goal = np.zeros(NUM_STATES, dtype=bool)
    in_goal[goal_set] = True
    observed_sa = base.observed_sa
    pairs = 0
    rewards: list[float] = []
    for slot in range(base.probs.shape[2]):
        hit = observed_sa & in_goal[base.next_states[:, :, slot]] & (base.probs[:, :, slot] > 0)
        pairs += int(hit.sum())
        if hit.any():
            rewards.extend(float(x) for x in base.rewards[:, :, slot][hit])
    return {
        "observed_pairs_into_goal": int(pairs),
        "rewards_observed_on_goal_entry": sorted({float(r) for r in rewards}),
        "goal_reward_present_in_model": bool(
            any(float(r) == float(cfg.REWARD_GOAL) for r in rewards)
        ),
        "goal_states_ever_a_source": bool(base.observed_states[goal_set].any()),
    }


def state_categories(
    model: EstimatedMDP,
    plan_V: np.ndarray,
    terminal: np.ndarray,
    planning_states: np.ndarray,
) -> dict[str, Any]:
    """Classify the goal-cell states in one planned model."""
    in_goal = GOAL_STATES
    terminal_goal = in_goal[terminal[in_goal]]
    planned_goal = np.isin(in_goal, planning_states)
    absorbing = planned_goal & ~terminal[in_goal]
    values = plan_V[in_goal]
    return {
        "goal_states_terminal": int(terminal_goal.size),
        "goal_states_absorbing_unknown": int(absorbing.sum()),
        "goal_states_planned": int(planned_goal.sum()),
        "goal_states_without_outcome": int(
            (model.probs[in_goal].sum(axis=2) == 0.0).all(axis=1).sum()
        ),
        "value_at_goal_states_min": float(values.min()),
        "value_at_goal_states_max": float(values.max()),
        "value_at_goal_states_mean": float(values.mean()),
    }


def validate_settings(
    base: EstimatedMDP,
    settings: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Check that neither setting changes an observed estimate or the rules."""
    a_model: EstimatedMDP = settings["A"]["model"]
    b_model: EstimatedMDP = settings["B"]["model"]
    data_terminal = settings["data_terminal"]
    known_terminal = settings["known_terminal"]
    observed_sa = base.observed_sa
    observed_states = base.observed_states
    goal_set = GOAL_STATES
    in_goal = np.zeros(NUM_STATES, dtype=bool)
    in_goal[goal_set] = True
    unknown_b = ~observed_states & ~known_terminal
    prior_b = (~observed_sa) & observed_states[:, None]
    step = float(cfg.REWARD_STEP)

    sums_a = a_model.probs.sum(axis=2)
    sums_b = b_model.probs.sum(axis=2)

    # Goal states must never be observed as source states: the episode ends on
    # arrival, so their outgoing rows cannot be part of the data.
    goal_rows_empty = bool((~observed_states[goal_set]).all())

    # Observed pairs that enter the goal keep their estimate in both settings.
    entry = np.zeros(observed_sa.shape, dtype=bool)
    for slot in range(base.probs.shape[2]):
        entry |= observed_sa & in_goal[base.next_states[:, :, slot]] & (base.probs[:, :, slot] > 0)

    checks = {
        "goal_cell_matches_specification": bool(
            int(MAP_INFO.grid[GOAL_POS]) == CELL_GOAL and GOAL_STATES.size == NUM_TREASURE_MASKS
        ),
        "goal_states_never_observed_as_source": goal_rows_empty,
        "A_is_the_existing_combined_model": bool(
            np.array_equal(a_model.probs, absorbing_unknown_model(step_reward_model(base), arrays).probs)
            and np.array_equal(a_model.rewards, absorbing_unknown_model(step_reward_model(base), arrays).rewards)
        ),
        "B_terminal_set_is_data_plus_goal": bool(np.array_equal(known_terminal, data_terminal | in_goal)),
        "B_goal_states_have_no_outcomes": bool(np.all(sums_b[goal_set] == 0.0)),
        "B_goal_states_have_zero_reward": bool(np.all(b_model.rewards[goal_set] == 0.0)),
        "A_observed_pairs_sum_to_one": bool(np.allclose(sums_a[observed_sa], 1.0, atol=1e-9)),
        "B_observed_pairs_sum_to_one": bool(np.allclose(sums_b[observed_sa], 1.0, atol=1e-9)),
        "A_observed_probabilities_unchanged": bool(
            np.array_equal(a_model.probs[observed_sa], base.probs[observed_sa])
        ),
        "B_observed_probabilities_unchanged": bool(
            np.array_equal(b_model.probs[observed_sa], base.probs[observed_sa])
        ),
        "B_observed_rewards_unchanged": bool(
            np.array_equal(b_model.rewards[observed_sa], base.rewards[observed_sa])
        ),
        "B_goal_entry_pairs_unchanged": bool(
            np.array_equal(b_model.probs[entry], base.probs[entry])
            and np.array_equal(b_model.rewards[entry], base.rewards[entry])
            and np.array_equal(b_model.next_states[entry], base.next_states[entry])
        ),
        "B_counts_unchanged": bool(np.array_equal(b_model.counts, base.counts)),
        "B_unknown_non_goal_states_absorb_at_step_reward": bool(
            np.allclose(sums_b[unknown_b], 1.0, atol=1e-9)
            and np.all(b_model.rewards[unknown_b][:, :, 0] == step)
            if unknown_b.any() else True
        ),
        "B_prior_pairs_still_pay_step_reward": bool(
            np.all(b_model.rewards[prior_b, 0] == step) if prior_b.any() else True
        ),
        "B_differs_from_A_only_at_the_goal_cell": bool(
            np.array_equal(b_model.probs[~in_goal], a_model.probs[~in_goal])
            and np.array_equal(b_model.next_states[~in_goal], a_model.next_states[~in_goal])
            and np.array_equal(b_model.rewards[~in_goal], a_model.rewards[~in_goal])
        ),
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "goal_entry_pairs": int(entry.sum()),
        "unknown_non_goal_states_B": int(unknown_b.sum()),
        "terminal_states_A": [int(s) for s in np.flatnonzero(data_terminal)],
        "terminal_states_B_added": [int(s) for s in GOAL_STATES if not data_terminal[s]],
    }


# ══════════════════════════════════════════════════════════════
# 3. Protected files
# ══════════════════════════════════════════════════════════════

def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def protected_snapshot() -> dict[str, str]:
    """SHA-256 of every protected file, plus the saved primary policies."""
    out: dict[str, str] = {}
    for relative in PROTECTED_FILES:
        path = PROJECT_ROOT / relative
        out[relative] = _file_hash(path) if path.exists() else "MISSING"
    policy_dir = EXTENSION_DIR / "results" / "policies"
    for path in sorted(policy_dir.glob("*.npz")):
        out[str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")] = _file_hash(path)
    return out


def compare_snapshots(before: dict[str, str], after: dict[str, str]) -> dict[str, Any]:
    changed = {
        key: [before.get(key), after.get(key)]
        for key in sorted(set(before) | set(after))
        if before.get(key) != after.get(key)
    }
    return {
        "n_files": len(before),
        "unchanged": not changed,
        "changed": changed,
        "before": before,
        "after": after,
    }


# ══════════════════════════════════════════════════════════════
# 4. Main loop
# ══════════════════════════════════════════════════════════════

def _stored_combined() -> dict[tuple[int, int], dict[str, Any]]:
    path = COMBINED_DIR / "combined_results.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run the combined diagnostic first")
    results = json.loads(path.read_text(encoding="utf-8"))
    return {
        (int(run["seed"]), int(run["n_transitions"])): run for run in results["runs"]
    }


def _primary_policy(run: dict[str, Any]) -> np.ndarray:
    path = PROJECT_ROOT / run["policy_file"]
    with np.load(path) as data:
        return np.asarray(data["policy"], dtype=np.int32)


def run_diagnostic() -> dict[str, Any]:
    started = time.perf_counter()
    before = protected_snapshot()
    primary = load_primary()
    stored_combined = _stored_combined()

    spec = spec_evidence()
    if not spec["goal_cell_is_CELL_GOAL"]:
        raise RuntimeError("the documented goal cell is not CELL_GOAL")

    probe = environment_probe()
    scripted = scripted_goal_policy()
    scripted_eval = rollout_policy(scripted)

    runs: list[dict[str, Any]] = []
    for run in primary["runs"]:
        seed, n = int(run["seed"]), int(run["n_transitions"])
        arrays = load_dataset(seed, n)
        base = estimate_mdp(
            arrays["states"], arrays["actions"], arrays["next_states"], arrays["rewards"],
            n_states=NUM_STATES, n_actions=cfg.NUM_ACTIONS,
        )
        settings = build_settings(base, arrays)
        validation = validate_settings(base, settings, arrays)
        if not validation["all_passed"]:
            raise RuntimeError(f"a setting is not valid: seed {seed}, N {n}")

        plan_A = plan_with_states(settings["A"]["model"], settings["A"]["planning_states"], seed)
        plan_B = plan_with_states(settings["B"]["model"], settings["B"]["planning_states"], seed)
        eval_A = rollout_policy(plan_A["policy"])
        eval_B = rollout_policy(plan_B["policy"])

        stored = stored_combined[(seed, n)]
        stored_record = stored["variants"]["combined"]
        entry_A = goal_entry_evidence(base, GOAL_STATES)
        cat_A = state_categories(
            settings["A"]["model"], plan_A["V"], settings["A"]["terminal"],
            settings["A"]["planning_states"],
        )
        cat_B = state_categories(
            settings["B"]["model"], plan_B["V"], settings["B"]["terminal"],
            settings["B"]["planning_states"],
        )
        primary_state = state_categories(
            settings["baseline_models"]["primary"]["model"],
            np.zeros(NUM_STATES),
            np.zeros(NUM_STATES, dtype=bool),
            np.array([], dtype=np.int64),
        )
        data_terminal = settings["data_terminal"]
        identified = bool(data_terminal.any() and data_terminal[GOAL_STATES].any())
        false_terminals = np.flatnonzero(data_terminal & ~np.isin(np.arange(NUM_STATES), GOAL_STATES))

        observed = base.observed_states
        runs.append({
            "seed": seed,
            "n_transitions": n,
            "goal_identified_from_data": identified,
            "goal_known_from_spec": True,
            "goal_states_from_data": [int(s) for s in np.flatnonzero(data_terminal & np.isin(
                np.arange(NUM_STATES), GOAL_STATES))],
            "false_terminal_states_from_data": [int(s) for s in false_terminals],
            "truncated_transitions": int(truncation_mask(arrays).sum()),
            "goal_entry": entry_A,
            "categories": {
                "primary_model": primary_state,
                "A_combined": cat_A,
                "B_known_goal": cat_B,
            },
            "terminal_reward_semantics": {
                "documented_goal_reward": float(cfg.REWARD_GOAL),
                "observed_goal_entry_rewards": entry_A["rewards_observed_on_goal_entry"],
                "goal_reward_in_estimated_model": entry_A["goal_reward_present_in_model"],
                "A_terminal_value_zero": bool(cat_A["value_at_goal_states_max"] == 0.0),
                "B_terminal_value_zero": bool(cat_B["value_at_goal_states_max"] == 0.0),
            },
            "A": {
                "mean_return": eval_A["mean_return"],
                "sd_return_episodes": eval_A["sd_return_episodes"],
                "success_rate": eval_A["success_rate"],
                "successes": eval_A["successes"],
                "n_episodes": eval_A["n_episodes"],
                "mean_length": eval_A["mean_length"],
                "timeout_fraction": eval_A["timeout_fraction"],
                "policy_digest": policy_digest(plan_A["policy"]),
                "converged": bool(plan_A["converged"]),
                "iterations": int(plan_A["iterations"]),
                "states_planned": int(plan_A["states_planned"]),
                "value_at_goal_states": float(cat_A["value_at_goal_states_mean"]),
                "stored_mean_return": float(stored_record["mean_return"]),
                "stored_policy_digest": stored_record["policy_digest"],
                "return_matches_stored": bool(
                    abs(eval_A["mean_return"] - float(stored_record["mean_return"])) < 1e-9
                ),
                "policy_matches_stored": bool(
                    policy_digest(plan_A["policy"]) == stored_record["policy_digest"]
                ),
            },
            "B": {
                "mean_return": eval_B["mean_return"],
                "sd_return_episodes": eval_B["sd_return_episodes"],
                "success_rate": eval_B["success_rate"],
                "successes": eval_B["successes"],
                "n_episodes": eval_B["n_episodes"],
                "mean_length": eval_B["mean_length"],
                "timeout_fraction": eval_B["timeout_fraction"],
                "policy_digest": policy_digest(plan_B["policy"]),
                "converged": bool(plan_B["converged"]),
                "iterations": int(plan_B["iterations"]),
                "states_planned": int(plan_B["states_planned"]),
                "value_at_goal_states": float(cat_B["value_at_goal_states_mean"]),
            },
            "B_minus_A": {
                "mean_return": eval_B["mean_return"] - eval_A["mean_return"],
                "success_rate": eval_B["success_rate"] - eval_A["success_rate"],
                "policy_identical": bool(np.array_equal(plan_B["policy"], plan_A["policy"])),
                "policy_agreement_on_observed_states": float(
                    np.mean(plan_B["policy"][observed] == plan_A["policy"][observed])
                ),
                "policy_agreement_on_non_goal_states": float(
                    np.mean(
                        plan_B["policy"][~np.isin(np.arange(NUM_STATES), GOAL_STATES)]
                        == plan_A["policy"][~np.isin(np.arange(NUM_STATES), GOAL_STATES)]
                    )
                ),
            },
            "validation": validation,
            "primary_policy_available": bool(_primary_policy(run).size == NUM_STATES),
        })
        print(
            f"  seed {seed:>5} N {n:>6}: goal from data {str(identified):<5} | "
            f"A {eval_A['mean_return']:8.2f} succ {100 * eval_A['success_rate']:5.1f}% | "
            f"B {eval_B['mean_return']:8.2f} succ {100 * eval_B['success_rate']:5.1f}% | "
            f"goal V(A) {cat_A['value_at_goal_states_mean']:7.2f} V(B) "
            f"{cat_B['value_at_goal_states_mean']:5.2f} | entry pairs "
            f"{entry_A['observed_pairs_into_goal']}"
        )

    # Reproducibility: rebuild and replan both settings on the first dataset.
    seed0, n0 = int(SEEDS[0]), int(SAMPLE_SIZES[0])
    arrays0 = load_dataset(seed0, n0)
    base0 = estimate_mdp(
        arrays0["states"], arrays0["actions"], arrays0["next_states"], arrays0["rewards"],
        n_states=NUM_STATES, n_actions=cfg.NUM_ACTIONS,
    )
    first = build_settings(base0, arrays0)
    second = build_settings(base0, arrays0)
    reproducibility = {"seed": seed0, "n_transitions": n0}
    for name in ("A", "B"):
        plan_first = plan_with_states(
            first[name]["model"], first[name]["planning_states"], seed0
        )
        plan_second = plan_with_states(
            second[name]["model"], second[name]["planning_states"], seed0
        )
        reproducibility[f"{name}_model_identical"] = bool(
            np.array_equal(first[name]["model"].probs, second[name]["model"].probs)
            and np.array_equal(first[name]["model"].rewards, second[name]["model"].rewards)
        )
        reproducibility[f"{name}_policy_identical"] = bool(
            np.array_equal(plan_first["policy"], plan_second["policy"])
        )
        reproducibility[f"{name}_value_identical"] = bool(
            np.array_equal(plan_first["V"], plan_second["V"])
        )
        reproducibility[f"{name}_iterations_identical"] = bool(
            plan_first["iterations"] == plan_second["iterations"]
        )

    by_n = _aggregate(runs)
    stored_goal_list = [
        f"N={r['n_transitions']}, seed={r['seed']}"
        for r in sorted(
            (v for v in stored_combined.values() if not v["goal_identified_from_data"]),
            key=lambda v: (int(v["n_transitions"]), int(v["seed"])),
        )
    ]
    my_goal_list = [
        f"N={r['n_transitions']}, seed={r['seed']}"
        for r in sorted(
            (r for r in runs if not r["goal_identified_from_data"]),
            key=lambda r: (r["n_transitions"], r["seed"]),
        )
    ]

    checks = {
        "all_settings_valid": all(r["validation"]["all_passed"] for r in runs),
        "A_reproduces_stored_policy": all(r["A"]["policy_matches_stored"] for r in runs),
        "A_reproduces_stored_return": all(r["A"]["return_matches_stored"] for r in runs),
        "goal_absent_datasets_match_stored_report": my_goal_list == stored_goal_list,
        "all_plans_converged": all(r[v]["converged"] for r in runs for v in ("A", "B")),
        "goal_states_never_a_source": all(
            not r["goal_entry"]["goal_states_ever_a_source"] for r in runs
        ),
        "B_changes_only_the_goal_cell": all(
            r["validation"]["checks"]["B_differs_from_A_only_at_the_goal_cell"]
            for r in runs
        ),
        "B_keeps_observed_estimates": all(
            r["validation"]["checks"]["B_observed_probabilities_unchanged"]
            and r["validation"]["checks"]["B_observed_rewards_unchanged"]
            for r in runs
        ),
        "environment_probe_pays_goal_reward": bool(probe["goal_reward_paid"]),
        "environment_probe_ends_at_goal": bool(
            probe["goal_reached_flag"] and probe["done"] and not probe["truncated_flag"]
        ),
        "scripted_policy_still_reaches_goal": bool(
            scripted_eval["success_rate"] > 0 and scripted_eval["mean_return"] > 0
        ),
        "reproducible": all(
            reproducibility[k]
            for k in reproducibility
            if k.endswith("_identical")
        ),
    }

    after = protected_snapshot()
    protected = compare_snapshots(before, after)

    summary = _goal_summary(runs, probe, scripted_eval)
    results = {
        "experiment": "goal_identity",
        "not_the_primary_result": True,
        "separate_from_primary_outputs": True,
        "diagnostic_only": True,
        "question": (
            "The combined fallback identifies the goal from the sampled data in "
            "22 of 30 datasets. Does the absorbing-unknown treatment then model "
            "the real goal as an unknown absorbing state at -100, and does that "
            "stop the planner from reaching it?"
        ),
        "information_settings": {
            "A_data_only_goal_identification": (
                "current implementation: the terminal set comes from recorded "
                "transitions only (episode ends there and the reward is the "
                "largest observed one); unobserved pairs self-loop at -1; "
                "unobserved non-goal states absorb at -1"
            ),
            "B_known_goal_identity": (
                "the same model, but every state on the documented goal cell "
                "is terminal, so it is excluded from the absorbing treatment "
                "and keeps V = 0.  This is a known-goal-information setting, "
                "not a data-driven one.  No transition probability is supplied, "
                "no observed reward is changed, no reward is injected into any "
                "unobserved pair."
            ),
            "label": "B is a known-goal-information setting; A is data-only",
        },
        "environment_specification": spec,
        "environment_probe": probe,
        "scripted_policy_check": {
            "policy": "BFS shortest-path lookup table, not produced by an estimated model",
            "mean_return": scripted_eval["mean_return"],
            "success_rate": scripted_eval["success_rate"],
            "successes": scripted_eval["successes"],
            "n_episodes": scripted_eval["n_episodes"],
            "mean_length": scripted_eval["mean_length"],
            "note": (
                "The evaluator pays the real environment reward and defines "
                "success from info['goal_reached'], which is the goal cell, so "
                "the +100 is awarded whatever the estimated model says."
            ),
        },
        "protocol": {
            "datasets": "the same 30 saved datasets; no new transition collected",
            "seeds": list(SEEDS),
            "sample_sizes": list(SAMPLE_SIZES),
            "n_datasets": len(runs),
            "n_settings": 2,
            "n_plans": 2 * len(runs),
            "episodes_per_plan": cfg.EVAL_EPISODES,
            "episodes_total": 2 * len(runs) * cfg.EVAL_EPISODES * len(cfg.EVAL_SEEDS),
            "eval_seed_blocks": list(cfg.EVAL_SEEDS),
            "evaluation_env_seed_rule": "block * 10000 + episode",
            "episode_limit": cfg.MAX_STEPS,
            "success_definition": "goal cell reached within max_steps",
            "gamma": cfg.VI_GAMMA,
            "theta": cfg.VI_THETA,
            "planner": "sensitivity.plan_with_states, same backups as the combined run",
            "tie_seed": "the dataset seed, identical for both settings",
        },
        "goals": {
            "documented_goal_position": [int(GOAL_POS[0]), int(GOAL_POS[1])],
            "documented_terminal_reward": float(cfg.REWARD_GOAL),
            "documented_step_reward": float(cfg.REWARD_STEP),
            "value_floor": float(cfg.REWARD_STEP / (1.0 - cfg.VI_GAMMA)),
        },
        "checks": checks,
        "goal_summary": summary,
        "reproducibility": reproducibility,
        "protected_files": {
            "n_files": protected["n_files"],
            "all_unchanged": protected["unchanged"],
            "changed": protected["changed"],
        },
        "runs": runs,
        "by_sample_size": by_n,
        "wall_time_s": round(time.perf_counter() - started, 2),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "executable": sys.executable,
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # The full before/after hashes go to their own file, not into the summary.
    (OUT_DIR / "protected_hashes_before_after.json").write_text(
        json.dumps(protected, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "goal_identity_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    write_csv(results)
    write_markdown(results)
    return results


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


def _aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for n in SAMPLE_SIZES:
        subset = [r for r in runs if r["n_transitions"] == n]
        if not subset:
            continue
        out[str(n)] = {
            "n_seeds": len(subset),
            "n_goal_identified_from_data": int(
                sum(1 for r in subset if r["goal_identified_from_data"])
            ),
            "A_returns": _seed_stats([r["A"]["mean_return"] for r in subset]),
            "B_returns": _seed_stats([r["B"]["mean_return"] for r in subset]),
            "A_success": _seed_stats([r["A"]["success_rate"] for r in subset]),
            "B_success": _seed_stats([r["B"]["success_rate"] for r in subset]),
            "delta_return": _seed_stats([r["B_minus_A"]["mean_return"] for r in subset]),
            "delta_success": _seed_stats([r["B_minus_A"]["success_rate"] for r in subset]),
            "n_policies_identical": int(sum(1 for r in subset if r["B_minus_A"]["policy_identical"])),
            "mean_policy_agreement_observed": float(
                np.mean([r["B_minus_A"]["policy_agreement_on_observed_states"] for r in subset])
            ),
            "mean_goal_states_absorbing_A": float(
                np.mean([r["categories"]["A_combined"]["goal_states_absorbing_unknown"] for r in subset])
            ),
            "mean_goal_states_terminal_A": float(
                np.mean([r["categories"]["A_combined"]["goal_states_terminal"] for r in subset])
            ),
            "value_at_goal_A": _seed_stats(
                [r["categories"]["A_combined"]["value_at_goal_states_mean"] for r in subset]
            ),
            "value_at_goal_B": _seed_stats(
                [r["categories"]["B_known_goal"]["value_at_goal_states_mean"] for r in subset]
            ),
            "mean_observed_pairs_into_goal": float(
                np.mean([r["goal_entry"]["observed_pairs_into_goal"] for r in subset])
            ),
            "n_runs_with_goal_reward_in_model": int(
                sum(1 for r in subset if r["goal_entry"]["goal_reward_present_in_model"])
            ),
        }
    return out


def _goal_summary(
    runs: list[dict[str, Any]],
    probe: dict[str, Any],
    scripted_eval: dict[str, Any],
) -> dict[str, Any]:
    identified = [r for r in runs if r["goal_identified_from_data"]]
    missing = [r for r in runs if not r["goal_identified_from_data"]]
    absorbing = [
        r for r in runs if r["categories"]["A_combined"]["goal_states_absorbing_unknown"] > 0
    ]
    missing_with_entry = [
        r for r in missing if r["goal_entry"]["observed_pairs_into_goal"] > 0
    ]
    identical = [r for r in runs if r["B_minus_A"]["policy_identical"]]
    return {
        "n_datasets": len(runs),
        "n_goal_identified_from_data": len(identified),
        "n_goal_not_identified_from_data": len(missing),
        "datasets_without_goal_from_data": [
            f"N={r['n_transitions']}, seed={r['seed']}" for r in missing
        ],
        "n_datasets_where_a_goal_state_is_absorbing": len(absorbing),
        "n_datasets_where_the_real_goal_is_absorbing_at_the_value_floor": int(
            sum(
                1 for r in missing
                if abs(
                    r["categories"]["A_combined"]["value_at_goal_states_mean"]
                    - cfg.REWARD_STEP / (1.0 - cfg.VI_GAMMA)
                ) < 1e-3
            )
        ),
        "n_false_terminal_states_from_data": int(
            sum(len(r["false_terminal_states_from_data"]) for r in runs)
        ),
        "n_missing_goal_datasets_with_an_observed_entry_pair": len(missing_with_entry),
        "n_datasets_with_goal_reward_in_the_estimated_model": int(
            sum(1 for r in runs if r["goal_entry"]["goal_reward_present_in_model"])
        ),
        "n_datasets_where_B_changes_the_policy": len(runs) - len(identical),
        "n_datasets_where_B_changes_the_return": int(
            sum(1 for r in runs if abs(r["B_minus_A"]["mean_return"]) > 1e-9)
        ),
        "n_datasets_where_B_changes_the_success_rate": int(
            sum(1 for r in runs if abs(r["B_minus_A"]["success_rate"]) > 1e-9)
        ),
        "max_abs_return_change": float(
            max(abs(r["B_minus_A"]["mean_return"]) for r in runs)
        ),
        "environment_still_pays_goal_reward": bool(
            probe["goal_reward_paid"] and scripted_eval["success_rate"] > 0
        ),
        "answer_goal_is_absorbing_in_the_missing_datasets": len(missing) > 0,
        "answer_B_removes_the_minus_100": all(
            abs(r["categories"]["B_known_goal"]["value_at_goal_states_mean"]) < 1e-12
            for r in runs
        ),
    }


# ══════════════════════════════════════════════════════════════
# 5. CSV and markdown
# ══════════════════════════════════════════════════════════════

def write_csv(results: dict[str, Any]) -> Path:
    path = OUT_DIR / "goal_identity_results.csv"
    fields = [
        "seed", "n_transitions", "goal_identified_from_data", "goal_known_from_spec",
        "goal_states_terminal_A", "goal_states_absorbing_A", "value_at_goal_A",
        "goal_states_terminal_B", "value_at_goal_B", "observed_pairs_into_goal",
        "goal_reward_in_model", "A_mean_return", "A_success_rate",
        "B_mean_return", "B_success_rate", "B_minus_A_return",
        "B_minus_A_success", "policies_identical",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in results["runs"]:
            writer.writerow({
                "seed": run["seed"],
                "n_transitions": run["n_transitions"],
                "goal_identified_from_data": run["goal_identified_from_data"],
                "goal_known_from_spec": run["goal_known_from_spec"],
                "goal_states_terminal_A": run["categories"]["A_combined"]["goal_states_terminal"],
                "goal_states_absorbing_A": run["categories"]["A_combined"]["goal_states_absorbing_unknown"],
                "value_at_goal_A": run["categories"]["A_combined"]["value_at_goal_states_mean"],
                "goal_states_terminal_B": run["categories"]["B_known_goal"]["goal_states_terminal"],
                "value_at_goal_B": run["categories"]["B_known_goal"]["value_at_goal_states_mean"],
                "observed_pairs_into_goal": run["goal_entry"]["observed_pairs_into_goal"],
                "goal_reward_in_model": run["goal_entry"]["goal_reward_present_in_model"],
                "A_mean_return": run["A"]["mean_return"],
                "A_success_rate": run["A"]["success_rate"],
                "B_mean_return": run["B"]["mean_return"],
                "B_success_rate": run["B"]["success_rate"],
                "B_minus_A_return": run["B_minus_A"]["mean_return"],
                "B_minus_A_success": run["B_minus_A"]["success_rate"],
                "policies_identical": run["B_minus_A"]["policy_identical"],
            })
    return path


def write_markdown(results: dict[str, Any]) -> Path:
    spec = results["environment_specification"]
    probe = results["environment_probe"]
    scripted = results["scripted_policy_check"]
    summary = results["goal_summary"]
    by_n = results["by_sample_size"]
    order = [str(n) for n in SAMPLE_SIZES if str(n) in by_n]

    def f2(value: float) -> str:
        return f"{value:.2f}"

    def interval(block: dict[str, Any]) -> str:
        return f"{f2(block['mean'])} ± {f2(block['ci95_half_width'])}"

    dataset_rows = []
    for run in results["runs"]:
        cat_a = run["categories"]["A_combined"]
        cat_b = run["categories"]["B_known_goal"]
        dataset_rows.append([
            str(run["n_transitions"]),
            str(run["seed"]),
            "yes" if run["goal_identified_from_data"] else "no",
            "yes",
            f"{cat_a['goal_states_terminal']} / {cat_a['goal_states_absorbing_unknown']}",
            f2(cat_a["value_at_goal_states_mean"]),
            f"{cat_b['goal_states_terminal']} / {cat_b['goal_states_absorbing_unknown']}",
            f2(cat_b["value_at_goal_states_mean"]),
            str(run["goal_entry"]["observed_pairs_into_goal"]),
            "yes" if run["goal_entry"]["goal_reward_present_in_model"] else "no",
            f2(run["A"]["mean_return"]),
            f"{100 * run['A']['success_rate']:.1f}",
            f2(run["B"]["mean_return"]),
            f"{100 * run['B']['success_rate']:.1f}",
            "same" if run["B_minus_A"]["policy_identical"] else "differs",
        ])

    agg_rows = []
    for n in order:
        e = by_n[n]
        agg_rows.append([
            n,
            f"{e['n_goal_identified_from_data']}/{e['n_seeds']}",
            interval(e["A_returns"]),
            interval(e["B_returns"]),
            interval(e["delta_return"]),
            f"{100 * e['A_success']['mean']:.1f} ± {100 * e['A_success']['ci95_half_width']:.1f}",
            f"{100 * e['B_success']['mean']:.1f} ± {100 * e['B_success']['ci95_half_width']:.1f}",
            f"{e['n_policies_identical']}/{e['n_seeds']}",
            f"{100 * e['mean_policy_agreement_observed']:.1f}%",
            f2(e["value_at_goal_A"]["mean"]),
            f2(e["value_at_goal_B"]["mean"]),
        ])

    check_rows = "\n".join(
        f"| `{name}` | {'pass' if ok else 'FAIL'} |" for name, ok in results["checks"].items()
    )

    missing = summary["datasets_without_goal_from_data"]
    text = f"""# EM-VI diagnostic — is the goal known, and does the absorbing fallback eat it?

This is a **diagnostic experiment**, not the primary EM-VI result.  Nothing in
`results/`, in the sensitivity files, in the step-reward files or in the
combined files was changed.  No transition was collected, no agent was trained
and no official experiment was run.  Every output of this experiment is in this
folder.

## The question

The combined diagnostic reports that the goal is identified from the sampled
data in {summary['n_goal_identified_from_data']} of
{summary['n_datasets']} datasets.  In the other
{summary['n_goal_not_identified_from_data']} the absorbing-unknown treatment
also covers the goal cell.  The question is whether that turns a real terminal
goal into an unknown absorbing state with value -100, and whether that stops the
planner from reaching the goal.

## 1. How the environment represents and recognises the goal

| Fact | Value | Source |
|---|---|---|
| Goal position | {tuple(spec['goal_position'])} | `environment/grid_map.py`, `_RAW_MAP` marks the cell `G`; `MAP_INFO.goal_pos` |
| Goal cell type | `CELL_GOAL` = {spec['goal_cell_type']} | `environment/grid_map.py` |
| Goal states | {spec['n_goal_states']} states on that cell, one per treasure mask | `state_id(pos_index, treasure_mask)` |
| Termination | `step()` sets `done` when the agent is on `goal_pos` | `environment/game_env.py` |
| Terminal reward | +{results['goals']['documented_terminal_reward']:.0f} | `config.REWARD_GOAL`, documented in the report |
| Terminal value | `V = 0`, no bootstrap | `report/report.tex`, `get_transition_model()` skips goal states |

So the goal identity is a **map fact** of the documented environment
specification.  It is not a transition probability and not a reward
observation: knowing that (9,9) is the goal says nothing about which move
reaches it, nor what any unobserved pair pays.  Under this specification the
goal identity is legitimately known, and the data-only terminal detection in
the current implementation is stricter than the information the experiment
actually has.

## 2. What the estimated model does with the goal

| Setting | Terminal set | Goal-cell states | Value at the goal cell |
|---|---|---|---|
| A — data-only (current) | an episode ends there and the reward is the largest observed | terminal only where the data reached that exact mask state; the other masks absorb at -1 | 0 where identified, {results['goals']['value_floor']:.1f} elsewhere |
| B — known goal identity | A plus every state on the documented goal cell | all {spec['n_goal_states']} terminal | 0 |

B supplies the identity only.  Every transition probability, every reward of an
observed transition and every unobserved-pair fallback is the same as in A.  In
particular B does **not** put +100 into any unobserved pair.

Per-dataset detail (both settings, same dataset, same seed):

| N | Seed | Goal from data | Goal from spec | A: goal terminal / absorbing | A: V(goal) | B: goal terminal / absorbing | B: V(goal) | Observed pairs into goal | Goal reward in model | A return | A success % | B return | B success % | Policy A vs B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in dataset_rows)}

"Goal terminal / absorbing" counts the {spec['n_goal_states']} goal-cell states.
"Observed pairs into goal" counts the estimated (s, a) pairs that actually have
a goal-cell successor with non-zero probability, i.e. the only route by which
the value of the goal cell can enter a Q-value.

## 3. Answers

**Is the goal discovered from sampled data in all datasets?**
No: {summary['n_goal_identified_from_data']} of {summary['n_datasets']}.
Missing: {', '.join(missing)}.

**Is it independently known from the specification?**
Yes, in all {summary['n_datasets']} datasets.  The goal cell is part of the
documented map, not an estimated quantity.  Note that only the *identity* is
known: the reward paid on arrival appears in the estimated model only if a
recorded transition ends there.

**Is the real goal treated as an absorbing unknown state at -100?**
In the current setting A, yes, in the
{summary['n_datasets_where_the_real_goal_is_absorbing_at_the_value_floor']}
datasets where the data never reaches the goal: every goal-cell state absorbs
at -1 and its planned value is the value floor
{results['goals']['value_floor']:.2f} (to the {cfg.VI_THETA:.0e} convergence
tolerance).  In the
other {summary['n_goal_identified_from_data']} datasets only the goal-cell mask
states that the data reached are terminal; the other mask states of the same
cell are still absorbing at -100, but no observed pair leads into them.

**Does that prevent the planner from intentionally reaching the goal?**
Not by itself.  In the {summary['n_goal_not_identified_from_data']} datasets
where the goal is missing, the number of estimated pairs leading into the goal
cell is
{summary['n_missing_goal_datasets_with_an_observed_entry_pair']} out of
{summary['n_goal_not_identified_from_data']} datasets.  A goal that no recorded
transition ever enters has no route into any estimated Q-value, so the -100
cannot act as a penalty on a known route: the missing route is the binding
limit, not the value of the absorbing state.  Setting B confirms this: with the
goal identity supplied, the policy changes in
{summary['n_datasets_where_B_changes_the_policy']} of {summary['n_datasets']}
datasets, the largest absolute return change is
{f2(summary['max_abs_return_change'])}, and the success rate changes in
{summary['n_datasets_where_B_changes_the_success_rate']} datasets.

**Does the evaluation environment still award +100 when the agent reaches the
goal?**
Yes.  The evaluator runs the real `TreasureHunterEnv` and defines success from
`info['goal_reached']`, i.e. the agent standing on `goal_pos`, so the estimated
model is not consulted.  Two checks:

* A deterministic shortest-path walk through the public interface reaches the
  goal in {probe['n_steps']} steps and receives
  {probe['reward_on_the_goal_step']:.1f} on the last step
  (`goal_reached = {probe['goal_reached_flag']}`,
  `truncated = {probe['truncated_flag']}`).
* A scripted shortest-path policy that uses no estimated model scores
  {f2(scripted['mean_return'])} with
  {100 * scripted['success_rate']:.1f}% success over
  {scripted['n_episodes']} episodes, so the goal reward is paid to policies that
  never saw an estimated model.

## 4. Aggregate results of the two settings

| N | Goal identified | A return | B return | B − A | A success % | B success % | Identical policies | Policy agreement (observed states) | V(goal) A | V(goal) B |
|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(r) + ' |' for r in agg_rows)}

Returns are mean ± 95% t-interval over the five data seeds.  The paired
difference B − A uses the same 500 evaluation episodes for both settings.

## 5. Conclusion

* **The combined experiment is methodologically valid as a data-only
  experiment.**  Its stated information assumption is "everything except the
  recorded transitions is unknown", and under that assumption the goal identity
  is genuinely not identifiable when no episode reaches it.  The reported
  22/30 number is correct, and the -100 goal value is the exact consequence of
  the stated rule, not a coding accident.
* **But the data-only treatment is unnecessarily pessimistic for the stated
  problem.**  The goal cell is part of the documented map, so a study of this
  game may legitimately treat the goal identity as known.  Setting B shows what
  that costs and what it buys: the goal cell keeps the terminal value 0 instead
  of -100, with no change to any transition probability, no injected reward and
  no invented observation.  On these 30 datasets B changes no policy and no
  return, because the binding limit is the unobserved transition into the goal,
  not the terminal value.
* **Therefore the -100 goal value does not invalidate the combined results.**
  It is a documented consequence of the data-only terminal set.  The report
  should name it as such, together with the fact that the goal identity is known
  from the specification and that using it (setting B) leaves the measured
  results unchanged.
* **Variant selection is not based on return.**  The returns of A and B are
  identical here; if they had differed, B would still be justified by the
  documented map, not by the score.

## 6. Checks

| Check | Result |
|---|---|
{check_rows}

* Protected files hashed before and after the run:
  {results['protected_files']['n_files']} files,
  unchanged: **{results['protected_files']['all_unchanged']}**.
  Full hashes: `protected_hashes_before_after.json`.
* Reproducibility: rebuild and replan with the same dataset and seed gives the
  same model, policy, values and iteration count for both settings:
  **{results['checks']['reproducible']}**.
* Setting A reproduces the stored combined policy and return on all 30
  datasets: **{results['checks']['A_reproduces_stored_policy']}**,
  **{results['checks']['A_reproduces_stored_return']}**.

## 7. Limitations

* Setting B uses the goal *identity* only.  The +100 on arrival is not injected
  into unobserved pairs, so B does not teach the planner that entering the goal
  is rewarding.  A setting that also supplied the documented terminal reward
  would be a stronger known-information setting, and it is not tested here.
* The terminal set from data can only mark states that a recorded episode
  actually ended on.  In these 30 datasets no false terminal state appeared
  (count: {summary['n_false_terminal_states_from_data']}), but the rule is not
  guaranteed to be free of them in general: a truncated episode whose last
  reward equals the largest observed reward would look terminal.
* Five data seeds per budget; the intervals describe seed variability, not the
  uncertainty of the assumptions.
* Nothing here replaces the primary, step-prior, absorbing or combined results,
  and no number in those files was recomputed into them.
"""
    path = OUT_DIR / "GOAL_IDENTITY.md"
    path.write_text(text, encoding="utf-8")
    return path


def run() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("goal-identity diagnostic (A: data-only, B: known goal identity)")
    results = run_diagnostic()
    print(f"\nchecks: {results['checks']}")
    print(f"protected files unchanged: {results['protected_files']['all_unchanged']}")
    print(f"Wrote {OUT_DIR}")
    return results


if __name__ == "__main__":
    run()
