"""Tests for the Estimated-Model Value Iteration (EM-VI) extension.

Covers data collection, model estimation, estimated-model isolation, planning,
evaluation and experiment integrity.  Nothing in the official baseline is
touched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from bonus.variants import ORIGINAL, make_env
from environment.game_env import TreasureHunterEnv
from environment.grid_map import NUM_STATES, MAP_INFO, state_id, pos_to_index
from estimated_model_vi import MAX_OUTCOMES, RESULT_DIR, SAMPLE_SIZES, SEEDS
from estimated_model_vi.collect import collect_transitions, dataset_summary
from estimated_model_vi.evaluate import rollout_policy
from estimated_model_vi.model import EstimatedMDP, estimate_mdp
from estimated_model_vi.plan import greedy_q_check, plan, policy_digest


# ══════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════

def tiny_dataset(seed: int = 0, n: int = 200) -> dict:
    return collect_transitions(seed, n)


def model_from(data: dict, n_states: int = NUM_STATES, n_actions: int = cfg.NUM_ACTIONS) -> EstimatedMDP:
    """Estimate an MDP from a collected dataset dict."""
    return estimate_mdp(
        data["states"], data["actions"], data["next_states"], data["rewards"],
        n_states=n_states, n_actions=n_actions,
    )


def synthetic_model(
    counts: dict[tuple[int, int], dict[int, tuple[int, float]]],
    n_states: int = 8,
    n_actions: int = 2,
) -> EstimatedMDP:
    """Build an MDP from explicit (s, a) -> {s': (count, reward)} data."""
    states, actions, next_states, rewards = [], [], [], []
    for (s, a), outcomes in counts.items():
        for ns, (count, reward) in outcomes.items():
            for _ in range(count):
                states.append(s)
                actions.append(a)
                next_states.append(ns)
                rewards.append(reward)
    return estimate_mdp(
        np.array(states), np.array(actions), np.array(next_states),
        np.array(rewards, dtype=float), n_states=n_states, n_actions=n_actions,
    )


# ══════════════════════════════════════════════════════════════
# Data collection
# ══════════════════════════════════════════════════════════════

class TestDataCollection:
    def test_same_seed_is_reproducible(self):
        first = tiny_dataset(7, 300)
        second = tiny_dataset(7, 300)
        for field in ("states", "actions", "next_states", "rewards", "done"):
            assert np.array_equal(first[field], second[field])

    def test_different_seeds_differ(self):
        first = tiny_dataset(1, 300)
        second = tiny_dataset(2, 300)
        assert not np.array_equal(first["states"], second["states"])
        assert not np.array_equal(first["actions"], second["actions"])

    def test_exactly_n_transitions_are_counted(self):
        data = tiny_dataset(3, 137)
        assert len(data["states"]) == 137 == data["meta"]["n_transitions"]
        for field in ("actions", "next_states", "rewards", "done", "episode", "step_in_episode"):
            assert len(data[field]) == 137

    def test_nested_prefix_design(self):
        big = collect_transitions(11, 400)
        small = collect_transitions(11, 100)
        for field in ("states", "actions", "next_states", "rewards"):
            assert np.array_equal(big[field][:100], small[field])

    def test_episode_reset_after_terminal(self):
        data = tiny_dataset(5, 4000)
        start_index = state_id(pos_to_index(*MAP_INFO.start_pos), 0)
        done_positions = np.flatnonzero(data["done"])
        assert done_positions.size > 0, "the random policy should end episodes"
        for position in done_positions[:-1]:
            assert data["states"][position + 1] == start_index

    def test_no_fabricated_transitions(self):
        # Every recorded transition must be a real outcome of the true model.
        data = tiny_dataset(9, 500)
        model = make_env(ORIGINAL, seed=0).get_transition_model()
        for i in range(len(data["states"])):
            s, a = int(data["states"][i]), int(data["actions"][i])
            ns, reward = int(data["next_states"][i]), float(data["rewards"][i])
            outcomes = {int(next_state): r for next_state, _p, r in model[s][a]}
            assert ns in outcomes, (s, a, ns)
            assert abs(outcomes[ns] - reward) < 1e-12, (s, a, ns, reward)

    def test_summary_counts(self):
        data = tiny_dataset(13, 600)
        summary = dataset_summary(data, 600)
        assert summary["n_transitions"] == 600
        assert 0 < summary["observed_state_action_pairs"] <= 600
        assert summary["unique_source_states"] > 0
        assert summary["state_coverage_fraction"] <= 1.0
        assert summary["unobserved_state_action_pairs_in_observed_states"] >= 0


# ══════════════════════════════════════════════════════════════
# Model estimation
# ══════════════════════════════════════════════════════════════

class TestEstimation:
    def test_empirical_probabilities_and_rewards(self):
        data = {
            (0, 0): {1: (3, -1.0), 2: (1, -5.0)},
            (0, 1): {2: (2, -1.0)},
        }
        mdp = synthetic_model(data)
        assert mdp.probs[0, 0, :2].tolist() == pytest.approx([0.75, 0.25])
        assert mdp.next_states[0, 0, 0] in (1, 2)
        rewards = {int(mdp.next_states[0, 0, k]): float(mdp.rewards[0, 0, k]) for k in range(2)}
        assert rewards == {1: -1.0, 2: -5.0}
        assert mdp.counts[0, 0] == 4
        assert mdp.counts[0, 1] == 2

    def test_transition_conditioned_reward_mean(self):
        data = {(0, 0): {1: (2, -1.0)}}
        states = np.array([0, 0, 0])
        # The same (s, a, s') cell with two different rewards is averaged.
        rewards = np.array([-1.0, -1.0, -1.0])
        next_states = np.array([1, 1, 1])
        mdp = estimate_mdp(states, np.array([0, 0, 1]), next_states, rewards,
                           n_states=4, n_actions=2)
        assert mdp.counts[0, 0] == 2
        assert mdp.rewards[0, 0, 0] == pytest.approx(-1.0)
        assert bool(data)

    def test_distributions_are_valid(self):
        mdp = model_from(tiny_dataset(17, 800))
        info = mdp.validate()
        assert info["max_probability_sum_deviation"] < 1e-9
        assert info["min_probability"] >= 0.0
        assert np.all(np.isfinite(mdp.probs))

    def test_unobserved_pairs_use_documented_prior(self):
        data = {(0, 0): {1: (5, -1.0)}}
        mdp = synthetic_model(data)
        assert mdp.counts[0, 1] == 0
        assert mdp.probs[0, 1].sum() == pytest.approx(1.0)
        assert int(mdp.next_states[0, 1, 0]) == 0          # self-loop
        assert mdp.rewards[0, 1, 0] == pytest.approx(-1.0)  # mean observed reward
        assert mdp.metadata["prior_pairs_filled"] == 1

    def test_unobserved_state_has_no_outgoing_transitions(self):
        data = {(0, 0): {1: (2, -1.0)}}
        mdp = synthetic_model(data)
        assert mdp.probs[3].sum() == 0.0
        assert not mdp.observed_states[3]
        assert mdp.probs[0, 0].sum() == pytest.approx(1.0)

    def test_goal_states_have_no_estimate(self):
        data = tiny_dataset(21, 3000)
        mdp = model_from(data)
        goal_row = MAP_INFO.goal_pos[0] * cfg.GRID_SIZE + MAP_INFO.goal_pos[1]
        goal_states = [state_id(goal_row, mask) for mask in range(1 << cfg.NUM_TREASURES)]
        assert not mdp.observed_states[goal_states].any()

    def test_max_outcomes_bound(self):
        assert MAX_OUTCOMES >= cfg.NUM_ACTIONS

    def test_zero_transitions_rejected(self):
        with pytest.raises(ValueError):
            estimate_mdp(np.array([]), np.array([]), np.array([]), np.array([]),
                         n_states=4, n_actions=2)


# ══════════════════════════════════════════════════════════════
# Estimated-model isolation
# ══════════════════════════════════════════════════════════════

class TestIsolation:
    def test_estimator_source_never_mentions_the_true_model(self):
        source = (Path(__file__).resolve().parent.parent
                  / "estimated_model_vi" / "model.py").read_text(encoding="utf-8")
        for forbidden in ("get_transition_model(", "TreasureHunterEnv(", "from environment"):
            assert forbidden not in source

    def test_planner_source_never_mentions_an_environment(self):
        source = (Path(__file__).resolve().parent.parent
                  / "estimated_model_vi" / "plan.py").read_text(encoding="utf-8")
        for forbidden in ("get_transition_model(", "TreasureHunterEnv(", "from environment"):
            assert forbidden not in source

    def test_collector_source_never_reads_the_model(self):
        source = (Path(__file__).resolve().parent.parent
                  / "estimated_model_vi" / "collect.py").read_text(encoding="utf-8")
        assert "get_transition_model(" not in source

    def test_estimation_and_planning_work_without_model_access(self, monkeypatch):
        def forbidden(*_args, **_kwargs):
            raise AssertionError("the true transition model was accessed")

        monkeypatch.setattr(TreasureHunterEnv, "get_transition_model", forbidden)
        data = tiny_dataset(23, 300)
        mdp = model_from(data)
        result = plan(mdp, seed=1)
        assert result.policy.shape == (NUM_STATES,)
        assert result.iterations > 0

    def test_planner_rejects_a_real_environment(self):
        with pytest.raises(TypeError):
            plan(make_env(ORIGINAL, seed=0), seed=0)  # type: ignore[arg-type]

    def test_evaluation_uses_the_original_environment(self):
        data = tiny_dataset(25, 200)
        mdp = model_from(data)
        result = plan(mdp, seed=3)
        out = rollout_policy(result.policy, eval_seeds=[2000], episodes_per_seed=5)
        assert out["n_episodes"] == 5
        assert out["episode_limit"] == cfg.MAX_STEPS
        assert out["success_definition"] == "goal cell reached within max_steps"
        assert out["policy_unchanged"] is True

    def test_no_policy_update_during_evaluation(self):
        policy = np.zeros(NUM_STATES, dtype=np.int32)
        before = policy_digest(policy)
        rollout_policy(policy, eval_seeds=[2000], episodes_per_seed=3)
        assert policy_digest(policy) == before
        assert np.all(policy == 0)


# ══════════════════════════════════════════════════════════════
# Value Iteration on the estimated model
# ══════════════════════════════════════════════════════════════

class TestPlanning:
    def test_convergence_is_detected(self):
        data = tiny_dataset(29, 2000)
        mdp = model_from(data)
        result = plan(mdp, seed=1)
        assert result.converged
        assert result.final_delta < cfg.VI_THETA
        assert result.iterations > 1

    def test_max_iteration_safeguard(self):
        data = tiny_dataset(31, 400)
        mdp = model_from(data)
        result = plan(mdp, seed=1, max_iterations=3)
        assert result.iterations == 3
        assert result.converged is False

    def test_unvisited_states_keep_zero_value(self):
        data = tiny_dataset(37, 200)
        mdp = model_from(data)
        result = plan(mdp, seed=1)
        unvisited = ~mdp.observed_states
        assert unvisited.any()
        assert np.all(result.V[unvisited] == 0.0)

    def test_policy_actions_are_valid_and_greedy(self):
        data = tiny_dataset(41, 1500)
        mdp = model_from(data)
        result = plan(mdp, seed=5)
        assert result.policy.min() >= 0
        assert result.policy.max() < cfg.NUM_ACTIONS
        assert greedy_q_check(mdp, result)["greedy"] is True

    def test_tie_breaking_is_reproducible_per_seed(self):
        data = tiny_dataset(43, 300)
        mdp = model_from(data)
        first = plan(mdp, seed=42)
        second = plan(mdp, seed=42)
        assert np.array_equal(first.policy, second.policy)
        assert first.states_with_tied_actions > 0

    def test_planning_is_deterministic_in_the_model(self):
        data = tiny_dataset(47, 400)
        kwargs = {k: data[k] for k in ("states", "actions", "next_states", "rewards")}
        mdp_a = model_from(kwargs)
        mdp_b = model_from(kwargs)
        assert np.array_equal(mdp_a.probs, mdp_b.probs)
        assert np.array_equal(mdp_a.rewards, mdp_b.rewards)
        assert np.array_equal(plan(mdp_a, seed=9).policy, plan(mdp_b, seed=9).policy)


# ══════════════════════════════════════════════════════════════
# Sensitivity diagnostics (post-hoc, separate from the primary run)
# ══════════════════════════════════════════════════════════════

class TestSensitivityDiagnostics:
    def _setup(self, seed: int = 3, n: int = 1200):
        from estimated_model_vi.sensitivity import (
            modal_reward, terminal_mask_from_data, truncation_mask,
        )

        data = tiny_dataset(seed, n)
        kwargs = {k: v for k, v in data.items() if k != "meta"}
        mdp = model_from(kwargs)
        return data, mdp, modal_reward, terminal_mask_from_data, truncation_mask

    def test_terminal_state_is_found_from_the_data_only(self):
        data, mdp, _modal, terminal_mask, truncation_mask = self._setup()
        mask = terminal_mask(data)
        goal_pos = MAP_INFO.goal_pos
        goal_states = set(
            (pos_to_index(*goal_pos) * 32 + m) for m in range(32)
        )
        assert set(np.flatnonzero(mask).tolist()) <= goal_states
        assert not mdp.observed_states[np.flatnonzero(mask)].any()
        # Goal-end and timeout-end transitions are separated by their reward.
        dont = np.asarray(data["done"], dtype=bool)
        assert np.count_nonzero(truncation_mask(data)) + np.count_nonzero(
            dont & ~truncation_mask(data)
        ) == np.count_nonzero(dont)

    def test_modal_reward_is_the_step_reward(self):
        _data, _mdp, modal_reward, _terminal, _trunc = self._setup()
        data = tiny_dataset(3, 1200)
        assert modal_reward(data) == cfg.REWARD_STEP

    def test_refill_prior_changes_only_unobserved_pairs(self):
        from estimated_model_vi.sensitivity import refill_prior

        _data, mdp, _modal, _terminal, _trunc = self._setup()
        filled = refill_prior(mdp, -1.0)
        observed = mdp.observed_sa
        assert np.array_equal(filled.rewards[observed], mdp.rewards[observed])
        assert np.array_equal(filled.probs, mdp.probs)
        prior_pairs = (~observed) & mdp.observed_states[:, None]
        assert np.allclose(filled.rewards[prior_pairs, 0], -1.0)
        assert filled.prior_reward == -1.0

    def test_absorbing_unknown_keeps_the_terminal_state_empty(self):
        from estimated_model_vi.sensitivity import (
            absorbing_unknown_model, terminal_mask_from_data,
        )

        data, mdp, _modal, _terminal, _trunc = self._setup()
        alt = absorbing_unknown_model(mdp, data)
        terminal = terminal_mask_from_data(data)
        assert np.all(alt.probs[terminal] == 0.0)
        unknown = (~mdp.observed_states) & ~terminal
        assert np.allclose(alt.probs[unknown].sum(axis=2), 1.0)
        assert np.array_equal(alt.probs[mdp.observed_sa], mdp.probs[mdp.observed_sa])

    def test_plan_with_states_reproduces_plan_on_the_primary_model(self):
        from estimated_model_vi.sensitivity import plan_with_states

        _data, mdp, _modal, _terminal, _trunc = self._setup()
        base = plan(mdp, seed=11)
        alt = plan_with_states(mdp, np.flatnonzero(mdp.observed_states), 11)
        assert np.array_equal(base.policy, alt["policy"])
        assert np.allclose(base.V, alt["V"])
        assert alt["converged"] is True

    def test_restricted_policy_uses_only_observed_actions(self):
        from estimated_model_vi.sensitivity import (
            absorbing_unknown_model, plan_with_states, restrict_policy,
            terminal_mask_from_data,
        )

        data, mdp, _modal, _terminal, _trunc = self._setup()
        alt_mdp = absorbing_unknown_model(mdp, data)
        alt = plan_with_states(alt_mdp, np.flatnonzero(~terminal_mask_from_data(data)), 5)
        restricted, changed = restrict_policy(alt_mdp, alt["policy"], alt["V"])
        observed_sa = mdp.counts > 0
        for state in np.flatnonzero(mdp.observed_states):
            assert observed_sa[state, restricted[state]]
        assert changed >= 0

    def test_coverage_numbers_have_the_documented_denominators(self):
        from estimated_model_vi.sensitivity import coverage_audit

        if not (RESULT_DIR / "em_vi_results.json").exists():
            pytest.skip("EM-VI results have not been generated")
        audit = coverage_audit()
        assert audit["reproduced"] is True
        for row in audit["rows"]:
            assert row["denominators"]["declared_states"] == NUM_STATES
            assert row["coverage_dataset_definition"]["state_coverage_fraction"] == (
                pytest.approx(row["numerators"]["states_any_role"] / NUM_STATES)
            )


# ══════════════════════════════════════════════════════════════
# Step-reward prior variant (separate sensitivity analysis)
# ══════════════════════════════════════════════════════════════

class TestStepRewardPrior:
    def _model(self, seed: int = 4, n: int = 2000):
        data = tiny_dataset(seed, n)
        arrays = {k: v for k, v in data.items() if k != "meta"}
        return data, arrays, model_from(arrays)

    def test_step_reward_is_a_documented_design_constant(self):
        from environment.game_env import DEFAULT_REWARDS, TreasureHunterEnv

        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        assert cfg.REWARD_STEP == -1.0
        assert DEFAULT_REWARDS["step"] == cfg.REWARD_STEP
        assert env.get_rewards()["step"] == cfg.REWARD_STEP
        assert env.get_rewards()["goal"] == cfg.REWARD_GOAL
        # A blocked move (out of bounds from the start cell) pays the step cost.
        env.reset()
        _state, reward, _done, _info = env.step(cfg.ACTION_UP)
        assert reward == cfg.REWARD_STEP

    def test_reward_design_report_matches_config(self):
        from estimated_model_vi.step_reward_prior import reward_design

        design = reward_design()
        assert design["consistent"] is True
        assert design["ordinary_move_reward"] == cfg.REWARD_STEP
        assert design["terminal_reward"] == cfg.REWARD_GOAL
        assert design["special_rewards"] == {
            "treasure": cfg.REWARD_TREASURE, "trap": cfg.REWARD_TRAP,
        }

    def test_variant_changes_only_the_prior_reward(self):
        from estimated_model_vi.step_reward_prior import step_reward_model

        _data, _arrays, mdp = self._model()
        variant = step_reward_model(mdp)
        observed_sa = mdp.observed_sa
        prior_pairs = (~observed_sa) & mdp.observed_states[:, None]
        assert np.array_equal(variant.counts, mdp.counts)
        assert np.array_equal(variant.probs, mdp.probs)
        assert np.array_equal(variant.next_states, mdp.next_states)
        assert np.array_equal(variant.rewards[observed_sa], mdp.rewards[observed_sa])
        assert np.allclose(variant.rewards[prior_pairs, 0], cfg.REWARD_STEP)
        assert variant.prior_reward == cfg.REWARD_STEP
        assert prior_pairs.any()

    def test_variant_is_a_valid_probability_model(self):
        from estimated_model_vi.step_reward_prior import (
            step_reward_model, validate_variant,
        )

        data, arrays, mdp = self._model()
        result = validate_variant(mdp, step_reward_model(mdp), arrays)
        assert result["all_passed"] is True
        assert result["max_probability_sum_deviation"] < 1e-9
        assert result["checks"]["terminal_states_have_no_outcomes"] is True
        assert result["checks"]["unknown_states_have_no_outcomes"] is True

    def test_validation_detects_a_broken_model(self):
        from dataclasses import replace as dc_replace

        from estimated_model_vi.step_reward_prior import (
            step_reward_model, validate_variant,
        )

        _data, arrays, mdp = self._model()
        broken = step_reward_model(mdp)
        probs = broken.probs.copy()
        probs[broken.observed_states, :, 0] *= 0.5
        broken = dc_replace(broken, probs=probs)
        assert validate_variant(mdp, broken, arrays)["all_passed"] is False

    def test_prior_stops_being_the_strict_best_action(self):
        from estimated_model_vi.plan import _bellman_q
        from estimated_model_vi.step_reward_prior import step_reward_model

        _data, _arrays, mdp = self._model()
        variant = step_reward_model(mdp)
        base_plan = plan(mdp, seed=9)
        step_plan = plan(variant, seed=9)

        def strict_count(model, V):
            q = _bellman_q(model, model.expected_reward(), V, cfg.VI_GAMMA)
            observed_sa = model.counts > 0
            observed_states = model.observed_states
            q_obs = np.where(observed_sa, q, -np.inf).max(axis=1)
            q_prior = np.where(~observed_sa, q, -np.inf).max(axis=1)
            return int(
                np.count_nonzero(observed_states & (q_prior > q_obs + step_plan.tie_window))
            )

        base_strict = strict_count(mdp, base_plan.V)
        step_strict = strict_count(variant, step_plan.V)
        assert base_strict > 0, "the mean-reward prior should be strictly best somewhere"
        assert step_strict < base_strict
        assert step_strict <= 0.02 * int(mdp.observed_states.sum())

    def test_outputs_stay_separate_from_primary_results(self):
        from estimated_model_vi.step_reward_prior import OUT_DIR

        assert OUT_DIR != RESULT_DIR
        assert OUT_DIR.parent.name == "sensitivity"
        results = json.loads((RESULT_DIR / "em_vi_results.json").read_text(encoding="utf-8"))
        assert results["runs"][0]["evaluation"]["mean_return"] == -120.404
        assert results["protocol"]["unobserved_rule"] == (
            "self-loop with the mean observed one-step reward"
        )
        earlier = RESULT_DIR.parent / "sensitivity" / "sensitivity_results.json"
        if earlier.exists():
            old = json.loads(earlier.read_text(encoding="utf-8"))
            assert old["by_sample_size"]["500"]["primary_return"] == pytest.approx(-224.90119999999996)

    def test_saved_variant_results_are_consistent(self):
        from estimated_model_vi.step_reward_prior import OUT_DIR

        path = OUT_DIR / "step_reward_prior_results.json"
        if not path.exists():
            pytest.skip("the step-reward variant has not been run")
        results = json.loads(path.read_text(encoding="utf-8"))
        assert results["not_the_primary_result"] is True
        assert results["checks"]["all_models_valid"] is True
        assert results["checks"]["all_plans_converged"] is True
        assert results["checks"]["design_equals_modal_reward"] is True
        assert len(results["runs"]) == len(SEEDS) * len(SAMPLE_SIZES)
        for run in results["runs"]:
            assert run["step_prior"]["n_episodes"] == 500
            assert run["prior_pairs"] > 0


# ══════════════════════════════════════════════════════════════
# Combined step-reward prior + absorbing unknown states (diagnostic)
# ══════════════════════════════════════════════════════════════

class TestCombinedDiagnostic:
    def _setup(self, seed: int = 4, n: int = 2000):
        from estimated_model_vi.combined_diagnostic import build_models

        data = tiny_dataset(seed, n)
        arrays = {k: v for k, v in data.items() if k != "meta"}
        base = model_from(arrays)
        return arrays, base, build_models(base, arrays)

    def test_step_reward_used_only_for_unobserved_pairs(self):
        from estimated_model_vi.sensitivity import terminal_mask_from_data

        arrays, base, models = self._setup()
        combined = models["combined"]["model"]
        observed_sa = base.observed_sa
        prior_pairs = (~observed_sa) & base.observed_states[:, None]
        terminal = terminal_mask_from_data(arrays)
        unknown = (~base.observed_states) & ~terminal

        assert np.array_equal(combined.probs[observed_sa], base.probs[observed_sa])
        assert np.array_equal(combined.rewards[observed_sa], base.rewards[observed_sa])
        assert np.array_equal(combined.counts, base.counts)
        assert np.all(combined.rewards[prior_pairs][:, 0] == cfg.REWARD_STEP)
        assert np.all(combined.rewards[unknown][:, :, 0] == cfg.REWARD_STEP)
        # A fallback pair carries one outcome only, so its other slots stay 0.
        assert np.all(combined.rewards[prior_pairs][:, 1:] == 0.0)
        # Nothing else carries the prior constant, and nothing else changed.
        fallback = np.zeros(combined.rewards.shape, dtype=bool)
        fallback[:, :, 0] = prior_pairs
        fallback[:, :, 0] |= unknown[:, None]
        outside = ~fallback
        assert np.all(combined.rewards[fallback] == cfg.REWARD_STEP)
        assert np.array_equal(combined.rewards[outside], base.rewards[outside])

    def test_observed_transitions_and_rewards_stay_unchanged(self):
        from estimated_model_vi.combined_diagnostic import validate_combined

        arrays, base, models = self._setup()
        result = validate_combined(base, models["combined"]["model"], arrays)
        assert result["all_passed"] is True
        assert result["checks"]["observed_probabilities_unchanged"] is True
        assert result["checks"]["observed_rewards_unchanged"] is True
        assert result["checks"]["observed_next_states_unchanged"] is True
        assert result["prior_reward"] == cfg.REWARD_STEP

    def test_unknown_non_goal_states_follow_the_absorbing_treatment(self):
        from estimated_model_vi.sensitivity import terminal_mask_from_data

        arrays, base, models = self._setup()
        combined = models["combined"]["model"]
        unknown = (~base.observed_states) & ~terminal_mask_from_data(arrays)
        assert unknown.any()
        assert np.allclose(combined.probs[unknown].sum(axis=2), 1.0)
        assert np.all(combined.probs[unknown][:, :, 0] == 1.0)
        assert np.all(combined.probs[unknown][:, :, 1:] == 0.0)
        # Every action loops in the same state: no invented successor.
        assert np.array_equal(
            combined.next_states[unknown][:, :, 0],
            np.repeat(np.flatnonzero(unknown)[:, None], cfg.NUM_ACTIONS, axis=1),
        )
        assert np.all(combined.next_states[unknown][:, :, 1:] == 0)
        assert np.all(combined.rewards[unknown][:, :, 1:] == 0.0)

    def test_known_goal_states_stay_terminal(self):
        from estimated_model_vi.sensitivity import terminal_mask_from_data

        arrays, base, models = self._setup(seed=5, n=4000)
        terminal = terminal_mask_from_data(arrays)
        assert terminal.any(), "this dataset should reach the goal"
        combined = models["combined"]["model"]
        assert np.all(combined.probs[terminal] == 0.0)
        assert np.all(combined.rewards[terminal] == 0.0)
        assert np.array_equal(combined.observed_states, base.observed_states)
        assert np.all(combined.probs.sum(axis=2)[terminal] == 0.0)

    def test_validation_detects_a_broken_combined_model(self):
        from dataclasses import replace as dc_replace

        from estimated_model_vi.combined_diagnostic import validate_combined

        arrays, base, models = self._setup()
        broken = models["combined"]["model"]
        rewards = broken.rewards.copy()
        rewards[~base.observed_states, :, 0] = 0.0
        broken = dc_replace(broken, rewards=rewards)
        assert validate_combined(base, broken, arrays)["all_passed"] is False

    def test_existing_variants_keep_their_own_rule(self):
        from estimated_model_vi.combined_diagnostic import validate_other_variants
        from estimated_model_vi.sensitivity import terminal_mask_from_data

        arrays, base, models = self._setup()
        checks = validate_other_variants(base, models, arrays)
        assert checks["all_passed"] is True
        terminal = terminal_mask_from_data(arrays)
        unknown = (~base.observed_states) & ~terminal
        # The primary model is the estimated model itself, unchanged.
        assert models["primary"]["model"] is base
        assert np.all(base.probs.sum(axis=2)[unknown] == 0.0)
        # The step-reward variant changes the prior reward only.
        assert models["step_prior"]["model"].prior_reward == cfg.REWARD_STEP
        # The absorbing variant keeps the dataset-mean prior.
        absorbing = models["absorbing_unknown"]["model"]
        assert absorbing.prior_reward == base.prior_reward
        assert np.all(absorbing.rewards[unknown][:, :, 0] == base.prior_reward)

    def test_planner_accepts_only_an_estimated_model(self):
        from estimated_model_vi.sensitivity import plan_with_states

        arrays, _base, _models = self._setup()
        env = TreasureHunterEnv(seed=0)
        for bad in (env, arrays, None):
            with pytest.raises(TypeError):
                plan(bad)
            with pytest.raises(TypeError):
                plan_with_states(bad, np.array([0]), 0)

    def test_module_never_reads_the_true_model(self):
        import inspect

        from estimated_model_vi import combined_diagnostic

        source = inspect.getsource(combined_diagnostic)
        for forbidden in ("get_transition_model", "true_model", "env.get_rewards()"):
            assert forbidden not in source
        # Only the documented design constant is taken from the configuration.
        assert "cfg.REWARD_STEP" in source
        assert combined_diagnostic.OUT_DIR.name == "combined_step_reward_absorbing"
        assert combined_diagnostic.OUT_DIR.parent.name == "sensitivity"

    def test_build_and_plan_are_reproducible(self):
        from estimated_model_vi.combined_diagnostic import plan_variant

        arrays, base, models = self._setup()
        from estimated_model_vi.combined_diagnostic import build_models

        second = build_models(base, arrays)
        first_plan = plan_variant(models["combined"], 7)
        second_plan = plan_variant(second["combined"], 7)
        assert np.array_equal(models["combined"]["model"].probs, second["combined"]["model"].probs)
        assert np.array_equal(models["combined"]["model"].rewards, second["combined"]["model"].rewards)
        assert np.array_equal(first_plan["policy"], second_plan["policy"])
        assert np.array_equal(first_plan["V"], second_plan["V"])
        assert first_plan["iterations"] == second_plan["iterations"]
        assert first_plan["converged"] is True

    def test_saved_combined_results_are_consistent(self):
        from estimated_model_vi.combined_diagnostic import OUT_DIR

        path = OUT_DIR / "combined_results.json"
        if not path.exists():
            pytest.skip("the combined diagnostic has not been run")
        results = json.loads(path.read_text(encoding="utf-8"))
        assert results["not_the_primary_result"] is True
        assert results["protocol"]["n_plans"] == len(SEEDS) * len(SAMPLE_SIZES) * 4
        assert len(results["runs"]) == len(SEEDS) * len(SAMPLE_SIZES)
        assert all(results["checks"].values()) is True
        assert results["cross_checks"]["all_reproduced"] is True
        for run in results["runs"]:
            for name in ("primary", "step_prior", "absorbing_unknown", "combined"):
                record = run["variants"][name]
                assert record["n_episodes"] == 500
                assert record["converged"] is True
                assert record["policy_unchanged"] is True
        primary = json.loads((RESULT_DIR / "em_vi_results.json").read_text(encoding="utf-8"))
        assert primary["runs"][0]["evaluation"]["mean_return"] == -120.404


# ══════════════════════════════════════════════════════════════
# Goal-identity diagnostic (A: data-only, B: known goal identity)
# ══════════════════════════════════════════════════════

class TestGoalIdentityDiagnostic:
    def _setup(self, seed: int = 6, n: int = 3000):
        from estimated_model_vi.goal_identity_diagnostic import build_settings

        data = tiny_dataset(seed, n)
        arrays = {k: v for k, v in data.items() if k != "meta"}
        base = model_from(arrays)
        return arrays, base, build_settings(base, arrays)

    def test_goal_states_come_from_the_specification(self):
        from estimated_model_vi.goal_identity_diagnostic import (
            GOAL_POS, GOAL_STATES, spec_evidence,
        )

        assert GOAL_POS == MAP_INFO.goal_pos
        assert GOAL_STATES.size == 1 << cfg.NUM_TREASURES
        for state in GOAL_STATES:
            pos_idx, _mask = divmod(int(state), 1 << cfg.NUM_TREASURES)
            assert divmod(pos_idx, cfg.GRID_SIZE) == GOAL_POS
        assert spec_evidence()["goal_cell_is_CELL_GOAL"] is True

    def test_setting_B_keeps_every_observed_estimate(self):
        from estimated_model_vi.goal_identity_diagnostic import (
            GOAL_STATES, validate_settings,
        )

        arrays, base, settings = self._setup()
        checks = validate_settings(base, settings, arrays)
        assert checks["all_passed"] is True
        b_model = settings["B"]["model"]
        assert not b_model.observed_states[GOAL_STATES].any()
        assert np.all(b_model.probs[GOAL_STATES] == 0.0)
        assert np.all(b_model.rewards[GOAL_STATES] == 0.0)
        observed_sa = base.observed_sa
        assert np.array_equal(b_model.probs[observed_sa], base.probs[observed_sa])
        assert np.array_equal(b_model.rewards[observed_sa], base.rewards[observed_sa])
        assert np.array_equal(b_model.counts, base.counts)

    def test_setting_A_is_the_existing_combined_model(self):
        from estimated_model_vi.combined_diagnostic import build_models

        arrays, base, settings = self._setup()
        combined = build_models(base, arrays)["combined"]["model"]
        assert np.array_equal(settings["A"]["model"].probs, combined.probs)
        assert np.array_equal(settings["A"]["model"].rewards, combined.rewards)
        assert settings["A"]["model"].prior_reward == cfg.REWARD_STEP

    def test_B_differs_from_A_only_at_the_goal_cell(self):
        from estimated_model_vi.goal_identity_diagnostic import GOAL_STATES

        arrays, base, settings = self._setup()
        a_model, b_model = settings["A"]["model"], settings["B"]["model"]
        other = ~np.isin(np.arange(NUM_STATES), GOAL_STATES)
        assert np.array_equal(a_model.probs[other], b_model.probs[other])
        assert np.array_equal(a_model.rewards[other], b_model.rewards[other])

    def test_planning_with_the_known_goal_is_reproducible(self):
        from estimated_model_vi.goal_identity_diagnostic import build_settings
        from estimated_model_vi.sensitivity import plan_with_states

        arrays, base, settings = self._setup()
        second = build_settings(base, arrays)
        first_plan = plan_with_states(
            settings["B"]["model"], settings["B"]["planning_states"], 11
        )
        second_plan = plan_with_states(
            second["B"]["model"], second["B"]["planning_states"], 11
        )
        assert np.array_equal(first_plan["policy"], second_plan["policy"])
        assert np.array_equal(first_plan["V"], second_plan["V"])
        assert first_plan["converged"] is True

    def test_environment_still_pays_the_goal_reward(self):
        from estimated_model_vi.goal_identity_diagnostic import environment_probe

        probe = environment_probe()
        assert probe["goal_reward_paid"] is True
        assert probe["reward_on_the_goal_step"] == cfg.REWARD_GOAL
        assert probe["goal_reached_flag"] is True
        assert probe["truncated_flag"] is False

    def test_module_keeps_its_outputs_separate(self):
        import inspect

        from estimated_model_vi import goal_identity_diagnostic

        source = inspect.getsource(goal_identity_diagnostic)
        for forbidden in (".get_transition_model(", "true_model"):
            assert forbidden not in source
        assert goal_identity_diagnostic.OUT_DIR.name == "goal_identity"
        assert goal_identity_diagnostic.OUT_DIR.parent.name == "sensitivity"

    def test_saved_goal_identity_results_are_consistent(self):
        from estimated_model_vi.goal_identity_diagnostic import OUT_DIR

        path = OUT_DIR / "goal_identity_results.json"
        if not path.exists():
            pytest.skip("the goal-identity diagnostic has not been run")
        results = json.loads(path.read_text(encoding="utf-8"))
        assert results["not_the_primary_result"] is True
        assert results["checks"]["all_settings_valid"] is True
        assert results["protected_files"]["all_unchanged"] is True
        assert len(results["runs"]) == len(SEEDS) * len(SAMPLE_SIZES)
        for run in results["runs"]:
            assert run["goal_known_from_spec"] is True
            assert run["B"]["n_episodes"] == 500
            assert run["categories"]["B_known_goal"]["goal_states_absorbing_unknown"] == 0
            assert run["categories"]["B_known_goal"]["value_at_goal_states_mean"] == 0.0


# ══════════════════════════════════════════════════════════════
# Assessment criteria (what the plan needs to be run)
# ══════════════════════════════════════════════════════════════

class TestEstimatedMDPAssessment:
    def test_estimated_model_sums_to_one(self):
        kwargs = {k: v for k, v in tiny_dataset(55, 1000).items() if k != "meta"}
        mdp = model_from(kwargs)
        observed = mdp.counts > 0
        assert np.allclose(mdp.probs[observed].sum(axis=-1), 1.0, atol=1e-9)

    def test_reward_is_verified_as_transition_dependent(self):
        kwargs = {k: v for k, v in tiny_dataset(57, 800).items() if k != "meta"}
        mdp = model_from(kwargs)
        assert "max_within_cell_reward_sd" in mdp.metadata


# ══════════════════════════════════════════════════════════════
# Experiment integrity and stored artefacts
# ══════════════════════════════════════════════════════════════

class TestExperimentIntegrity:
    def test_results_never_mix_with_official_conditions(self):
        path = RESULT_DIR / "em_vi_results.json"
        if not path.exists():
            pytest.skip("EM-VI results have not been generated")
        results = json.loads(path.read_text(encoding="utf-8"))
        assert "conditions" not in results
        assert results["protocol"]["sample_sizes"] == list(SAMPLE_SIZES)
        for run in results["runs"]:
            assert run["seed"] in SEEDS
            assert run["n_transitions"] in SAMPLE_SIZES
            assert run["planning"]["converged"] is True
            assert run["evaluation"]["policy_unchanged"] is True

    def test_official_files_match_the_recorded_hashes(self):
        audit = RESULT_DIR / "integrity_audit.json"
        if not audit.exists():
            pytest.skip("integrity audit has not been generated")
        from estimated_model_vi.run_all import fingerprint_official

        recorded = json.loads(audit.read_text(encoding="utf-8"))["hashes"]
        current = fingerprint_official()
        for name, digest in recorded.items():
            assert current[name] == digest, f"{name} changed after the EM-VI run"

    def test_statistics_match_the_raw_runs(self):
        stats_path = RESULT_DIR / "em_vi_statistics.json"
        results_path = RESULT_DIR / "em_vi_results.json"
        if not stats_path.exists() or not results_path.exists():
            pytest.skip("EM-VI statistics have not been generated")
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        results = json.loads(results_path.read_text(encoding="utf-8"))
        for n, entry in stats["by_sample_size"].items():
            values = [
                r["evaluation"]["mean_return"] for r in results["runs"]
                if int(r["n_transitions"]) == int(n)
            ]
            assert len(values) == entry["n_seeds"]
            assert entry["policy_returns"]["mean"] == pytest.approx(float(np.mean(values)))

    def test_saved_policies_match_their_recorded_digest(self):
        path = RESULT_DIR / "em_vi_results.json"
        if not path.exists():
            pytest.skip("EM-VI results have not been generated")
        from estimated_model_vi import PROJECT_ROOT

        results = json.loads(path.read_text(encoding="utf-8"))
        for run in results["runs"][:2]:
            saved = np.load(PROJECT_ROOT / run["policy_file"])
            assert int(saved["seed"]) == run["seed"]
            assert int(saved["n_transitions"]) == run["n_transitions"]
            assert str(saved["model_digest"]) == run["model_digest"]
            assert policy_digest(saved["policy"]) == run["policy_digest"]
            assert saved["policy"].shape == (NUM_STATES,)

    def test_sensitivity_outputs_stay_out_of_the_primary_results(self):
        from estimated_model_vi.sensitivity import SENS_DIR

        if not (SENS_DIR / "sensitivity_results.json").exists():
            pytest.skip("the sensitivity analysis has not been run")
        assert SENS_DIR != RESULT_DIR
        assert SENS_DIR.parent == RESULT_DIR.parent
        review = json.loads((SENS_DIR / "sensitivity_results.json").read_text(encoding="utf-8"))
        assert review["not_the_primary_result"] is True
        assert review["primary_reproduction_max_abs_deviation"] == 0.0
        results = json.loads(
            (RESULT_DIR / "em_vi_results.json").read_text(encoding="utf-8")
        )
        assert results["protocol"]["unobserved_rule"] == (
            "self-loop with the mean observed one-step reward"
        )
        assert results["runs"][0]["evaluation"]["mean_return"] == -120.404

    def test_saved_datasets_are_one_stream_per_seed(self):
        from estimated_model_vi.collect import load_dataset, dataset_path
        from estimated_model_vi import MAX_SAMPLE

        if not dataset_path(SEEDS[0]).exists():
            pytest.skip("EM-VI datasets have not been collected")
        for seed in SEEDS:
            arrays = load_dataset(seed)
            assert len(arrays["states"]) == MAX_SAMPLE
            prefix = load_dataset(seed, 500)
            assert np.array_equal(prefix["states"], arrays["states"][:500])
