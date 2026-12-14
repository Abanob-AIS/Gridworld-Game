"""
test_variants.py — Tests for the bonus environment variants.

Covers: default-behaviour preservation, interface compatibility across all
conditions, the V1 start distribution, rejection of invalid starts, the V3
reward override, the V2 transition model, reward-agnostic info flags, and the
frozen-policy evaluation path.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from bonus.variants import (
    CONDITIONS,
    ORIGINAL,
    PROJECT_ROOT,
    VARIANT_1_START,
    VARIANT_2_TRANSITION,
    VARIANT_3_REWARD,
    evaluate_frozen_policy,
    load_frozen_policy,
    make_env,
    summarize_policy_result,
)
from environment.game_env import DEFAULT_REWARDS, TreasureHunterEnv
from environment.grid_map import CELL_WALL, MAP_INFO, NUM_STATES


class TestDefaultBehaviour:
    """The optional overrides must not change the training environment."""

    def test_default_constructor_unchanged(self):
        env = TreasureHunterEnv(slip_prob=0.1, seed=0)
        state = env.reset()
        (row, col), mask = env.index_to_state(state)
        assert (row, col) == MAP_INFO.start_pos
        assert mask == 0
        assert env.get_start_positions() == (MAP_INFO.start_pos,)
        assert env.get_rewards() == DEFAULT_REWARDS

    def test_original_condition_matches_default(self):
        default = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=7)
        original = make_env(ORIGINAL, seed=7)
        # Compare one full deterministic trajectory under slip_prob=0.
        for env in (default, original):
            env.slip_prob = 0.0
            env.reset()
        actions = [cfg.ACTION_DOWN] * 5 + [cfg.ACTION_RIGHT] * 5
        for a in actions:
            s1, r1, d1, i1 = default.step(a)
            s2, r2, d2, i2 = original.step(a)
            assert (s1, r1, d1) == (s2, r2, d2)


class TestInterfaceCompatibility:
    """Every condition keeps the same state/action interface."""

    @pytest.mark.parametrize("spec_key", list(CONDITIONS))
    def test_same_state_and_action_space(self, spec_key):
        env = make_env(CONDITIONS[spec_key], seed=1)
        assert env.get_num_states() == NUM_STATES
        assert env.get_num_actions() == cfg.NUM_ACTIONS
        state = env.reset()
        next_state, reward, done, info = env.step(cfg.ACTION_DOWN)
        assert 0 <= next_state < NUM_STATES
        assert isinstance(reward, float)
        assert isinstance(done, bool)
        assert {"goal_reached", "truncated", "treasure_collected", "trap_hit", "event"} <= set(info)


class TestStartDistribution:
    """Variant 1 changes only the set of initial positions."""

    def test_starts_lie_in_variant_set_and_cover_it(self):
        env = make_env(VARIANT_1_START, seed=3)
        seen = set()
        for _ in range(400):
            env.reset()
            seen.add(env.get_agent_pos())
        assert seen <= set(VARIANT_1_START.start_positions)
        assert seen == set(VARIANT_1_START.start_positions)

    def test_invalid_start_rejected(self):
        wall_cell = MAP_INFO.wall_positions[0]
        with pytest.raises(ValueError):
            TreasureHunterEnv(start_positions=[wall_cell])
        with pytest.raises(ValueError):
            TreasureHunterEnv(start_positions=[MAP_INFO.goal_pos])
        with pytest.raises(ValueError):
            TreasureHunterEnv(start_positions=[(99, 99)])

    def test_original_map_untouched_by_variant_factory(self):
        # The map is shared and must not be mutated by the variant overrides.
        before = MAP_INFO.grid.copy()
        make_env(VARIANT_1_START, seed=0).reset()
        assert np.array_equal(MAP_INFO.grid, before)


class TestRewardOverride:
    """Variant 3 changes the reward values but not the dynamics."""

    def test_treasure_and_step_rewards(self):
        env = make_env(VARIANT_3_REWARD, seed=0)
        env.slip_prob = 0.0
        env.reset()
        for _ in range(4):                       # (0,0) -> (4,0)
            env.step(cfg.ACTION_DOWN)
        state, reward, done, info = env.step(cfg.ACTION_RIGHT)  # T2 at (4,1)
        assert reward == pytest.approx(5.0)
        assert info["treasure_collected"] is True
        # Second entry pays the (new) step cost, not the treasure reward.
        env.step(cfg.ACTION_LEFT)
        _, reward, _, _ = env.step(cfg.ACTION_RIGHT)
        assert reward == pytest.approx(-2.0)
        assert reward != cfg.REWARD_STEP  # proves the evaluator must not compare to cfg

    def test_goal_reward_unchanged(self):
        assert VARIANT_3_REWARD.rewards["goal"] == cfg.REWARD_GOAL


class TestTransitionDynamics:
    """Variant 2 raises the slip probability only."""

    def test_transition_model_probabilities(self):
        env = make_env(VARIANT_2_TRANSITION, seed=0)
        assert env.slip_prob == pytest.approx(0.30)
        model = env.get_transition_model()
        s = env.state_to_index(2, 2, 0)          # interior cell, no wall above/below
        transitions = model[s][cfg.ACTION_DOWN]
        assert sum(p for _, p, _ in transitions) == pytest.approx(1.0)
        # Intended outcome keeps P = 1 - sigma + sigma/4 = 0.775 change;
        # the three slipped outcomes each keep sigma/4 = 0.075.
        probs = sorted((p for _, p, _ in transitions), reverse=True)
        assert probs[0] == pytest.approx(0.775, abs=1e-12)
        assert all(p == pytest.approx(0.075, abs=1e-12) for p in probs[1:])
        # And the training condition uses the original value.
        assert make_env(ORIGINAL, seed=0).slip_prob == pytest.approx(0.10)


class TestFrozenEvaluation:
    """The bonus evaluator loads checkpoints and never trains."""

    def test_vi_frozen_rollout(self):
        agent = load_frozen_policy("vi", 0)
        result = evaluate_frozen_policy(
            agent, "vi", ORIGINAL, eval_seeds=[2000], episodes_per_seed=2
        )
        summary = summarize_policy_result(result)
        assert summary["n_episodes"] == 2
        assert summary["success_rate"] == 1.0
        assert summary["mean_return"] > 0
        # Loading must not have solved anything: the policy table is unchanged.
        checkpoint = PROJECT_ROOT / "experiments/checkpoints/vi_stochastic.npz"
        assert agent.iterations == int(np.load(checkpoint)["iterations"])

    def test_missing_checkpoint_raises(self):
        with pytest.raises(FileNotFoundError):
            load_frozen_policy("ql", 999999)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
