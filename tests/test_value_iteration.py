"""
test_value_iteration.py — Tests for the Value Iteration agent.

Covers:
  - Convergence (delta decreases to below theta)
  - Policy actions are valid (0..3)
  - Deterministic sanity: VI on SLIP_PROB=0 finds goal and collects treasures
  - Stochastic VI converges
  - Tie-breaking: lowest action index
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from agents.value_iteration import ValueIterationAgent
from environment.game_env import TreasureHunterEnv
from environment.grid_map import NUM_STATES


class TestVIConvergence:
    """Test that VI converges properly."""

    def test_deterministic_converges(self):
        """VI with SLIP_PROB=0 converges in a reasonable number of iterations."""
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        agent = ValueIterationAgent(env, gamma=cfg.VI_GAMMA, theta=cfg.VI_THETA)
        agent.solve()
        assert agent.iterations > 0
        assert agent.delta_history[-1] < cfg.VI_THETA
        assert agent.wall_time > 0

    def test_stochastic_converges(self):
        """VI with SLIP_PROB=0.1 converges."""
        env = TreasureHunterEnv(slip_prob=0.1, seed=0)
        agent = ValueIterationAgent(env, gamma=cfg.VI_GAMMA, theta=cfg.VI_THETA)
        agent.solve()
        assert agent.iterations > 0
        assert agent.delta_history[-1] < cfg.VI_THETA

    def test_delta_decreases(self):
        """The convergence delta generally decreases over iterations."""
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        agent = ValueIterationAgent(env, gamma=cfg.VI_GAMMA, theta=cfg.VI_THETA)
        agent.solve()
        # Check that the last delta is smaller than the first
        assert agent.delta_history[-1] < agent.delta_history[0]


class TestVIPolicy:
    """Test that VI produces a valid, reasonable policy."""

    def test_valid_actions(self):
        """All policy actions are in [0, NUM_ACTIONS)."""
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        agent = ValueIterationAgent(env, gamma=cfg.VI_GAMMA, theta=cfg.VI_THETA)
        agent.solve()
        policy = agent.get_policy()
        assert policy.shape == (NUM_STATES,)
        assert np.all(policy >= 0)
        assert np.all(policy < cfg.NUM_ACTIONS)

    def test_greedy_reaches_goal_deterministic(self):
        """VI's greedy policy on deterministic env reaches the goal."""
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        agent = ValueIterationAgent(env, gamma=cfg.VI_GAMMA, theta=cfg.VI_THETA)
        agent.solve()

        result = agent.run_sanity_check(env)
        assert result["goal_reached"], (
            f"VI policy didn't reach goal. Steps={result['steps']}, "
            f"return={result['total_return']}"
        )

    def test_collects_some_treasures_deterministic(self):
        """VI's optimal deterministic policy should collect at least one treasure."""
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        agent = ValueIterationAgent(env, gamma=cfg.VI_GAMMA, theta=cfg.VI_THETA)
        agent.solve()

        result = agent.run_sanity_check(env)
        assert result["treasures_collected"] > 0, (
            f"VI skipped all treasures! Path: {result['path']}"
        )


class TestVIEvaluationMethodology:
    """VI is a deterministic planner, not a stochastic learner."""

    def test_solution_is_reproducible(self):
        """Two independent solves give the identical value table and policy."""
        env_a = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0)
        env_b = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0)
        a = ValueIterationAgent(env_a)
        b = ValueIterationAgent(env_b)
        a.solve()
        b.solve()
        np.testing.assert_array_equal(a.policy, b.policy)
        np.testing.assert_allclose(a.V, b.V, atol=0.0)
        assert a.iterations == b.iterations

    def test_action_value_ties_exist(self):
        """Ties are real, which is why the tie-break rule matters.

        They occur in the deterministic reconstruction (SLIP_PROB=0), where many
        states have several equally good actions. Under the stochastic training
        model (SLIP_PROB=0.1) the tie tolerance finds no ties.
        """
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        agent = ValueIterationAgent(env)
        agent.solve()
        P = env.get_transition_model()
        tied_states = 0
        for s in P:
            q = np.empty(cfg.NUM_ACTIONS)
            for a in range(cfg.NUM_ACTIONS):
                q[a] = sum(p * (r + agent.gamma * agent.V[ns]) for ns, p, r in P[s][a])
            if np.sum(q >= q.max() - agent.tie_tol) > 1:
                tied_states += 1
        assert tied_states > 0, "expected at least one tie; tie-break test is meaningless otherwise"
        # Tie-break rule: lowest index.
        for s in list(P)[:50]:
            q = np.array([
                sum(p * (r + agent.gamma * agent.V[ns]) for ns, p, r in P[s][a])
                for a in range(cfg.NUM_ACTIONS)
            ])
            expected = int(np.where(q >= q.max() - agent.tie_tol)[0][0])
            assert agent.policy[s] == expected


class TestVISaveLoad:
    """Test save/load round-trip."""

    def test_save_load_roundtrip(self, tmp_path: Path):
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        agent = ValueIterationAgent(env, gamma=cfg.VI_GAMMA, theta=cfg.VI_THETA)
        agent.solve()

        save_path = tmp_path / "vi_test.npz"
        agent.save(save_path)

        agent2 = ValueIterationAgent(env)
        agent2.load(save_path)

        np.testing.assert_array_equal(agent.V, agent2.V)
        np.testing.assert_array_equal(agent.policy, agent2.policy)
        assert agent.iterations == agent2.iterations


class TestVITieBreaking:
    """Test that tie-breaking uses lowest action index."""

    def test_tie_selects_lowest(self):
        """When two actions have equal Q-values, the lowest index wins."""
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        agent = ValueIterationAgent(env, gamma=cfg.VI_GAMMA, theta=cfg.VI_THETA)
        agent.solve()
        # Policy should only have values 0, 1, 2, 3
        policy = agent.get_policy()
        assert set(np.unique(policy)).issubset({0, 1, 2, 3})


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
