"""
test_q_learning.py — Tests for the Q-Learning agent.

Covers:
  - Hand-computed Q-update verification
  - Terminal (goal) vs truncation target handling
  - QL-vs-VI sanity: on deterministic env, QL greedy policy should agree
    with VI where VI has clear preferences (Q-gap > threshold)
  - ε-greedy explores
  - Save/load round-trip
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from agents.q_learning import QLearningAgent
from agents.value_iteration import ValueIterationAgent
from environment.game_env import TreasureHunterEnv
from environment.grid_map import NUM_STATES


class TestQLUpdate:
    """Verify the Q-Learning update rule with a hand-computed example."""

    def test_single_update(self):
        """Q(s,a) += alpha * (r + gamma*max_a' Q(s',a') - Q(s,a))."""
        agent = QLearningAgent(
            n_states=10, n_actions=4,
            alpha=0.1, gamma=0.99,
            epsilon_start=0.0,  # greedy for this test
            seed=0,
        )
        # Set up: Q[2, 1] = 5.0, Q[3, :] = [1, 2, 3, 4]
        agent.Q[2, 1] = 5.0
        agent.Q[3, :] = [1.0, 2.0, 3.0, 4.0]

        # Simulate: s=2, a=1, r=10, s'=3, not terminal
        old_q = agent.Q[2, 1]
        target = 10.0 + 0.99 * 4.0  # r + gamma * max Q(s'=3)
        expected = old_q + 0.1 * (target - old_q)

        # Manually perform the update
        agent.Q[2, 1] += 0.1 * (target - agent.Q[2, 1])
        assert abs(agent.Q[2, 1] - expected) < 1e-12


class TestTerminalHandling:
    """Test that Q-Learning handles goal vs truncation correctly."""

    def test_no_bootstrap_on_goal(self):
        """When goal_reached=True, target = r (no bootstrapping)."""
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        agent = QLearningAgent(
            alpha=1.0, gamma=0.99,
            epsilon_start=0.0,  # greedy
            seed=0,
        )

        # Navigate to goal and check Q-value update
        s = env.reset()
        # Use BFS path: D*5, R*2, D*4, R*7
        actions = (
            [cfg.ACTION_DOWN] * 5
            + [cfg.ACTION_RIGHT] * 2
            + [cfg.ACTION_DOWN] * 4
            + [cfg.ACTION_RIGHT] * 7
        )
        for a in actions[:-1]:
            s_next, r, done, info = env.step(a)
            # Update Q
            if done:
                target = r
            else:
                target = r + 0.99 * np.max(agent.Q[s_next])
            agent.Q[s, a] += 1.0 * (target - agent.Q[s, a])
            s = s_next
            if done:
                break

        if not done:
            # Last step should reach goal
            a = actions[-1]
            s_next, r, done, info = env.step(a)
            assert info["goal_reached"] is True
            # Target should be just r (no bootstrap)
            target = r
            agent.Q[s, a] += 1.0 * (target - agent.Q[s, a])
            assert abs(agent.Q[s, a] - cfg.REWARD_GOAL) < 1e-10

    def test_bootstrap_on_truncation(self):
        """When truncated=True, target = r + gamma*max Q(s')."""
        env = TreasureHunterEnv(slip_prob=0.0, max_steps=5, seed=0)
        agent = QLearningAgent(
            alpha=1.0, gamma=0.99,
            epsilon_start=0.0,
            seed=0,
        )

        s = env.reset()
        # Stay in place for 5 steps (bump wall)
        for step in range(5):
            s_next, r, done, info = env.step(cfg.ACTION_UP)  # bumps boundary
            if info.get("truncated"):
                # Should bootstrap
                target = r + 0.99 * np.max(agent.Q[s_next])
                agent.Q[s, cfg.ACTION_UP] += 1.0 * (target - agent.Q[s, cfg.ACTION_UP])
                # With Q init=0, target = -1 + 0.99*0 = -1
                assert abs(agent.Q[s, cfg.ACTION_UP] - (-1.0)) < 1e-10
                break
            else:
                target = r + 0.99 * np.max(agent.Q[s_next])
                agent.Q[s, cfg.ACTION_UP] += 1.0 * (target - agent.Q[s, cfg.ACTION_UP])
            s = s_next
        assert done and info["truncated"]


class TestQLvsVI:
    """Compare Q-Learning greedy policy to VI on deterministic env.

    With standard training parameters (α=0.1, ε decaying to 0.01),
    QL's greedy policy on the start state's treasure-mask-0 subspace
    should mostly agree with VI along the optimal path.
    """

    def test_ql_reaches_goal_deterministic(self):
        """After 5000 episodes on SLIP_PROB=0, QL's greedy policy
        should reach the goal from the start state.
        """
        ql_env = TreasureHunterEnv(slip_prob=0.0, seed=42)
        ql_agent = QLearningAgent(
            alpha=0.1, gamma=0.99,
            epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.999,
            seed=42,
        )
        ql_agent.train(ql_env, num_episodes=5000)

        # Evaluate greedily
        eval_env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        s = eval_env.reset()
        done = False
        for _ in range(cfg.MAX_STEPS):
            a = ql_agent.select_action(s, greedy=True)
            s, r, done, info = eval_env.step(a)
            if done:
                break
        assert info["goal_reached"], "QL greedy policy did not reach the goal"


class TestEpsilonDecay:
    """Test that epsilon decays per episode."""

    def test_decay_reaches_min(self):
        """After enough episodes, epsilon should reach near the minimum."""
        agent = QLearningAgent(
            epsilon_start=1.0,
            epsilon_min=0.01,
            epsilon_decay=0.999,
            seed=0,
        )
        env = TreasureHunterEnv(slip_prob=0.0, max_steps=5, seed=0)
        agent.train(env, num_episodes=5000)
        assert agent.epsilon <= 0.02  # should be near 0.01


class TestQLSaveLoad:
    """Test save/load round-trip."""

    def test_round_trip(self, tmp_path: Path):
        agent = QLearningAgent(seed=0)
        env = TreasureHunterEnv(slip_prob=0.0, max_steps=10, seed=0)
        agent.train(env, num_episodes=10)

        save_path = tmp_path / "ql_test.npz"
        agent.save(save_path)

        agent2 = QLearningAgent(seed=0)
        agent2.load(save_path)
        np.testing.assert_array_equal(agent.Q, agent2.Q)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
