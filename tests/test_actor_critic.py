"""test_actor_critic.py — Interface and update checks for the tabular
Actor-Critic extension.  These tests do not require any trained checkpoint."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from agents.actor_critic import TabularActorCritic
from environment.game_env import TreasureHunterEnv


class TestPolicy:
    def test_softmax_is_a_distribution(self):
        agent = TabularActorCritic(seed=0)
        probs = agent.policy_probs(0)
        assert probs.shape == (cfg.NUM_ACTIONS,)
        assert probs.sum() == pytest.approx(1.0)
        assert np.all(probs > 0)

    def test_greedy_is_argmax_lowest_index(self):
        agent = TabularActorCritic(seed=0)
        agent.theta[5] = np.array([0.0, 2.0, 2.0, -1.0])
        assert agent.select_action(5, greedy=True) == 1
        assert agent.get_policy()[5] == 1

    def test_sampled_action_is_valid(self):
        agent = TabularActorCritic(seed=0)
        actions = {agent.select_action(3) for _ in range(200)}
        assert actions <= set(range(cfg.NUM_ACTIONS))


class TestUpdates:
    def test_one_episode_updates_actor_critic_and_logs(self):
        agent = TabularActorCritic(seed=3)
        env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=3)
        agent.train(env, num_episodes=3)
        assert np.any(agent.theta != 0.0)
        assert np.any(agent.V != 0.0)
        assert len(agent.episode_returns) == 3
        assert len(agent.cumulative_steps) == 3

    def test_save_load_roundtrip(self, tmp_path: Path):
        agent = TabularActorCritic(seed=1)
        env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=1)
        agent.train(env, num_episodes=2)
        path = tmp_path / "ac.npz"
        agent.save(path)

        loaded = TabularActorCritic(seed=1)
        loaded.load(path)
        assert np.array_equal(loaded.theta, agent.theta)
        assert np.array_equal(loaded.V, agent.V)
        assert loaded.episode_returns == agent.episode_returns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
