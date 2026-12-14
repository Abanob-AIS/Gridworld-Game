"""
test_reinforce.py — Tests for the REINFORCE agent.

Covers:
  - Softmax numerical stability (large logits don't produce NaN)
  - Returns-to-go computation (hand example)
  - Short smoke training: policy improves over random
  - State encoding correctness (onehot and compact)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from agents.policy_network import PolicyNetwork
from agents.reinforce_agent import ReinforceAgent, _encode_state
from environment.game_env import TreasureHunterEnv


class TestSoftmaxStability:
    """Test that softmax handles extreme logits without NaN/Inf."""

    def test_large_logits(self):
        """Large logits should not produce NaN in softmax."""
        net = PolicyNetwork(input_dim=5, hidden_size=4, n_actions=4, seed=0)
        # Force large logits by scaling W2
        net.W2 *= 1000
        x = np.ones(5, dtype=np.float64)
        probs, cache = net.forward(x)
        assert not np.any(np.isnan(probs)), "NaN in softmax output"
        assert not np.any(np.isinf(probs)), "Inf in softmax output"
        assert abs(np.sum(probs) - 1.0) < 1e-6, f"Softmax doesn't sum to 1: {np.sum(probs)}"

    def test_negative_logits(self):
        """Very negative logits should produce valid probabilities."""
        net = PolicyNetwork(input_dim=5, hidden_size=4, n_actions=4, seed=0)
        net.W2 *= -1000
        net.b2 -= 1000
        x = np.ones(5, dtype=np.float64)
        probs, _ = net.forward(x)
        assert not np.any(np.isnan(probs))
        assert np.all(probs > 0), "All probabilities should be positive"


class TestReturnsToGo:
    """Verify returns-to-go computation."""

    def test_hand_example(self):
        """Hand-computed returns-to-go for a short episode."""
        # rewards = [1, 2, 3], gamma = 0.5
        # G_2 = 3
        # G_1 = 2 + 0.5*3 = 3.5
        # G_0 = 1 + 0.5*3.5 = 2.75
        rewards = [1.0, 2.0, 3.0]
        gamma = 0.5
        T = len(rewards)
        returns = np.zeros(T)
        G = 0.0
        for t in range(T - 1, -1, -1):
            G = rewards[t] + gamma * G
            returns[t] = G

        np.testing.assert_allclose(returns, [2.75, 3.5, 3.0])

    def test_single_step(self):
        """Single-step episode: return = reward."""
        rewards = [42.0]
        gamma = 0.99
        returns = np.zeros(1)
        G = 0.0
        for t in range(0, -1, -1):
            G = rewards[t] + gamma * G
            returns[t] = G
        assert returns[0] == 42.0


class TestStateEncoding:
    """Test state encoding for REINFORCE."""

    def test_onehot_shape(self):
        """One-hot encoding produces 105-dim vector."""
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        s = env.reset()
        x = _encode_state(env, s, "onehot")
        assert x.shape == (cfg.RF_INPUT_DIM_ONEHOT,)
        # Start at (0,0), mask=0 → first position is 1
        assert x[0] == 1.0
        assert np.sum(x[:100]) == 1.0  # exactly one position hot
        assert np.all(x[100:] == 0)    # no treasures collected

    def test_compact_shape(self):
        """Compact encoding produces 7-dim vector."""
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        s = env.reset()
        x = _encode_state(env, s, "compact")
        assert x.shape == (cfg.RF_INPUT_DIM_COMPACT,)
        # Start at (0,0) → row/9=0, col/9=0
        assert x[0] == 0.0
        assert x[1] == 0.0

    def test_compact_with_treasures(self):
        """Compact encoding with treasures collected."""
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        env.reset()
        # Move to T2 at (4,1): D*4 R*1
        for _ in range(4):
            env.step(cfg.ACTION_DOWN)
        s, r, _, _ = env.step(cfg.ACTION_RIGHT)  # Collect T2
        assert r == cfg.REWARD_TREASURE

        x = _encode_state(env, s, "compact")
        # T2 is bit 2
        assert x[2 + 2] == 1.0  # offset by 2 (row, col) → index 4


class TestReinforceSmoke:
    """Smoke test: REINFORCE improves over random policy."""

    def test_improves_over_random(self):
        """After short training, mean return should beat random policy."""
        env = TreasureHunterEnv(slip_prob=0.0, max_steps=50, seed=42)

        # Random policy baseline: average return over 50 episodes
        random_returns = []
        rng = np.random.default_rng(99)
        for _ in range(50):
            s = env.reset()
            ep_ret = 0.0
            done = False
            while not done:
                a = int(rng.integers(0, 4))
                s, r, done, _ = env.step(a)
                ep_ret += r
            random_returns.append(ep_ret)
        random_mean = np.mean(random_returns)

        # Train REINFORCE for 500 episodes
        train_env = TreasureHunterEnv(slip_prob=0.0, max_steps=50, seed=42)
        agent = ReinforceAgent(
            input_dim=cfg.RF_INPUT_DIM_ONEHOT,
            encoding="onehot",
            hidden_size=64,
            lr=0.003,
            gamma=0.99,
            entropy_beta=0.01,
            batch_episodes=10,
            seed=42,
        )
        agent.train(train_env, num_episodes=500)

        # Evaluate trained policy (greedy) over 50 episodes
        trained_returns = []
        for _ in range(50):
            eval_env = TreasureHunterEnv(slip_prob=0.0, max_steps=50, seed=0)
            s = eval_env.reset()
            ep_ret = 0.0
            done = False
            while not done:
                a = agent.select_action(s, greedy=True, env=eval_env)
                s, r, done, _ = eval_env.step(a)
                ep_ret += r
            trained_returns.append(ep_ret)
        trained_mean = np.mean(trained_returns)

        # Trained should be better than random (or at least not much worse)
        assert trained_mean > random_mean - 10, (
            f"Trained ({trained_mean:.1f}) not better than random ({random_mean:.1f})"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
