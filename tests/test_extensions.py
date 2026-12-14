"""test_extensions.py — The optimistic Q-Learning extension must only change
the initial table value and must keep the baseline class untouched."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from agents.q_learning import QLearningAgent
from agents.q_learning_extensions import OptimisticQLearning
from environment.game_env import TreasureHunterEnv


def test_baseline_still_starts_at_zero():
    baseline = QLearningAgent(seed=0)
    assert np.all(baseline.Q == 0.0)


def test_extension_starts_optimistic_and_trains():
    agent = OptimisticQLearning(optimistic_value=165.0, seed=42)
    assert np.all(agent.Q == 165.0)
    assert agent.optimistic_value == 165.0

    env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=42)
    agent.train(env, num_episodes=2)
    assert agent.Q.min() < 165.0
    assert len(agent.episode_returns) == 2


def test_optimistic_value_survives_save_load(tmp_path: Path):
    agent = OptimisticQLearning(optimistic_value=123.0, seed=0)
    path = tmp_path / "opt.npz"
    agent.save(path)

    loaded = OptimisticQLearning(optimistic_value=0.0, seed=0)
    loaded.load(path)
    assert loaded.optimistic_value == 123.0
    assert np.all(loaded.Q == 123.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
