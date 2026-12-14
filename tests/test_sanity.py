"""
test_sanity.py — Pre-training sanity checks (design doc §5.1).

Checks:
1. Transition probabilities sum to 1 for every (s, a)
2. Goal states are terminal (not in transition model, V=0 for them)
3. SLIP_PROB=0 makes step() fully deterministic for fixed action sequence
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from environment.game_env import TreasureHunterEnv
from environment.grid_map import (
    MAP_INFO,
    NUM_STATES,
    NUM_TREASURE_MASKS,
    pos_to_index,
    state_id,
)


class TestTransitionProbSums:
    """P(s'|s,a) sums to 1 for every (s, a) in the transition model."""

    def test_deterministic_sums(self):
        env = TreasureHunterEnv(slip_prob=0.0, seed=0)
        P = env.get_transition_model()
        for s, actions in P.items():
            for a, transitions in actions.items():
                total = sum(p for _, p, _ in transitions)
                assert abs(total - 1.0) < 1e-12, f"P(·|s={s},a={a}) = {total}"

    def test_stochastic_sums(self):
        env = TreasureHunterEnv(slip_prob=0.1, seed=0)
        P = env.get_transition_model()
        for s, actions in P.items():
            for a, transitions in actions.items():
                total = sum(p for _, p, _ in transitions)
                assert abs(total - 1.0) < 1e-12, f"P(·|s={s},a={a}) = {total}"


class TestGoalTerminal:
    """Goal states should be absorbing/terminal with V=0 in the model."""

    def test_goal_not_in_model(self):
        env = TreasureHunterEnv(slip_prob=0.1, seed=0)
        P = env.get_transition_model()
        gr, gc = MAP_INFO.goal_pos
        for tmask in range(NUM_TREASURE_MASKS):
            gs = state_id(pos_to_index(gr, gc), tmask)
            assert gs not in P, f"Goal state {gs} should not be in transition model"


class TestDeterministicConsistency:
    """SLIP_PROB=0 makes step() fully deterministic regardless of seed."""

    def test_deterministic_actions(self):
        actions = [1, 1, 3, 3, 1, 3, 1, 1, 3, 3]  # D D R R D R D D R R
        trajectories = []
        for seed in [0, 42, 999, 2024]:
            env = TreasureHunterEnv(slip_prob=0.0, seed=seed)
            env.reset()
            traj = []
            for a in actions:
                s, r, d, info = env.step(a)
                traj.append((s, r, d))
                if d:
                    break
            trajectories.append(traj)
        for i in range(1, len(trajectories)):
            assert trajectories[0] == trajectories[i], (
                f"Seed {[0, 42, 999, 2024][i]} produced different trajectory"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
