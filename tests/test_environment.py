"""
test_environment.py — Comprehensive tests for TreasureHunterEnv.

Covers: determinism with SLIP_PROB=0, stochastic consistency,
transition model sums-to-1, goal absorbing, termination vs truncation,
treasure one-time reward, wall bump, trap behavior, state index round-trip,
and empirical frequency validation.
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
    index_to_pos,
    pos_to_index,
    split_state_id,
    state_id,
)


# ── Helpers ─────────────────────────────────────────────────

def make_det_env(seed: int = 0) -> TreasureHunterEnv:
    """Deterministic env (SLIP_PROB=0)."""
    return TreasureHunterEnv(slip_prob=0.0, seed=seed)


def make_stoch_env(seed: int = 42) -> TreasureHunterEnv:
    """Stochastic env (SLIP_PROB=0.1)."""
    return TreasureHunterEnv(slip_prob=0.1, seed=seed)


# ── 1. State index round-trip ───────────────────────────────

class TestStateIndex:
    def test_round_trip_all(self):
        env = make_det_env()
        for s in range(NUM_STATES):
            (r, c), tmask = env.index_to_state(s)
            assert env.state_to_index(r, c, tmask) == s

    def test_start_state(self):
        env = make_det_env()
        s = env.reset()
        (r, c), tmask = env.index_to_state(s)
        assert (r, c) == MAP_INFO.start_pos
        assert tmask == 0


# ── 2. Deterministic step (SLIP_PROB=0) ─────────────────────

class TestDeterministic:
    def test_same_actions_same_result(self):
        """SLIP_PROB=0 makes step() fully deterministic."""
        actions = [cfg.ACTION_DOWN] * 5 + [cfg.ACTION_RIGHT] * 5
        results1 = []
        results2 = []
        for trial_results in [results1, results2]:
            env = make_det_env(seed=99)
            env.reset()
            for a in actions:
                s, r, done, info = env.step(a)
                trial_results.append((s, r, done, info["goal_reached"], info["truncated"]))
                if done:
                    break
        assert results1 == results2

    def test_wall_bump(self):
        """Moving into a wall leaves agent in place, reward = STEP."""
        env = make_det_env()
        env.reset()  # agent at (0,0)
        # UP from (0,0) is out of bounds
        s, r, done, info = env.step(cfg.ACTION_UP)
        (row, col), _ = env.index_to_state(s)
        assert (row, col) == (0, 0)
        assert r == cfg.REWARD_STEP
        assert not done

    def test_move_to_wall_cell(self):
        """Moving into cell (0,3)=WALL stays in place."""
        env = make_det_env()
        env.reset()  # (0,0)
        # Move RIGHT 3 times: (0,0)->(0,1)->(0,2)->wall at (0,3) stays (0,2)
        env.step(cfg.ACTION_RIGHT)  # (0,1)
        env.step(cfg.ACTION_RIGHT)  # (0,2)
        s, r, done, info = env.step(cfg.ACTION_RIGHT)  # tries (0,3)=wall
        (row, col), _ = env.index_to_state(s)
        assert (row, col) == (0, 2)
        assert r == cfg.REWARD_STEP


# ── 3. Treasure one-time reward ─────────────────────────────

class TestTreasure:
    def test_collect_treasure_once(self):
        """Collecting a treasure gives +20 the first time, -1 after."""
        env = make_det_env()
        env.reset()
        # T2 is at (4,1). Path: (0,0) -> down 4 -> right 1
        for _ in range(4):
            env.step(cfg.ACTION_DOWN)
        s, r, done, info = env.step(cfg.ACTION_RIGHT)  # onto T2 at (4,1)
        assert r == cfg.REWARD_TREASURE
        (row, col), tmask = env.index_to_state(s)
        assert (row, col) == (4, 1)
        assert tmask & (1 << 2)  # T2 bit set

        # Step away and back
        env.step(cfg.ACTION_LEFT)   # (4,0)
        s2, r2, _, _ = env.step(cfg.ACTION_RIGHT)  # back to (4,1)
        assert r2 == cfg.REWARD_STEP  # already collected


# ── 4. Trap behavior ───────────────────────────────────────

class TestTrap:
    def test_trap_penalty(self):
        """Stepping on trap gives REWARD_TRAP, agent moves there."""
        env = make_det_env()
        env.reset()  # (0,0)
        # Trap X at (4,6). Navigate: D4, R6
        for _ in range(4):
            env.step(cfg.ACTION_DOWN)
        # Now at (4,0). Go right 6 times: (4,1)T, (4,2), wall at (4,3) stays
        env.step(cfg.ACTION_RIGHT)  # (4,1) treasure
        env.step(cfg.ACTION_RIGHT)  # (4,2)
        # (4,3) is wall. Go down to avoid.
        env.step(cfg.ACTION_DOWN)   # (5,2)
        env.step(cfg.ACTION_DOWN)   # (6,2)
        env.step(cfg.ACTION_UP)     # (5,2)
        # Navigate around wall to reach (4,6): go (5,2)->(5,3)->(5,4)->(4,4)->(4,5)->(4,6)
        env.step(cfg.ACTION_RIGHT)  # (5,3)
        env.step(cfg.ACTION_RIGHT)  # (5,4)
        env.step(cfg.ACTION_UP)     # (4,4)
        env.step(cfg.ACTION_RIGHT)  # (4,5)
        s, r, done, info = env.step(cfg.ACTION_RIGHT)  # (4,6) = trap X
        assert r == cfg.REWARD_TRAP
        (row, col), _ = env.index_to_state(s)
        assert (row, col) == (4, 6)
        assert not done  # trap doesn't end episode


# ── 5. Goal termination ────────────────────────────────────

class TestGoal:
    def test_reach_goal(self):
        """Reaching (9,9) gives +100, done=True, goal_reached=True.

        Uses BFS-shortest path: D*5, R*2, D*4, R*7 (18 steps).
        """
        env = make_det_env()
        env.reset()
        # Path: (0,0)->D->(1,0)->D->(2,0)->D->(3,0)->D->(4,0)->D->(5,0)
        #        ->R->(5,1)->R->(5,2)->D->(6,2)->D->(7,2) (note: 6,0=wall so go R first)
        #        ->D->(8,2)->D->(9,2)->R*7->(9,9)=goal
        actions = (
            [cfg.ACTION_DOWN] * 5     # (0,0)->(5,0)
            + [cfg.ACTION_RIGHT] * 2  # (5,0)->(5,2)
            + [cfg.ACTION_DOWN] * 4   # (5,2)->(9,2)
            + [cfg.ACTION_RIGHT] * 7  # (9,2)->(9,9)
        )
        done = False
        for a in actions:
            s, r, done, info = env.step(a)
            if done:
                break
        assert done
        assert info["goal_reached"] is True
        assert info["truncated"] is False
        assert r == cfg.REWARD_GOAL


# ── 6. Truncation (timeout) ────────────────────────────────

class TestTruncation:
    def test_timeout(self):
        """200 steps without goal → done=True, truncated=True."""
        env = TreasureHunterEnv(slip_prob=0.0, max_steps=10, seed=0)
        env.reset()
        done = False
        info = {}
        for _ in range(10):
            s, r, done, info = env.step(cfg.ACTION_UP)  # bumps wall, stays at (0,0)
            if done:
                break
        assert done
        assert info["truncated"] is True
        assert info["goal_reached"] is False

    def test_info_initialized_each_step(self):
        """info is freshly initialized every step()."""
        env = make_det_env()
        env.reset()
        _, _, _, info1 = env.step(cfg.ACTION_DOWN)
        assert "goal_reached" in info1
        assert "truncated" in info1
        assert info1["goal_reached"] is False
        assert info1["truncated"] is False


# ── 7. Transition model probabilities sum to 1 ─────────────

class TestTransitionModel:
    def test_probabilities_sum_to_one(self):
        """For every non-terminal valid (s,a), P(s'|s,a) sums to 1."""
        env = make_stoch_env()
        P = env.get_transition_model()
        for s, actions in P.items():
            for a, transitions in actions.items():
                total_prob = sum(p for _, p, _ in transitions)
                assert abs(total_prob - 1.0) < 1e-12, \
                    f"P(·|s={s},a={a}) sums to {total_prob}"

    def test_goal_states_not_in_model(self):
        """Goal states are terminal and should not appear as source states."""
        env = make_stoch_env()
        P = env.get_transition_model()
        goal_r, goal_c = MAP_INFO.goal_pos
        for tmask in range(NUM_TREASURE_MASKS):
            goal_s = state_id(pos_to_index(goal_r, goal_c), tmask)
            assert goal_s not in P, f"Goal state {goal_s} should not be in transition model"

    def test_deterministic_model_single_outcome(self):
        """With SLIP_PROB=0, each (s,a) has exactly one outcome with prob 1."""
        env = make_det_env()
        P = env.get_transition_model()
        for s, actions in P.items():
            for a, transitions in actions.items():
                assert len(transitions) == 1, \
                    f"s={s},a={a}: expected 1 outcome, got {len(transitions)}"
                ns, prob, rew = transitions[0]
                assert abs(prob - 1.0) < 1e-12

    def test_empirical_frequencies_match_model(self):
        """Empirical step() frequencies should match P(s'|s,a) within tolerance."""
        seed = 12345
        n_samples = 20_000
        env_model = TreasureHunterEnv(slip_prob=0.1, seed=0)
        P = env_model.get_transition_model()

        # Pick a few representative (s, a) pairs
        test_cases = [
            (state_id(pos_to_index(0, 0), 0), cfg.ACTION_DOWN),   # start, go down
            (state_id(pos_to_index(5, 3), 0), cfg.ACTION_RIGHT),  # middle
            (state_id(pos_to_index(4, 0), 0), cfg.ACTION_RIGHT),  # near treasure T2
        ]

        rng = np.random.default_rng(seed)

        for s, a in test_cases:
            (r, c), tmask = env_model.index_to_state(s)
            # We can't just call env.step because that changes state.
            # Instead, create a fresh env each time and manually set state.
            counts: dict[int, int] = {}
            for _ in range(n_samples):
                env = TreasureHunterEnv(slip_prob=0.1, seed=int(rng.integers(0, 2**31)))
                env.reset()
                # Manually set state
                env._agent_row = r
                env._agent_col = c
                env._treasure_mask = tmask
                env._step_count = 0
                env._done = False
                ns, _, _, _ = env.step(a)
                counts[ns] = counts.get(ns, 0) + 1

            # Compare with model
            model_probs = {ns: p for ns, p, _ in P[s][a]}
            for ns, p_model in model_probs.items():
                empirical = counts.get(ns, 0) / n_samples
                # Tolerance: allow 3 sigma for binomial
                sigma = np.sqrt(p_model * (1 - p_model) / n_samples)
                assert abs(empirical - p_model) < max(5 * sigma, 0.01), \
                    f"s={s},a={a},s'={ns}: model={p_model:.4f}, empirical={empirical:.4f}"


# ── 8. SLIP_PROB=0 makes step fully deterministic ──────────

class TestSlipProbZero:
    def test_multiple_runs_identical(self):
        """With SLIP_PROB=0, different seeds produce identical trajectories."""
        actions = [1, 1, 1, 3, 3, 3, 1, 1, 3, 3]
        results = []
        for seed in [0, 999, 42]:
            env = TreasureHunterEnv(slip_prob=0.0, seed=seed)
            env.reset()
            run = []
            for a in actions:
                s, r, d, info = env.step(a)
                run.append((s, r, d))
                if d:
                    break
            results.append(run)
        assert results[0] == results[1] == results[2]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
