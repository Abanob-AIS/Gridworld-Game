"""Tests for the official bonus package (seeded VI, variants, freezing)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from bonus.variants import ORIGINAL, make_env
from official_bonus import CHECKPOINT_DIR, RESULT_DIR
from official_bonus.hashing import array_hash, policy_hashes
from official_bonus.specs import (
    ALLOWED_CHANGES,
    OFFICIAL_CONDITIONS,
    OFFICIAL_VARIANTS,
    verify_original_environment,
    verify_single_factor,
)
from official_bonus.vi_seeded import SeededValueIterationAgent


class TestOfficialVariants:
    def test_exactly_three_official_variants(self):
        assert OFFICIAL_VARIANTS == (
            "variant1_start", "variant2_transition", "variant3b_treasure_only",
        )
        assert "variant3_reward" not in OFFICIAL_CONDITIONS
        assert OFFICIAL_CONDITIONS == ("original", *OFFICIAL_VARIANTS)

    def test_single_factor_verification_passes(self):
        report = verify_single_factor()
        assert set(report["variants"]) == set(OFFICIAL_VARIANTS)
        for key, entry in report["variants"].items():
            assert entry["changed_fields"] == sorted(ALLOWED_CHANGES[key])

    def test_original_environment_unchanged(self):
        info = verify_original_environment()
        assert info["slip_prob"] == cfg.SLIP_PROB == 0.10
        assert info["rewards"] == {
            "goal": 100.0, "treasure": 20.0, "trap": -15.0, "step": -1.0,
        }
        assert info["start_positions"] == [[0, 0]]
        assert info["max_steps"] == 200


class TestSeededValueIteration:
    def test_same_seed_is_reproducible(self):
        a = SeededValueIterationAgent(make_env(ORIGINAL, seed=0), seed=7)
        b = SeededValueIterationAgent(make_env(ORIGINAL, seed=0), seed=7)
        a.solve()
        b.solve()
        assert np.array_equal(a.policy, b.policy)
        assert np.allclose(a.V, b.V, atol=0, rtol=0)
        assert a.init_method == "uniform"
        assert a.initial_value_std > 0

    def test_converges_and_keeps_terminal_values_zero(self):
        agent = SeededValueIterationAgent(make_env(ORIGINAL, seed=0), seed=42)
        agent.solve()
        assert agent.delta_history[-1] < cfg.VI_THETA
        model = make_env(ORIGINAL, seed=0).get_transition_model()
        terminal = [s for s in range(agent.n_states) if s not in model]
        assert terminal, "the map must contain terminal goal states"
        assert np.all(agent.V[terminal] == 0.0)

    def test_policy_is_greedy_for_its_own_values(self):
        agent = SeededValueIterationAgent(make_env(ORIGINAL, seed=0), seed=5)
        agent.solve()
        model = agent.env.get_transition_model()
        for s in list(model)[:50]:
            q = np.array([
                sum(p * (r + agent.gamma * agent.V[ns]) for ns, p, r in model[s][a])
                for a in range(agent.n_actions)
            ])
            assert q[agent.policy[s]] >= q.max() - 1e-6


class TestFreezing:
    def test_policy_hash_changes_with_policy(self):
        agent = SeededValueIterationAgent(make_env(ORIGINAL, seed=0), seed=3)
        agent.solve()
        before = policy_hashes(agent, "vi")
        agent.policy[0] = (agent.policy[0] + 1) % cfg.NUM_ACTIONS
        after = policy_hashes(agent, "vi")
        assert before["policy_hash"] != after["policy_hash"]
        assert before["V"] == after["V"]

    def test_array_hash_is_dtype_sensitive(self):
        base = np.array([1, 2, 3], dtype=np.int32)
        assert array_hash(base) != array_hash(base.astype(np.int64))
        assert array_hash(base) == array_hash(base.copy())


class TestStoredOfficialResults:
    def test_inventory_and_results_exist_and_are_consistent(self):
        inventory_path = RESULT_DIR / "training_inventory.json"
        results_path = RESULT_DIR / "official_bonus_results.json"
        if not inventory_path.exists() or not results_path.exists():
            pytest.skip("official bonus results have not been generated")
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        results = json.loads(results_path.read_text(encoding="utf-8"))
        assert inventory["complete"] is True
        assert inventory["counts"] == {"vi": 5, "ql": 5, "rf": 5}
        assert results["freeze"]["verified"] is True
        assert results["freeze"]["vi_solve_calls_during_evaluation"] == 0
        assert all(
            n == 500
            for cond in results["episode_counts"].values()
            for method in cond.values()
            for n in method.values()
        )
        assert (CHECKPOINT_DIR / "vi_plan_seed42.npz").exists()
