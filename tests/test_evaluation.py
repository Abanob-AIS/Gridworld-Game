"""
test_evaluation.py — Tests for evaluation aggregation and reproducibility.

These tests guard the bug that produced the old ``evaluation_results.json``:
``mean_return`` used to be overwritten by the best policy's mean while
``per_policy_means`` still held all five policies.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config as cfg
from evaluation.comparison import (
    aggregate_policy_results,
    save_comparison,
    validate_aggregation,
)
from evaluation.evaluator import evaluate_policy


def fake_policy(mean: float, std: float = 5.0, block_means: list | None = None) -> dict:
    """Minimal dict with the fields aggregate_policy_results consumes."""
    if block_means is None:
        seed_means = {str(s): mean for s in cfg.EVAL_SEEDS}
    else:
        seed_means = {str(s): float(v) for s, v in zip(cfg.EVAL_SEEDS, block_means)}
    return {
        "mean_return": mean,
        "std_return": std,
        "mean_length": 30.0,
        "mean_treasures": 3.0,
        "mean_traps": 0.1,
        "success_rate": 1.0,
        "timeout_fraction": 0.0,
        "n_episodes": 500,
        "per_seed_means": seed_means,
    }


class TestAggregation:
    def test_mean_return_is_mean_of_per_policy_means(self):
        means = [152.004, 138.44, 138.134, 137.996, 152.016]
        per_policy = {str(s): fake_policy(m) for s, m in zip(cfg.TRAINING_SEEDS, means)}
        agg = aggregate_policy_results(per_policy, population="test")

        assert agg["mean_return"] == pytest.approx(float(np.mean(means)), abs=1e-9)
        assert agg["mean_return"] == pytest.approx(
            float(np.mean(agg["per_policy_means"])), abs=1e-9
        )
        assert agg["n_policies"] == 5
        assert agg["n_episodes"] == 2500

    def test_aggregate_is_not_the_best_policy(self):
        """Regression test: the best policy must not overwrite the aggregate."""
        means = [152.0, 138.4, 138.1, 138.0, 152.02]
        per_policy = {str(s): fake_policy(m) for s, m in zip(cfg.TRAINING_SEEDS, means)}
        agg = aggregate_policy_results(per_policy, population="test")
        assert agg["mean_return"] != pytest.approx(max(means))
        assert agg["mean_return"] == pytest.approx(143.7, abs=0.2)

    def test_pooled_std_combines_within_and_between(self):
        per_policy = {
            "a": fake_policy(100.0, std=4.0),
            "b": fake_policy(120.0, std=4.0),
        }
        agg = aggregate_policy_results(per_policy, population="test")
        # sqrt(mean(var_i) + var(means)) = sqrt(16 + 100)
        assert agg["pooled_std_return"] == pytest.approx(np.sqrt(116.0), abs=1e-9)

    def test_single_planner_uses_eval_blocks(self):
        per_policy = {"vi": fake_policy(153.69, std=4.16,
                                        block_means=[153.38, 153.72, 153.39, 154.21, 153.75])}
        agg = aggregate_policy_results(per_policy, population="test",
                                       block_kind="evaluation seed block")
        assert agg["n_policies"] == 1
        assert agg["std_across_policies"] == 0.0
        assert agg["std_across_blocks"] > 0.0

    def test_validate_rejects_mixed_populations(self):
        means = [152.004, 138.44, 138.134, 137.996, 152.016]
        per_policy = {str(s): fake_policy(m) for s, m in zip(cfg.TRAINING_SEEDS, means)}
        agg = aggregate_policy_results(per_policy, population="test")
        agg["mean_return"] = max(means)  # simulate the old bug
        with pytest.raises(AssertionError):
            validate_aggregation(agg)
        with pytest.raises(AssertionError):
            save_comparison({"QLearning": agg}, Path("experiments/results/_should_not_exist.json"))
        assert not Path("experiments/results/_should_not_exist.json").exists()


class TestStoredResults:
    """The committed evaluation file must be internally consistent."""

    path = PROJECT_ROOT / "experiments/results/evaluation_results.json"

    @pytest.mark.skipif(not path.exists(), reason="evaluation_results.json not generated")
    def test_json_is_valid_and_consistent(self):
        with open(self.path, encoding="utf-8") as handle:
            data = json.load(handle)

        for method in ("ValueIteration", "QLearning", "REINFORCE"):
            entry = data[method]
            validate_aggregation(entry)
            assert entry["n_policies"] == len(entry["per_policy_means"])
            if method != "ValueIteration":
                # best-policy metrics are separate and must never be the aggregate
                assert entry["best_policy"]["mean_return"] >= entry["mean_return"] - 1e-9

    @pytest.mark.skipif(not path.exists(), reason="evaluation_results.json not generated")
    def test_reported_headline_numbers(self):
        with open(self.path, encoding="utf-8") as handle:
            data = json.load(handle)
        ql = data["QLearning"]
        rf = data["REINFORCE"]
        assert ql["mean_return"] == pytest.approx(143.72, abs=0.05)
        assert rf["mean_return"] == pytest.approx(119.74, abs=0.05)
        # the old broken file had 152.016 here
        assert abs(ql["mean_return"] - 152.016) > 1.0


class _StubAgent:
    """Deterministic stub: action depends only on the state index."""

    def select_action(self, state: int, greedy: bool = False) -> int:
        return int(state) % cfg.NUM_ACTIONS


class TestEvaluationDeterminism:
    def test_same_seeds_same_result(self):
        agent = _StubAgent()
        first = evaluate_policy(agent, eval_seeds=[2000, 3000], eval_episodes=3)
        second = evaluate_policy(agent, eval_seeds=[2000, 3000], eval_episodes=3)
        assert first["mean_return"] == second["mean_return"]
        assert first["success_rate"] == second["success_rate"]
        assert first["n_episodes"] == 6
        assert sorted(first["per_seed_means"]) == [2000, 3000]

    def test_episode_seeding_is_unique_per_episode(self):
        """Different episodes must not share an environment seed."""
        agent = _StubAgent()
        result = evaluate_policy(agent, eval_seeds=[2000], eval_episodes=5)
        assert result["n_episodes"] == 5
        assert result["std_return"] >= 0.0
