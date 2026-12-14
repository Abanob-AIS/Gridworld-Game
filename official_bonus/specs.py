"""specs.py — The three official single-factor variants and their verification.

The official bonus uses exactly three held-out conditions, each changing one
design factor of the original environment:

    V1  starting-state distribution      start (0,0) -> 8 south-west cells
    V2  transition dynamics              SLIP_PROB 0.10 -> 0.30
    V3b treasure reward                  treasure +20 -> +5, nothing else

``variant3_reward`` (V3) changes three reward values at once.  It stays in the
repository as an *exploratory* experiment and is not part of the official set.
"""
from __future__ import annotations

from typing import Any

import numpy as np

import config as cfg
from bonus.variants import (
    CONDITIONS,
    ORIGINAL,
    VARIANT_1_START,
    VARIANT_2_TRANSITION,
    VARIANT_3B_TREASURE_ONLY,
    VariantSpec,
    make_env,
)
from environment.grid_map import MAP_INFO

OFFICIAL_VARIANTS: tuple[str, ...] = (
    "variant1_start",
    "variant2_transition",
    "variant3b_treasure_only",
)
OFFICIAL_CONDITIONS: tuple[str, ...] = ("original", *OFFICIAL_VARIANTS)
EXPLORATORY_CONDITIONS: tuple[str, ...] = ("variant3_reward",)

#: The configuration fields each official variant is allowed to change.
ALLOWED_CHANGES: dict[str, tuple[str, ...]] = {
    "variant1_start": ("start_positions",),
    "variant2_transition": ("slip_prob",),
    "variant3b_treasure_only": ("rewards.treasure",),
}


def spec(key: str) -> VariantSpec:
    """Return the registered specification for *key*."""
    return CONDITIONS[key]


def transition_summary(env: Any) -> dict[str, Any]:
    """Deterministic, comparable summary of an environment's MDP.

    Returns the reachable next states, the transition probabilities and the
    transition rewards as flat arrays, in a fixed order.
    """
    model = env.get_transition_model()
    next_states: list[int] = []
    probs: list[float] = []
    rewards: list[float] = []
    # Terminal (goal) states are not part of the model.
    for state in sorted(model):
        for action in range(env.get_num_actions()):
            for ns, p, r in model[state][action]:
                next_states.append(int(ns))
                probs.append(float(p))
                rewards.append(float(r))
    return {
        "next_states": np.asarray(next_states, dtype=np.int64),
        "probs": np.asarray(probs, dtype=np.float64),
        "rewards": np.asarray(rewards, dtype=np.float64),
    }


def _config_changes(original: VariantSpec, variant: VariantSpec) -> list[str]:
    """Configuration fields that differ between two specs, as dotted names."""
    changed: list[str] = []
    if tuple(original.start_positions) != tuple(variant.start_positions):
        changed.append("start_positions")
    if float(original.slip_prob) != float(variant.slip_prob):
        changed.append("slip_prob")
    for name in sorted(set(original.rewards) | set(variant.rewards)):
        if float(original.rewards.get(name, float("nan"))) != float(
            variant.rewards.get(name, float("nan"))
        ):
            changed.append(f"rewards.{name}")
    if int(original.to_dict()["max_steps"]) != int(variant.to_dict()["max_steps"]):
        changed.append("max_steps")
    return changed


def verify_single_factor() -> dict[str, Any]:
    """Verify the official variants programmatically.

    Configuration level: exactly the allowed fields differ.
    Environment level: unrelated MDP components are identical, and the allowed
    component really differs.  Raises ``AssertionError`` on any violation.
    """
    original_env = make_env(ORIGINAL, seed=11)
    baseline = transition_summary(original_env)
    grid_before = np.array(MAP_INFO.grid, copy=True)

    report: dict[str, Any] = {
        "original": {
            "slip_prob": float(ORIGINAL.slip_prob),
            "start_positions": [list(p) for p in ORIGINAL.start_positions],
            "rewards": dict(ORIGINAL.rewards),
            "max_steps": cfg.MAX_STEPS,
        },
        "variants": {},
    }

    for key in OFFICIAL_VARIANTS:
        variant = spec(key)
        allowed = set(ALLOWED_CHANGES[key])
        changed = set(_config_changes(ORIGINAL, variant))
        assert changed == allowed, (
            f"{key}: expected exactly {sorted(allowed)} to change, got {sorted(changed)}"
        )

        env = make_env(variant, seed=11)
        assert env.get_num_states() == original_env.get_num_states()
        assert env.get_num_actions() == original_env.get_num_actions()
        summary = transition_summary(env)

        assert np.array_equal(grid_before, MAP_INFO.grid), f"{key}: the grid map changed"

        entry: dict[str, Any] = {
            "allowed_change": sorted(allowed),
            "changed_fields": sorted(changed),
            "factor": variant.factor,
            "n_start_positions": len(variant.start_positions),
        }

        if key == "variant1_start":
            # Start distribution only: the whole MDP is identical.
            assert set(variant.start_positions) == set(VARIANT_1_START.start_positions)
            assert float(env.slip_prob) == float(cfg.SLIP_PROB)
            assert env.get_rewards() == original_env.get_rewards()
            assert np.array_equal(summary["next_states"], baseline["next_states"])
            assert np.allclose(summary["probs"], baseline["probs"], atol=0, rtol=0)
            assert np.array_equal(summary["rewards"], baseline["rewards"])
            entry["mdp_identical_to_original"] = True
            entry["start_positions"] = [list(p) for p in variant.start_positions]

        elif key == "variant2_transition":
            assert tuple(variant.start_positions) == tuple(ORIGINAL.start_positions)
            assert float(env.slip_prob) == 0.30
            assert env.get_rewards() == original_env.get_rewards()
            assert np.array_equal(summary["next_states"], baseline["next_states"])
            assert np.array_equal(summary["rewards"], baseline["rewards"])
            assert not np.allclose(summary["probs"], baseline["probs"])
            intended = 1.0 - 0.30 + 0.30 / 4
            # Interior cell: the intended outcome is not merged with a slip.
            model = env.get_transition_model()
            s = env.state_to_index(2, 2, 0)
            outcomes = sorted((p for _, p, _ in model[s][cfg.ACTION_DOWN]), reverse=True)
            assert abs(outcomes[0] - intended) < 1e-12, outcomes
            assert all(abs(p - 0.30 / 4) < 1e-12 for p in outcomes[1:]), outcomes
            entry["intended_action_probability"] = round(outcomes[0], 6)
            entry["slip_outcome_probability_each"] = round(outcomes[1], 6)

        elif key == "variant3b_treasure_only":
            assert tuple(variant.start_positions) == tuple(ORIGINAL.start_positions)
            assert float(env.slip_prob) == float(cfg.SLIP_PROB)
            assert env.get_rewards() == {
                "goal": cfg.REWARD_GOAL,
                "treasure": 5.0,
                "trap": cfg.REWARD_TRAP,
                "step": cfg.REWARD_STEP,
            }
            assert np.array_equal(summary["next_states"], baseline["next_states"])
            assert np.allclose(summary["probs"], baseline["probs"], atol=0, rtol=0)
            # Only transitions that pay the treasure reward may differ.
            diff = summary["rewards"] != baseline["rewards"]
            assert diff.any()
            old_values = set(np.unique(baseline["rewards"][diff]).tolist())
            assert old_values == {float(cfg.REWARD_TREASURE)}, old_values
            new_values = set(np.unique(summary["rewards"][diff]).tolist())
            assert new_values == {5.0}, new_values
            entry["n_changed_transition_rewards"] = int(diff.sum())

        report["variants"][key] = entry

    return report


def verify_original_environment() -> dict[str, Any]:
    """Verify that the training condition matches ``config.py`` exactly."""
    env = make_env(ORIGINAL, seed=0)
    assert float(env.slip_prob) == float(cfg.SLIP_PROB)
    assert env.get_rewards() == {
        "goal": cfg.REWARD_GOAL,
        "treasure": cfg.REWARD_TREASURE,
        "trap": cfg.REWARD_TRAP,
        "step": cfg.REWARD_STEP,
    }
    assert tuple(env.get_start_positions()) == (MAP_INFO.start_pos,)
    assert MAP_INFO.start_pos == (0, 0)
    assert cfg.MAX_STEPS == 200
    return {
        "slip_prob": float(env.slip_prob),
        "rewards": dict(env.get_rewards()),
        "start_positions": [list(p) for p in env.get_start_positions()],
        "max_steps": cfg.MAX_STEPS,
        "num_states": int(env.get_num_states()),
        "num_actions": int(env.get_num_actions()),
    }
