"""evaluate.py — Frozen-policy evaluation on the *original* environment.

Protocol (the project's established convention, see ``official_bonus/evaluate.py``):

  * 5 evaluation seed blocks × 100 episodes = 500 episodes per frozen policy
  * environment seed rule ``block * 10000 + episode``
  * greedy action from the frozen table, 200-step limit
  * success = the goal cell is reached within the limit

The policy is a lookup table.  Nothing is updated, planned or optimised here:
the table is copied, hashed before and after, and the hash must not change.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

import config as cfg
from environment.game_env import TreasureHunterEnv
from estimated_model_vi.plan import policy_digest


def rollout_policy(
    policy: np.ndarray,
    eval_seeds: Iterable[int] | None = None,
    episodes_per_seed: int = cfg.EVAL_EPISODES,
    max_steps: int = cfg.MAX_STEPS,
    slip_prob: float = cfg.SLIP_PROB,
) -> dict[str, Any]:
    """Evaluate one frozen EM-VI policy on the original environment."""
    eval_seeds = list(cfg.EVAL_SEEDS if eval_seeds is None else eval_seeds)
    frozen = np.array(policy, dtype=np.int32, copy=True)
    digest_before = policy_digest(frozen)

    returns: list[float] = []
    successes: list[bool] = []
    steps_list: list[int] = []
    timeouts: list[bool] = []
    treasures: list[int] = []
    traps: list[int] = []
    per_block: dict[str, list[float]] = {}
    env_steps = 0

    for block in eval_seeds:
        block_returns: list[float] = []
        for episode in range(episodes_per_seed):
            env = TreasureHunterEnv(
                slip_prob=slip_prob,
                max_steps=max_steps,
                seed=block * 10000 + episode,
            )
            state = int(env.reset())
            episode_return = 0.0
            episode_steps = 0
            episode_treasures = 0
            episode_traps = 0
            done = False
            info: dict[str, Any] = {"goal_reached": False, "truncated": False}

            while not done:
                action = int(frozen[state])
                state, reward, done, info = env.step(action)
                episode_return += float(reward)
                episode_steps += 1
                episode_treasures += int(bool(info.get("treasure_collected")))
                episode_traps += int(bool(info.get("trap_hit")))

            env_steps += episode_steps
            returns.append(episode_return)
            successes.append(bool(info.get("goal_reached")))
            steps_list.append(episode_steps)
            timeouts.append(not bool(info.get("goal_reached")))
            treasures.append(episode_treasures)
            traps.append(episode_traps)
            block_returns.append(episode_return)

        per_block[str(block)] = [float(x) for x in block_returns]

    digest_after = policy_digest(frozen)
    if digest_after != digest_before:
        raise RuntimeError("the EM-VI policy changed during evaluation")

    returns_arr = np.asarray(returns, dtype=np.float64)
    success_arr = np.asarray(successes, dtype=float)
    steps_arr = np.asarray(steps_list, dtype=float)

    return {
        "n_episodes": int(returns_arr.size),
        "eval_seeds": eval_seeds,
        "episodes_per_seed": int(episodes_per_seed),
        "episode_limit": int(max_steps),
        "success_definition": "goal cell reached within max_steps",
        "mean_return": float(returns_arr.mean()),
        "sd_return_episodes": float(returns_arr.std(ddof=1)),
        "success_rate": float(success_arr.mean()),
        "successes": int(success_arr.sum()),
        "timeout_fraction": float(np.mean(timeouts)),
        "mean_length": float(steps_arr.mean()),
        "mean_treasures": float(np.mean(treasures)),
        "mean_traps": float(np.mean(traps)),
        "per_block_return": {k: float(np.mean(v)) for k, v in per_block.items()},
        "environment_steps": int(env_steps),
        "policy_digest_before": digest_before,
        "policy_digest_after": digest_after,
        "policy_unchanged": digest_after == digest_before,
    }


def wilson_interval(successes: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson score interval for a success proportion."""
    if n == 0:
        return [0.0, 0.0]
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]
