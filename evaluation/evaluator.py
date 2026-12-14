"""
evaluator.py — Unified evaluation loop for all agents.

Each trained policy is evaluated on EVAL_SEEDS × EVAL_EPISODES episodes.
Greedy action selection (deterministic evaluation).
"""
from __future__ import annotations

from typing import Any

import numpy as np

import config as cfg
from agents.value_iteration import ValueIterationAgent
from agents.q_learning import QLearningAgent
from agents.reinforce_agent import ReinforceAgent
from environment.game_env import TreasureHunterEnv


def evaluate_policy(
    agent: Any,
    slip_prob: float = cfg.SLIP_PROB,
    eval_seeds: list[int] | None = None,
    eval_episodes: int = cfg.EVAL_EPISODES,
    max_steps: int = cfg.MAX_STEPS,
) -> dict[str, Any]:
    """Evaluate an agent's greedy policy.

    Parameters
    ----------
    agent : VI / QL / REINFORCE agent
    slip_prob : float
    eval_seeds : list of environment seeds for evaluation
    eval_episodes : int, episodes per seed

    Returns
    -------
    result : dict with returns, lengths, treasures, success_rate, etc.
    """
    if eval_seeds is None:
        eval_seeds = cfg.EVAL_SEEDS

    is_reinforce = isinstance(agent, ReinforceAgent)
    all_returns: list[float] = []
    all_lengths: list[int] = []
    all_treasures: list[int] = []
    all_goal_reached: list[bool] = []
    all_traps: list[int] = []
    per_seed_returns: dict[int, list[float]] = {}

    for seed in eval_seeds:
        seed_returns: list[float] = []
        for ep in range(eval_episodes):
            env = TreasureHunterEnv(
                slip_prob=slip_prob,
                max_steps=max_steps,
                seed=seed * 10000 + ep,  # unique env seed per episode
            )
            s = env.reset()
            ep_return = 0.0
            ep_length = 0
            ep_treasures = 0
            ep_traps = 0
            done = False

            while not done:
                if is_reinforce:
                    a = agent.select_action(s, greedy=True, env=env)
                else:
                    a = agent.select_action(s, greedy=True)
                s, r, done, info = env.step(a)
                ep_return += r
                ep_length += 1
                if r == cfg.REWARD_TREASURE:
                    ep_treasures += 1
                if r == cfg.REWARD_TRAP:
                    ep_traps += 1

            all_returns.append(ep_return)
            all_lengths.append(ep_length)
            all_treasures.append(ep_treasures)
            all_goal_reached.append(info.get("goal_reached", False))
            all_traps.append(ep_traps)
            seed_returns.append(ep_return)

        per_seed_returns[seed] = seed_returns

    returns_arr = np.array(all_returns)
    per_seed_means = {s: float(np.mean(r)) for s, r in per_seed_returns.items()}

    return {
        "mean_return": float(np.mean(returns_arr)),
        "std_return": float(np.std(returns_arr)),
        "mean_length": float(np.mean(all_lengths)),
        "mean_treasures": float(np.mean(all_treasures)),
        "success_rate": float(np.mean(all_goal_reached)),
        "mean_traps": float(np.mean(all_traps)),
        "timeout_fraction": float(1.0 - np.mean(all_goal_reached)),
        "per_seed_means": per_seed_means,
        "n_episodes": len(all_returns),
        "per_episode_std": float(np.std(returns_arr)),
    }
