"""
trainer.py — Unified training loop for all agents.

Handles: seed management, logging, timing, checkpoint saving.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
from agents.value_iteration import ValueIterationAgent
from agents.q_learning import QLearningAgent
from agents.reinforce_agent import ReinforceAgent
from environment.game_env import TreasureHunterEnv


def train_vi(
    slip_prob: float = cfg.SLIP_PROB,
    gamma: float = cfg.VI_GAMMA,
    theta: float = cfg.VI_THETA,
    save_dir: str | Path = "experiments/checkpoints",
    label: str = "vi_stochastic",
) -> dict[str, Any]:
    """Train Value Iteration and save results.

    Returns a summary dict.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    env = TreasureHunterEnv(slip_prob=slip_prob, seed=0)
    agent = ValueIterationAgent(env, gamma=gamma, theta=theta)
    agent.solve()

    # Save checkpoint
    agent.save(save_dir / f"{label}.npz")

    return {
        "method": "ValueIteration",
        "label": label,
        "slip_prob": slip_prob,
        "gamma": gamma,
        "theta": theta,
        "iterations": agent.iterations,
        "wall_time_s": round(agent.wall_time, 4),
        "final_delta": agent.delta_history[-1],
    }


def train_ql(
    seed: int,
    slip_prob: float = cfg.SLIP_PROB,
    alpha: float = cfg.QL_ALPHA,
    gamma: float = cfg.QL_GAMMA,
    epsilon_start: float = cfg.QL_EPSILON_START,
    epsilon_min: float = cfg.QL_EPSILON_MIN,
    epsilon_decay: float = cfg.QL_EPSILON_DECAY,
    num_episodes: int = cfg.QL_NUM_EPISODES,
    save_dir: str | Path = "experiments/checkpoints",
    label: str | None = None,
) -> dict[str, Any]:
    """Train Q-Learning with a given seed and save results."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if label is None:
        label = f"ql_seed{seed}"

    env = TreasureHunterEnv(slip_prob=slip_prob, seed=seed)
    agent = QLearningAgent(
        alpha=alpha, gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        seed=seed,
    )

    t0 = time.perf_counter()
    agent.train(env, num_episodes=num_episodes)
    wall_time = time.perf_counter() - t0

    agent.save(save_dir / f"{label}.npz")

    return {
        "method": "QLearning",
        "label": label,
        "seed": seed,
        "slip_prob": slip_prob,
        "alpha": alpha,
        "gamma": gamma,
        "epsilon_decay": epsilon_decay,
        "num_episodes": num_episodes,
        "wall_time_s": round(wall_time, 4),
        "final_epsilon": agent.epsilon,
        "mean_return_last100": float(np.mean(agent.episode_returns[-100:])),
        "total_env_steps": agent._total_steps,
    }


def train_reinforce(
    seed: int,
    slip_prob: float = cfg.SLIP_PROB,
    encoding: str = cfg.RF_STATE_ENCODING,
    input_dim: int = cfg.RF_INPUT_DIM_ONEHOT,
    hidden_size: int = cfg.RF_HIDDEN_SIZE,
    lr: float = cfg.RF_LR,
    gamma: float = cfg.RF_GAMMA,
    entropy_beta: float = cfg.RF_ENTROPY_BETA,
    batch_episodes: int = cfg.RF_BATCH_EPISODES,
    num_episodes: int = cfg.RF_NUM_EPISODES,
    save_dir: str | Path = "experiments/checkpoints",
    label: str | None = None,
) -> dict[str, Any]:
    """Train REINFORCE with a given seed and save results."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if label is None:
        label = f"rf_seed{seed}"

    env = TreasureHunterEnv(slip_prob=slip_prob, seed=seed)
    agent = ReinforceAgent(
        input_dim=input_dim,
        encoding=encoding,
        hidden_size=hidden_size,
        lr=lr,
        gamma=gamma,
        entropy_beta=entropy_beta,
        batch_episodes=batch_episodes,
        seed=seed,
    )

    t0 = time.perf_counter()
    agent.train(env, num_episodes=num_episodes)
    wall_time = time.perf_counter() - t0

    agent.save(save_dir / f"{label}")

    return {
        "method": "REINFORCE",
        "label": label,
        "seed": seed,
        "slip_prob": slip_prob,
        "encoding": encoding,
        "lr": lr,
        "gamma": gamma,
        "entropy_beta": entropy_beta,
        "batch_episodes": batch_episodes,
        "num_episodes": num_episodes,
        "wall_time_s": round(wall_time, 4),
        "mean_return_last100": float(np.mean(agent.episode_returns[-100:])),
        "total_env_steps": agent._total_steps,
    }
