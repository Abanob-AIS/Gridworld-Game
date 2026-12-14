"""
q_learning.py — Tabular Q-Learning agent for the Smart Treasure Hunter.

Off-policy, model-free TD learning with ε-greedy exploration.
Terminal handling (design doc §3.2):
  - goal_reached → target = r (no bootstrap, true terminal)
  - truncated    → target = r + γ max_a' Q(s',a') (bootstrap, step limit not in state)

Exploration: ε-greedy with per-episode multiplicative decay.
Tie-breaking: lowest action index (cfg.GREEDY_TIEBREAK).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
from agents.base_agent import BaseAgent
from environment.game_env import TreasureHunterEnv
from environment.grid_map import NUM_STATES


class QLearningAgent(BaseAgent):
    """Tabular Q-Learning agent.

    Parameters
    ----------
    n_states : int
        Number of states in the environment.
    n_actions : int
        Number of actions.
    alpha : float
        Learning rate.
    gamma : float
        Discount factor.
    epsilon_start : float
        Initial exploration rate.
    epsilon_min : float
        Minimum exploration rate.
    epsilon_decay : float
        Per-episode multiplicative decay factor.
    seed : int | None
        Seed for the agent's RNG (ε-greedy randomness).
    """

    def __init__(
        self,
        n_states: int = NUM_STATES,
        n_actions: int = cfg.NUM_ACTIONS,
        alpha: float = cfg.QL_ALPHA,
        gamma: float = cfg.QL_GAMMA,
        epsilon_start: float = cfg.QL_EPSILON_START,
        epsilon_min: float = cfg.QL_EPSILON_MIN,
        epsilon_decay: float = cfg.QL_EPSILON_DECAY,
        seed: int | None = None,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self._rng = np.random.default_rng(seed)

        # Q-table initialized to 0
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)

        # Training logs
        self.episode_returns: list[float] = []
        self.episode_lengths: list[int] = []
        self.episode_treasures: list[int] = []
        self.episode_epsilons: list[float] = []
        self.cumulative_steps: list[int] = []
        self.wall_time: float = 0.0
        self._total_steps: int = 0

    # ── training ────────────────────────────────────────────

    def train(
        self,
        env: TreasureHunterEnv,
        num_episodes: int = cfg.QL_NUM_EPISODES,
    ) -> None:
        """Train the agent for *num_episodes* episodes.

        Logs per-episode: return, length, treasures collected, epsilon,
        cumulative env steps.
        """
        t0 = time.perf_counter()

        for ep in range(num_episodes):
            s = env.reset()
            ep_return = 0.0
            ep_length = 0
            ep_treasures = 0

            done = False
            while not done:
                a = self.select_action(s, greedy=False)
                s_next, reward, done, info = env.step(a)
                ep_return += reward
                ep_length += 1
                self._total_steps += 1

                if reward == cfg.REWARD_TREASURE:
                    ep_treasures += 1

                # Q-Learning update
                if info["goal_reached"]:
                    # True terminal: target = r (no bootstrap)
                    target = reward
                elif info["truncated"]:
                    # Truncation: bootstrap (step limit not part of state)
                    target = reward + self.gamma * np.max(self.Q[s_next])
                elif done:
                    # Shouldn't happen in this env, but handle generically
                    target = reward
                else:
                    # Normal transition
                    target = reward + self.gamma * np.max(self.Q[s_next])

                self.Q[s, a] += self.alpha * (target - self.Q[s, a])
                s = s_next

            # Per-episode epsilon decay
            self.epsilon = max(
                self.epsilon_min,
                self.epsilon * self.epsilon_decay,
            )

            # Log
            self.episode_returns.append(ep_return)
            self.episode_lengths.append(ep_length)
            self.episode_treasures.append(ep_treasures)
            self.episode_epsilons.append(self.epsilon)
            self.cumulative_steps.append(self._total_steps)

        self.wall_time += time.perf_counter() - t0

    # ── BaseAgent interface ─────────────────────────────────

    def select_action(self, state: int, greedy: bool = False) -> int:
        """ε-greedy action selection.

        greedy=True → always pick best action (for evaluation).
        """
        if not greedy and self._rng.random() < self.epsilon:
            return int(self._rng.integers(0, self.n_actions))

        # Greedy: tie-break with lowest action index
        q_vals = self.Q[state]
        max_q = np.max(q_vals)
        tied = np.where(q_vals >= max_q - cfg.VI_TIE_TOL)[0]
        return int(tied[0])

    def get_policy(self) -> np.ndarray:
        """Return greedy policy (state → action) from Q-table."""
        policy = np.zeros(self.n_states, dtype=np.int32)
        for s in range(self.n_states):
            q_vals = self.Q[s]
            max_q = np.max(q_vals)
            tied = np.where(q_vals >= max_q - cfg.VI_TIE_TOL)[0]
            policy[s] = int(tied[0])
        return policy

    def save(self, path: Path) -> None:
        """Save Q-table and training logs."""
        path = Path(path)
        np.savez(
            path,
            Q=self.Q,
            episode_returns=np.array(self.episode_returns),
            episode_lengths=np.array(self.episode_lengths),
            episode_treasures=np.array(self.episode_treasures),
            episode_epsilons=np.array(self.episode_epsilons),
            cumulative_steps=np.array(self.cumulative_steps),
            wall_time=self.wall_time,
            alpha=self.alpha,
            gamma=self.gamma,
            epsilon_start=self.epsilon_start,
            epsilon_min=self.epsilon_min,
            epsilon_decay=self.epsilon_decay,
        )

    def load(self, path: Path) -> None:
        """Load Q-table from file."""
        path = Path(path)
        data = np.load(path)
        self.Q = data["Q"]
        if "episode_returns" in data:
            self.episode_returns = data["episode_returns"].tolist()
        if "episode_lengths" in data:
            self.episode_lengths = data["episode_lengths"].tolist()
        if "wall_time" in data:
            self.wall_time = float(data["wall_time"])
