"""
actor_critic.py — Tabular one-step Actor-Critic agent.

This is an *extension* (not one of the three baseline algorithms).  The
environment has a finite state space (3,200 states), so a tabular
actor-critic is the mathematically compact choice: no neural network is
needed and the bias--variance comparison with REINFORCE stays clean.

Actor
    A softmax policy over the four actions for every state:
        pi(a|s) = exp(theta[s, a]) / sum_b exp(theta[s, b])
    One-step policy-gradient update with the TD error as the advantage:
        theta[s, a] += alpha_actor * delta * (1[a] - pi(a|s))

Critic
    A state-value table V(s) learned by TD(0):
        V(s) += alpha_critic * delta
    where delta = r + gamma * V(s') - V(s).

Terminal handling matches Q-Learning: a reached goal is a true terminal
(no bootstrap), a step-limit truncation bootstraps because the step limit is
not part of the state.

The critic is bootstrapped, so unlike REINFORCE the actor updates online
(one step at a time) instead of using Monte-Carlo returns.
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


class TabularActorCritic(BaseAgent):
    """One-step tabular Actor-Critic (softmax actor + state-value critic).

    Parameters
    ----------
    n_states, n_actions : int
        Size of the tabular representation.
    alpha_actor : float
        Actor (policy) learning rate.
    alpha_critic : float
        Critic (value) learning rate.
    gamma : float
        Discount factor.
    seed : int | None
        Seed for action sampling.
    """

    def __init__(
        self,
        n_states: int = NUM_STATES,
        n_actions: int = cfg.NUM_ACTIONS,
        alpha_actor: float = 0.001,
        alpha_critic: float = 0.05,
        gamma: float = cfg.GAMMA,
        seed: int | None = None,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha_actor = alpha_actor
        self.alpha_critic = alpha_critic
        self.gamma = gamma

        self.theta = np.zeros((n_states, n_actions), dtype=np.float64)
        self.V = np.zeros(n_states, dtype=np.float64)
        self._rng = np.random.default_rng(seed)

        # Training logs
        self.episode_returns: list[float] = []
        self.episode_lengths: list[int] = []
        self.episode_treasures: list[int] = []
        self.cumulative_steps: list[int] = []
        self.wall_time: float = 0.0
        self._total_steps: int = 0

    # ── policy ──────────────────────────────────────────────

    def policy_probs(self, state: int) -> np.ndarray:
        """Numerically stable softmax over the actor preferences."""
        logits = self.theta[state]
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        return exp / np.sum(exp)

    def select_action(self, state: int, greedy: bool = False) -> int:
        """Sample from pi(.|s), or take argmax (lowest index on ties)."""
        probs = self.policy_probs(state)
        if greedy:
            return int(np.argmax(probs))
        return int(self._rng.choice(self.n_actions, p=probs))

    def get_policy(self) -> np.ndarray:
        """Greedy action per state (lowest-index tie-break, project rule)."""
        return np.argmax(self.theta, axis=1).astype(np.int32)

    # ── training ────────────────────────────────────────────

    def train(
        self,
        env: TreasureHunterEnv,
        num_episodes: int = cfg.TRAIN_EPISODES,
    ) -> None:
        """Train online for *num_episodes* episodes (one update per step)."""
        t0 = time.perf_counter()

        for _ in range(num_episodes):
            s = env.reset()
            ep_return = 0.0
            ep_length = 0
            ep_treasures = 0
            done = False

            while not done:
                probs = self.policy_probs(s)
                a = int(self._rng.choice(self.n_actions, p=probs))

                s_next, reward, done, info = env.step(a)
                self._total_steps += 1
                ep_return += reward
                ep_length += 1
                if info.get("treasure_collected"):
                    ep_treasures += 1

                # TD error (advantage estimate)
                if info.get("goal_reached"):
                    bootstrap = 0.0          # true terminal
                else:
                    bootstrap = self.gamma * self.V[s_next]

                delta = reward + bootstrap - self.V[s]

                # Critic update
                self.V[s] += self.alpha_critic * delta

                # Actor update: grad log pi(a|s) = e_a - pi(.|s)
                grad = -probs
                grad[a] += 1.0
                self.theta[s] += self.alpha_actor * delta * grad

                s = s_next

            self.episode_returns.append(ep_return)
            self.episode_lengths.append(ep_length)
            self.episode_treasures.append(ep_treasures)
            self.cumulative_steps.append(self._total_steps)

        self.wall_time += time.perf_counter() - t0

    # ── persistence ─────────────────────────────────────────

    def save(self, path: Path) -> None:
        path = Path(path)
        np.savez(
            path,
            theta=self.theta,
            V=self.V,
            episode_returns=np.array(self.episode_returns),
            episode_lengths=np.array(self.episode_lengths),
            episode_treasures=np.array(self.episode_treasures),
            cumulative_steps=np.array(self.cumulative_steps),
            wall_time=self.wall_time,
            alpha_actor=self.alpha_actor,
            alpha_critic=self.alpha_critic,
            gamma=self.gamma,
        )

    def load(self, path: Path) -> None:
        path = Path(path)
        data = np.load(path)
        self.theta = data["theta"]
        self.V = data["V"]
        if "episode_returns" in data:
            self.episode_returns = data["episode_returns"].tolist()
        if "episode_lengths" in data:
            self.episode_lengths = data["episode_lengths"].tolist()
        if "wall_time" in data:
            self.wall_time = float(data["wall_time"])
