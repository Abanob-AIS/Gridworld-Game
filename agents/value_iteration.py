"""
value_iteration.py — Value Iteration agent for the Smart Treasure Hunter.

Solves the infinite-horizon discounted MDP using the Bellman optimality equation.
Goal states have V = 0 (true terminal, no bootstrapping).
Tie-breaking: lowest action index (cfg.GREEDY_TIEBREAK).

Design doc references: §3.1 (algorithm), §4.2 (interface).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
from agents.base_agent import BaseAgent
from environment.game_env import TreasureHunterEnv
from environment.grid_map import NUM_STATES


class ValueIterationAgent(BaseAgent):
    """Tabular Value Iteration agent.

    Parameters
    ----------
    env : TreasureHunterEnv
        Environment instance (used only to call get_transition_model,
        get_num_states, get_num_actions).
    gamma : float
        Discount factor.
    theta : float
        Convergence threshold — stop when max |ΔV| < theta.
    tie_tol : float
        Values within this tolerance of the max are considered tied.
    """

    def __init__(
        self,
        env: TreasureHunterEnv,
        gamma: float = cfg.VI_GAMMA,
        theta: float = cfg.VI_THETA,
        tie_tol: float = cfg.VI_TIE_TOL,
    ) -> None:
        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.tie_tol = tie_tol

        self.n_states = env.get_num_states()
        self.n_actions = env.get_num_actions()

        # Value table and policy
        self.V = np.zeros(self.n_states, dtype=np.float64)
        self.policy = np.zeros(self.n_states, dtype=np.int32)

        # Diagnostics
        self.delta_history: list[float] = []
        self.iterations: int = 0
        self.wall_time: float = 0.0

    def solve(self) -> None:
        """Run Value Iteration until convergence.

        Populates self.V, self.policy, self.delta_history, self.iterations,
        self.wall_time.
        """
        P = self.env.get_transition_model()
        V = self.V
        gamma = self.gamma
        n_actions = self.n_actions

        t0 = time.perf_counter()
        iteration = 0

        while True:
            delta = 0.0
            for s in P:
                # Compute Q(s, a) for each action
                q_values = np.empty(n_actions, dtype=np.float64)
                for a in range(n_actions):
                    q_sa = 0.0
                    for ns, prob, rew in P[s][a]:
                        q_sa += prob * (rew + gamma * V[ns])
                    q_values[a] = q_sa

                best_val = np.max(q_values)
                delta = max(delta, abs(best_val - V[s]))
                V[s] = best_val

            iteration += 1
            self.delta_history.append(delta)

            if delta < self.theta:
                break

        # Extract greedy policy with tie-breaking (lowest action index)
        for s in P:
            q_values = np.empty(n_actions, dtype=np.float64)
            for a in range(n_actions):
                q_sa = 0.0
                for ns, prob, rew in P[s][a]:
                    q_sa += prob * (rew + gamma * V[ns])
                q_values[a] = q_sa

            max_q = np.max(q_values)
            # Tie: all actions within tie_tol of max → pick lowest index
            tied = np.where(q_values >= max_q - self.tie_tol)[0]
            self.policy[s] = int(tied[0])

        self.iterations = iteration
        self.wall_time = time.perf_counter() - t0

    # ── BaseAgent interface ─────────────────────────────────

    def select_action(self, state: int, greedy: bool = False) -> int:
        """Return the greedy action from the computed policy.

        VI is always greedy (the `greedy` parameter is ignored).
        """
        return int(self.policy[state])

    def get_policy(self) -> np.ndarray:
        """Return the full policy array (state → action)."""
        return self.policy.copy()

    def save(self, path: Path) -> None:
        """Save V, policy, and diagnostics to *path* (.npz)."""
        path = Path(path)
        np.savez(
            path,
            V=self.V,
            policy=self.policy,
            delta_history=np.array(self.delta_history),
            iterations=self.iterations,
            wall_time=self.wall_time,
            gamma=self.gamma,
            theta=self.theta,
        )

    def load(self, path: Path) -> None:
        """Load V and policy from *path* (.npz)."""
        path = Path(path)
        data = np.load(path)
        self.V = data["V"]
        self.policy = data["policy"]
        self.delta_history = data["delta_history"].tolist()
        self.iterations = int(data["iterations"])
        self.wall_time = float(data["wall_time"])

    # ── Sanity check helper ─────────────────────────────────

    def run_sanity_check(
        self,
        env: TreasureHunterEnv,
    ) -> dict[str, Any]:
        """Execute the learned policy greedily on a deterministic env.

        Returns a dict with: total_return, path, treasures_collected,
        traps_hit, steps, goal_reached.
        """
        s = env.reset()
        total_return = 0.0
        path: list[tuple[int, int]] = []
        treasures: list[int] = []
        traps_hit = 0

        (r, c), tmask = env.index_to_state(s)
        path.append((r, c))

        for _ in range(cfg.MAX_STEPS):
            a = self.select_action(s)
            s, reward, done, info = env.step(a)
            total_return += reward
            (r, c), tmask = env.index_to_state(s)
            path.append((r, c))

            if reward == cfg.REWARD_TREASURE:
                treasures.append(len(path) - 1)  # step index
            if reward == cfg.REWARD_TRAP:
                traps_hit += 1

            if done:
                break

        return {
            "total_return": total_return,
            "path": path,
            "treasures_collected": len(treasures),
            "treasure_steps": treasures,
            "traps_hit": traps_hit,
            "steps": len(path) - 1,
            "goal_reached": info.get("goal_reached", False),
        }
