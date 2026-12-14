"""vi_seeded.py — Seeded Value Iteration planning runs.

The canonical planner in ``agents/value_iteration.py`` is deterministic and is
kept unchanged.  This module adds a *planning* variant that is still Value
Iteration on the original model, but with two seed-controlled choices:

* the initial value table V_0 (uniform in [-init_scale, +init_scale)), and
* the tie-breaking rule when several actions have the same maximal Q value.

Both choices affect only the planning path, never the model.  Rewards,
transitions, gamma, theta and the state/action interface are the original ones.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

import config as cfg
from agents.value_iteration import ValueIterationAgent
from environment.game_env import TreasureHunterEnv


class SeededValueIterationAgent(ValueIterationAgent):
    """Value Iteration with a seeded initial V and seeded tie-breaking.

    Parameters
    ----------
    env : TreasureHunterEnv
        Environment used only for its transition/reward model.
    seed : int
        Planning seed.  Fixes the initial value table and every tie-break.
    init_method : str
        ``"uniform"`` (default) or ``"zeros"`` (the canonical initialisation).
    init_scale : float
        Half-width of the uniform initial value table.
    gamma, theta, tie_tol : float
        Same meaning and defaults as the canonical planner.
    """

    def __init__(
        self,
        env: TreasureHunterEnv,
        seed: int = 0,
        init_method: str = "uniform",
        init_scale: float = 1.0,
        gamma: float = cfg.VI_GAMMA,
        theta: float = cfg.VI_THETA,
        tie_tol: float = cfg.VI_TIE_TOL,
        tie_window: float | None = None,
    ) -> None:
        super().__init__(env, gamma=gamma, theta=theta, tie_tol=tie_tol)
        if init_method not in ("uniform", "zeros"):
            raise ValueError(f"Unknown init_method: {init_method!r}")
        self.seed = int(seed)
        self.init_method = init_method
        self.init_scale = float(init_scale)
        # Two actions are treated as equal when their Q values differ by less
        # than the convergence tolerance: after stopping, V is only known to
        # within theta, so smaller gaps are numerical noise.  The strict
        # tie_tol count is kept separately for transparency.
        self.tie_window = float(max(tie_tol, theta) if tie_window is None else tie_window)
        self.tie_states: int = 0
        self.strict_tie_states: int = 0
        self.initial_value_std: float = 0.0
        self.initial_value_std_nonterminal: float = 0.0
        self.terminal_states: int = 0

    def solve(self) -> None:  # noqa: D401 - mirrors the base class contract
        """Run Value Iteration from a seeded initial table until convergence."""
        P = self.env.get_transition_model()
        rng = np.random.default_rng(self.seed)

        if self.init_method == "uniform":
            self.V = rng.uniform(-self.init_scale, self.init_scale, size=self.n_states)
        else:
            self.V = np.zeros(self.n_states, dtype=np.float64)

        # Goal states are terminal and absent from the transition model.  Their
        # value is fixed at 0 (no bootstrapping), exactly as in the canonical
        # planner, which starts from zeros.
        terminal = np.ones(self.n_states, dtype=bool)
        terminal[list(P)] = False
        self.V[terminal] = 0.0
        self.terminal_states = int(terminal.sum())
        self.initial_value_std = float(np.std(self.V))
        self.initial_value_std_nonterminal = float(np.std(self.V[~terminal])) if (~terminal).any() else 0.0

        V = self.V
        gamma = self.gamma
        n_actions = self.n_actions
        self.delta_history = []

        t0 = time.perf_counter()
        iteration = 0
        while True:
            delta = 0.0
            for s in P:
                q_values = np.empty(n_actions, dtype=np.float64)
                for a in range(n_actions):
                    q_sa = 0.0
                    for ns, prob, rew in P[s][a]:
                        q_sa += prob * (rew + gamma * V[ns])
                    q_values[a] = q_sa
                best_val = float(np.max(q_values))
                delta = max(delta, abs(best_val - V[s]))
                V[s] = best_val
            iteration += 1
            self.delta_history.append(delta)
            if delta < self.theta:
                break

        # Greedy extraction.  Equal-valued actions are broken by the seeded RNG;
        # the draw order is the ascending state order, so a seed fixes the policy.
        tie_states = 0
        strict_ties = 0
        for s in sorted(P):
            q_values = np.empty(n_actions, dtype=np.float64)
            for a in range(n_actions):
                q_sa = 0.0
                for ns, prob, rew in P[s][a]:
                    q_sa += prob * (rew + gamma * V[ns])
                q_values[a] = q_sa
            max_q = float(np.max(q_values))
            if np.count_nonzero(q_values >= max_q - self.tie_tol) > 1:
                strict_ties += 1
            tied = np.flatnonzero(q_values >= max_q - self.tie_window)
            if tied.size > 1:
                tie_states += 1
                self.policy[s] = int(tied[rng.integers(0, tied.size)])
            else:
                self.policy[s] = int(tied[0])

        self.tie_states = tie_states
        self.strict_tie_states = strict_ties
        self.iterations = iteration
        self.wall_time = time.perf_counter() - t0

    def planning_record(self) -> dict[str, Any]:
        """Metadata for one planning run (saved next to the checkpoint)."""
        return {
            "seed": self.seed,
            "init_method": self.init_method,
            "init_scale": self.init_scale,
            "initial_value_std": round(self.initial_value_std, 6),
            "initial_value_std_nonterminal": round(self.initial_value_std_nonterminal, 6),
            "terminal_states_zeroed": self.terminal_states,
            "iterations": self.iterations,
            "final_bellman_residual": float(self.delta_history[-1]),
            "theta": self.theta,
            "gamma": self.gamma,
            "tie_tol": self.tie_tol,
            "tie_window": self.tie_window,
            "states_with_tied_actions": self.tie_states,
            "states_with_exact_ties": self.strict_tie_states,
            "planning_wall_time_s": round(self.wall_time, 4),
        }

    def save(self, path) -> None:  # type: ignore[override]
        """Save V, policy, diagnostics and the planning seed to *path* (.npz)."""
        from pathlib import Path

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
            seed=self.seed,
            init_method=self.init_method,
            init_scale=self.init_scale,
            tie_states=self.tie_states,
            strict_tie_states=self.strict_tie_states,
            tie_window=self.tie_window,
            terminal_states=self.terminal_states,
            initial_value_std_nonterminal=self.initial_value_std_nonterminal,
        )

    def load(self, path) -> None:  # type: ignore[override]
        """Load a seeded-planning checkpoint (extra keys are optional)."""
        from pathlib import Path

        data = np.load(Path(path))
        self.V = data["V"]
        self.policy = data["policy"]
        self.delta_history = data["delta_history"].tolist()
        self.iterations = int(data["iterations"])
        self.wall_time = float(data["wall_time"])
        if "seed" in data:
            self.seed = int(data["seed"])
        if "init_method" in data:
            self.init_method = str(data["init_method"])
        if "tie_states" in data:
            self.tie_states = int(data["tie_states"])
        if "strict_tie_states" in data:
            self.strict_tie_states = int(data["strict_tie_states"])
        if "tie_window" in data:
            self.tie_window = float(data["tie_window"])
        if "terminal_states" in data:
            self.terminal_states = int(data["terminal_states"])
        if "initial_value_std_nonterminal" in data:
            self.initial_value_std_nonterminal = float(data["initial_value_std_nonterminal"])
