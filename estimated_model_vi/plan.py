"""plan.py — Value Iteration on an *estimated* model (EM-VI).

The planner is a separate implementation.  ``plan`` takes an
:class:`~estimated_model_vi.model.EstimatedMDP` and nothing else: no
environment, no transition model, no reward function.  The official
``agents/value_iteration.py`` is imported nowhere and is not modified.

Protocol
--------
* Discount ``cfg.VI_GAMMA`` and threshold ``cfg.VI_THETA`` (the official
  values).  The convergence test is the same: stop when
  ``max |V_new - V_old| < theta``.
* Backups are synchronous (Jacobi) over the states that carry an estimate,
  instead of the in-place sweep of the official planner.  Both converge to the
  same fixed point; the incoming value is used for every successor.
* States with no outgoing estimate keep ``V = 0`` and change no other value.
* Maximum-iteration safeguard; the returned record states whether the planner
  converged.
* Greedy extraction with a seeded tie-break (``numpy.default_rng(seed)``, states
  in ascending order), so a seed fixes the policy.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import config as cfg
from estimated_model_vi import MAX_ITERATIONS
from estimated_model_vi.model import EstimatedMDP


@dataclass
class PlanningResult:
    """Outcome of one EM-VI planning run."""

    policy: np.ndarray
    V: np.ndarray
    iterations: int
    converged: bool
    final_delta: float
    wall_time: float
    states_planned: int
    states_without_estimate: int
    states_with_tied_actions: int
    seed: int
    gamma: float
    theta: float
    tie_window: float
    delta_history: list[float] = field(default_factory=list)

    def record(self) -> dict[str, Any]:
        """JSON-serializable planning record."""
        return {
            "iterations": int(self.iterations),
            "converged": bool(self.converged),
            "final_bellman_delta": float(self.final_delta),
            "planning_wall_time_s": round(self.wall_time, 6),
            "states_planned": int(self.states_planned),
            "states_without_estimate": int(self.states_without_estimate),
            "states_with_tied_actions": int(self.states_with_tied_actions),
            "value_min": float(self.V.min()),
            "value_max": float(self.V.max()),
            "policy_actions_used": sorted(int(a) for a in np.unique(self.policy)),
            "seed": int(self.seed),
            "gamma": float(self.gamma),
            "theta": float(self.theta),
            "tie_window": float(self.tie_window),
            "max_iterations": int(MAX_ITERATIONS),
            "algorithm": "Value Iteration on the estimated MDP (EM-VI)",
        }


def _bellman_q(mdp: EstimatedMDP, expected_reward: np.ndarray, V: np.ndarray, gamma: float) -> np.ndarray:
    """Q(s, a) for every state-action pair of the estimated model."""
    continuation = np.einsum("sak,sak->sa", mdp.probs, V[mdp.next_states])
    return expected_reward + gamma * continuation


def plan(
    estimated_mdp: EstimatedMDP,
    seed: int = 0,
    gamma: float = cfg.VI_GAMMA,
    theta: float = cfg.VI_THETA,
    tie_tol: float = cfg.VI_TIE_TOL,
    max_iterations: int = MAX_ITERATIONS,
) -> PlanningResult:
    """Run Value Iteration on *estimated_mdp* and return a frozen policy.

    Raises
    ------
    TypeError
        If *estimated_mdp* is not an :class:`EstimatedMDP`.  This is the
        isolation guard: the planner cannot be handed a real environment.
    """
    if not isinstance(estimated_mdp, EstimatedMDP):
        raise TypeError(
            "plan() only accepts an EstimatedMDP; the official transition model "
            f"is not a valid input (got {type(estimated_mdp).__name__})"
        )
    mdp = estimated_mdp
    expected_reward = mdp.expected_reward()
    n_states, n_actions = mdp.probs.shape[0], mdp.probs.shape[1]

    planning_states = np.flatnonzero(mdp.observed_states)
    if planning_states.size == 0:
        raise ValueError("the estimated model has no observed state-action pair")

    V = np.zeros(n_states, dtype=np.float64)
    tie_window = float(max(tie_tol, theta))
    delta_history: list[float] = []

    start = time.perf_counter()
    iterations = 0
    converged = False
    while iterations < max_iterations:
        q_values = _bellman_q(mdp, expected_reward, V, gamma)
        best = q_values[planning_states].max(axis=1)
        delta = float(np.max(np.abs(best - V[planning_states])))
        V[planning_states] = best
        delta_history.append(delta)
        iterations += 1
        if delta < theta:
            converged = True
            break

    q_values = _bellman_q(mdp, expected_reward, V, gamma)
    max_q = q_values.max(axis=1, keepdims=True)
    tied = q_values >= max_q - tie_window

    rng = np.random.default_rng(int(seed))
    policy = np.zeros(n_states, dtype=np.int32)
    tie_states = 0
    for state in range(n_states):
        actions = np.flatnonzero(tied[state])
        if actions.size > 1:
            tie_states += 1
            policy[state] = int(actions[rng.integers(0, actions.size)])
        else:
            policy[state] = int(actions[0])

    wall_time = time.perf_counter() - start
    assert policy.min() >= 0 and policy.max() < n_actions
    return PlanningResult(
        policy=policy,
        V=V,
        iterations=iterations,
        converged=converged,
        final_delta=float(delta_history[-1]),
        wall_time=wall_time,
        states_planned=int(planning_states.size),
        states_without_estimate=int(n_states - planning_states.size),
        states_with_tied_actions=int(tie_states),
        seed=int(seed),
        gamma=float(gamma),
        theta=float(theta),
        tie_window=tie_window,
        delta_history=delta_history,
    )


def greedy_q_check(estimated_mdp: EstimatedMDP, result: PlanningResult) -> dict[str, Any]:
    """Audit that the returned policy is greedy for its own value function."""
    expected_reward = estimated_mdp.expected_reward()
    q_values = _bellman_q(estimated_mdp, expected_reward, result.V, result.gamma)
    observed = estimated_mdp.observed_states
    chosen = q_values[np.arange(result.policy.size), result.policy]
    gaps = q_values[observed].max(axis=1) - chosen[observed]
    return {
        "checks": int(np.count_nonzero(observed)),
        "max_gap_within_tolerance": float(gaps.max()) if gaps.size else 0.0,
        "tolerance": float(result.tie_window),
        "greedy": bool(np.all(gaps <= result.tie_window + 1e-12)),
    }


def policy_digest(policy: np.ndarray) -> str:
    """SHA-256 of a frozen policy table (reuses the official hashing helper)."""
    from official_bonus.hashing import array_hash

    return array_hash(np.asarray(policy, dtype=np.int32))
