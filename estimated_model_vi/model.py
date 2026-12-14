"""model.py — Estimated MDP built from collected transitions only.

The estimator receives recorded ``(s, a, s', r)`` tuples and nothing else.  It
never calls ``TreasureHunterEnv.get_transition_model`` and has no reference to
an environment object, so the true transition probabilities and the true reward
function cannot reach it.

Estimates
---------
Transitions (maximum-likelihood, no smoothing) for observed pairs::

    P̂(s'|s,a) = N(s,a,s') / N(s,a)

Rewards are transition-conditioned because the environment pays a reward that
depends on the destination cell and the treasure mask::

    R̂(s,a,s') = mean observed reward for (s,a,s')

Unobserved state-action pairs (documented strategy, identical for every seed
and every sample size)
---------------------------------------------------------------------------
* ``(s,a)`` never observed while *some* action of ``s`` was observed:
  the pair is assumed to leave the state unchanged and to pay the mean observed
  one-step reward of the whole dataset
  (``rules.UNOBSERVED_PRIOR == "self_loop_mean_observed_reward"``).
  Reason: the data contain no evidence about this action.  A self-loop with a
  neutral reward keeps the action from looking attractive (the constant is the
  mean realised reward, about -1) and, unlike a zero-reward loop, does not
  invite the planner to wait in states with a positive value.  The true model
  is never used as a fallback.
* ``s`` never observed as a source state: no outgoing transitions are stored.
  Its value stays 0, which is what the planner needs for a state it has no
  information about (and it is also the correct value of the goal, which the
  agent never leaves because the episode ends there).

Terminal behaviour
------------------
The goal is terminal: after ``done`` the environment is reset, so the goal cell
never appears as a source state in the data.  The estimator therefore stores no
outgoing transitions for it and its value stays 0, without any special case.
``done`` transitions are still recorded and counted; bootstrapping past them is
avoided by the next state having no estimated value.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from estimated_model_vi import MAX_OUTCOMES, UNOBSERVED_PRIOR


@dataclass(frozen=True)
class EstimatedMDP:
    """A tabular MDP estimated from sampled transitions.

    Attributes
    ----------
    n_states, n_actions : int
        Size of the (fully enumerable, as inspected) state-action space.
    probs : np.ndarray, shape (S, A, K)
        Outcome probabilities.  Zero for unused outcome slots and for every
        action of a state that was never observed as a source.
    next_states : np.ndarray, shape (S, A, K)
        Successor state index per outcome slot (0 where the slot is unused).
    rewards : np.ndarray, shape (S, A, K)
        Transition-conditioned reward estimate per outcome slot.
    counts : np.ndarray, shape (S, A)
        Number of observed transitions per state-action pair.
    n_transitions : int
        Number of transitions the estimate was built from.
    prior_reward : float
        Reward assumed for unobserved state-action pairs.
    metadata : dict
        Estimation settings and audit statistics.
    """

    n_states: int
    n_actions: int
    probs: np.ndarray
    next_states: np.ndarray
    rewards: np.ndarray
    counts: np.ndarray
    n_transitions: int
    prior_reward: float
    metadata: dict[str, Any] = field(default_factory=dict)

    # ── derived views ───────────────────────────────────────

    @property
    def observed_sa(self) -> np.ndarray:
        """Boolean mask (S, A) of state-action pairs with at least one sample."""
        return self.counts > 0

    @property
    def observed_states(self) -> np.ndarray:
        """Boolean mask (S,) of states with at least one observed action."""
        return self.counts.any(axis=1)

    def expected_reward(self) -> np.ndarray:
        """Expected immediate reward R̄(s,a), shape (S, A)."""
        return (self.probs * self.rewards).sum(axis=2)

    # ── audit helpers ───────────────────────────────────────

    def validate(self, atol: float = 1e-9) -> dict[str, Any]:
        """Check every estimated distribution.  Raises ``AssertionError``."""
        probs = self.probs
        assert np.all(np.isfinite(probs)), "non-finite probability"
        assert np.all(probs >= 0.0), "negative probability"
        assert np.all(np.isfinite(self.rewards)), "non-finite reward"
        assert np.all(np.isfinite(self.next_states.astype(float)))
        assert self.next_states.min() >= 0, "negative state index"
        assert self.next_states.max() < self.n_states, "state index out of range"

        observed = self.observed_sa
        sums = probs.sum(axis=2)
        assert np.allclose(sums[observed], 1.0, atol=atol), (
            f"unobserved-slot sum error; max deviation "
            f"{float(np.abs(sums[observed] - 1.0).max()):.3e}"
        )
        # An unobserved pair either carries the documented single-outcome prior
        # (its state was observed) or carries no outcome at all (its state was
        # never observed, so nothing is assumed about it).
        states_observed = self.observed_states
        prior_pairs = (~observed) & states_observed[:, None]
        assert np.allclose(sums[prior_pairs], 1.0, atol=atol), (
            "the unobserved-pair prior is not a distribution"
        )
        never_observed_states = ~states_observed
        assert np.all(sums[never_observed_states] == 0.0), "an unobserved state has outcomes"
        assert np.all(probs[never_observed_states] == 0.0)
        assert np.all(self.rewards[never_observed_states] == 0.0), (
            "an unobserved state has a reward"
        )
        assert np.all((probs[prior_pairs] == 0.0) | (probs[prior_pairs] == 1.0))

        return {
            "distributions_checked": int(observed.sum()),
            "max_probability_sum_deviation": float(
                np.abs(sums[observed] - 1.0).max() if observed.any() else 0.0
            ),
            "min_probability": float(probs.min()),
            "max_probability": float(probs.max()),
            "states_with_no_outgoing_transitions": int(
                np.count_nonzero(~self.observed_states)
            ),
        }

    def summary(self) -> dict[str, Any]:
        """JSON-serializable description of the estimate (no arrays)."""
        observed = self.observed_sa
        per_pair_outcomes = (self.probs > 0).sum(axis=2)
        return {
            "n_states": int(self.n_states),
            "n_actions": int(self.n_actions),
            "n_transitions": int(self.n_transitions),
            "observed_states": int(self.observed_states.sum()),
            "observed_state_action_pairs": int(observed.sum()),
            "unobserved_state_action_pairs_in_observed_states": int(
                self.observed_states.sum() * self.n_actions - observed.sum()
            ),
            "state_action_coverage_fraction": float(
                observed.sum() / (self.observed_states.sum() * self.n_actions)
            ),
            "states_with_no_outgoing_transitions": int(
                np.count_nonzero(~self.observed_states)
            ),
            "mean_outcomes_per_observed_pair": float(
                per_pair_outcomes[observed].mean() if observed.any() else 0.0
            ),
            "max_outcomes_per_observed_pair": int(
                per_pair_outcomes[observed].max() if observed.any() else 0
            ),
            "min_transitions_per_observed_pair": int(
                self.counts[observed].min() if observed.any() else 0
            ),
            "mean_transitions_per_observed_pair": float(
                self.counts[observed].mean() if observed.any() else 0.0
            ),
            "prior_rule": UNOBSERVED_PRIOR,
            "prior_reward": float(self.prior_reward),
            "metadata": dict(self.metadata),
        }


def estimate_mdp(
    states: np.ndarray,
    actions: np.ndarray,
    next_states: np.ndarray,
    rewards: np.ndarray,
    n_states: int,
    n_actions: int,
    max_outcomes: int = MAX_OUTCOMES,
) -> EstimatedMDP:
    """Build an :class:`EstimatedMDP` from recorded transitions.

    Deterministic: the same transitions always give the same estimate.
    """
    states = np.asarray(states, dtype=np.int64)
    actions = np.asarray(actions, dtype=np.int64)
    next_states = np.asarray(next_states, dtype=np.int64)
    rewards = np.asarray(rewards, dtype=np.float64)
    n = int(states.size)
    if n == 0:
        raise ValueError("cannot estimate an MDP from zero transitions")
    if not (states.size == actions.size == next_states.size == rewards.size):
        raise ValueError("transition arrays have inconsistent lengths")
    if states.min() < 0 or states.max() >= n_states:
        raise ValueError("state index out of range in the data")
    if next_states.min() < 0 or next_states.max() >= n_states:
        raise ValueError("next state index out of range in the data")
    if actions.min() < 0 or actions.max() >= n_actions:
        raise ValueError("action index out of range in the data")

    counts = np.bincount(
        states * n_actions + actions, minlength=n_states * n_actions
    ).reshape(n_states, n_actions)

    # Group identical (s, a, s') cells: counts and reward sums.
    key = (states * n_actions + actions) * n_states + next_states
    uniq, inverse, cell_counts = np.unique(key, return_inverse=True, return_counts=True)
    reward_sum = np.bincount(inverse, weights=rewards, minlength=uniq.size)
    reward_sq = np.bincount(inverse, weights=rewards * rewards, minlength=uniq.size)
    cell_reward = reward_sum / cell_counts

    probs = np.zeros((n_states, n_actions, max_outcomes), dtype=np.float64)
    nxt = np.zeros((n_states, n_actions, max_outcomes), dtype=np.int32)
    rew = np.zeros((n_states, n_actions, max_outcomes), dtype=np.float64)

    sa_of_cell = uniq // n_states
    ns_of_cell = uniq % n_states
    group_start = np.searchsorted(sa_of_cell, sa_of_cell)
    offset = np.arange(uniq.size) - group_start
    if int(offset.max()) >= max_outcomes:
        raise ValueError(
            f"a state-action pair has more than {max_outcomes} observed outcomes"
        )

    rows = sa_of_cell // n_actions
    cols = sa_of_cell % n_actions
    probs[rows, cols, offset] = cell_counts / counts[rows, cols]
    nxt[rows, cols, offset] = ns_of_cell
    rew[rows, cols, offset] = cell_reward

    # Reward determinism check on the data (no model knowledge involved).
    cell_var = np.maximum(reward_sq / cell_counts - cell_reward**2, 0.0)
    max_cell_sd = float(np.sqrt(cell_var).max())
    observed_sa = counts > 0

    prior_reward = float(rewards.mean())
    prior_pairs = 0
    for state in np.flatnonzero(counts.any(axis=1)):
        for action in range(n_actions):
            if counts[state, action] == 0:
                probs[state, action, 0] = 1.0
                nxt[state, action, 0] = int(state)
                rew[state, action, 0] = prior_reward
                prior_pairs += 1

    metadata = {
        "estimator": "maximum-likelihood transition counts, transition-conditioned mean reward",
        "unobserved_rule": UNOBSERVED_PRIOR,
        "prior_reward": prior_reward,
        "prior_pairs_filled": int(prior_pairs),
        "max_within_cell_reward_sd": max_cell_sd,
        "reward_cells_with_variation": int(np.count_nonzero(cell_var > 1e-12)),
        "counts_source": "recorded transitions only; no environment model access",
    }
    mdp = EstimatedMDP(
        n_states=n_states,
        n_actions=n_actions,
        probs=probs,
        next_states=nxt,
        rewards=rew,
        counts=counts,
        n_transitions=n,
        prior_reward=prior_reward,
        metadata=metadata,
    )
    mdp.validate()
    assert int(observed_sa.sum()) + prior_pairs == int(counts.any(axis=1).sum() * n_actions)
    return mdp


def estimate_from_dataset(
    arrays: dict[str, np.ndarray],
    n_states: int,
    n_actions: int,
) -> EstimatedMDP:
    """Estimate an MDP from a saved dataset dict (arrays, no environment)."""
    return estimate_mdp(
        arrays["states"],
        arrays["actions"],
        arrays["next_states"],
        arrays["rewards"],
        n_states=n_states,
        n_actions=n_actions,
    )
