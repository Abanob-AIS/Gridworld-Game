"""
q_learning_extensions.py — Controlled Q-Learning extension (optimistic init).

The baseline Q-Learning agent (`agents/q_learning.py`) is kept unchanged.
This module only adds an *extension* used for the Phase-4 comparison:

    OptimisticQLearning

The single changed factor is the initial Q-table value.  The baseline starts
every entry at 0.  Because every trajectory pays at least the step cost, an
all-zero table is only weakly optimistic.  The extension starts every entry at
Q0 = 165, which is above the largest entry of the optimal value table
(134.42, from the frozen VI solution).  Every action therefore looks better
than any optimal action value until it is tried and its value is pushed down;
greedy tie-breaking with the lowest action index then
cycles through all four actions of a visited state before one of them is
exploited.  No other line of the learning algorithm changes: same update,
same epsilon schedule, same tie-breaking rule, same evaluation protocol.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import config as cfg
from agents.q_learning import QLearningAgent


class OptimisticQLearning(QLearningAgent):
    """Q-Learning with an optimistic initial Q-table (single-factor change).

    Parameters
    ----------
    optimistic_value : float
        Initial value of every Q-table entry.  Must exceed the best possible
        undiscounted return so that all actions are initially attractive.
    """

    def __init__(self, *args, optimistic_value: float = 165.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.optimistic_value = float(optimistic_value)
        self.Q = np.full(
            (self.n_states, self.n_actions),
            self.optimistic_value,
            dtype=np.float64,
        )

    def save(self, path: Path) -> None:
        """Save exactly like the baseline, plus the initial value."""
        super().save(path)
        # Re-open the archive and add the extension parameter.  ``np.savez``
        # cannot append, so rewrite the small file once.
        path = Path(path)
        data = dict(np.load(path))
        data["optimistic_value"] = np.array(self.optimistic_value)
        np.savez(path, **data)

    def load(self, path: Path) -> None:
        super().load(path)
        data = np.load(Path(path))
        if "optimistic_value" in data:
            self.optimistic_value = float(data["optimistic_value"])
