"""
base_agent.py — Abstract base class for all RL agents.

Every agent must implement:
    - select_action(state): pick an action given a state index
    - get_policy(): return the learned policy (mapping or callable)
    - save(path) / load(path): serialize and restore
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseAgent(ABC):
    """Abstract base for VI / Q-Learning / REINFORCE agents."""

    @abstractmethod
    def select_action(self, state: int, greedy: bool = False) -> int:
        """Return an action for the given state index.

        Parameters
        ----------
        state : int
            Encoded state index.
        greedy : bool
            If True, always pick the best-known action (for evaluation).
        """

    @abstractmethod
    def get_policy(self) -> Any:
        """Return the learned policy in a format usable for evaluation."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Save agent parameters to *path*."""

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load agent parameters from *path*."""
