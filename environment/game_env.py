"""
game_env.py — TreasureHunterEnv: the core RL environment.

Interface:
    reset()  -> state_index (int)
    step(action) -> (state_index, reward, done, info)
    get_transition_model() -> dict  (full P(s'|s,a) for Value Iteration)

State index = pos_index * 32 + treasure_bitmask  (3200 states total).
step() and get_transition_model() share deterministic_step() so they
cannot diverge.

The constructor accepts optional ``start_positions`` and ``rewards``
overrides.  Defaults reproduce the training environment exactly, so the
same class is used for the held-out robustness variants (bonus task)
without duplicating the transition logic.
"""
from __future__ import annotations

from typing import Any

import numpy as np

import config as cfg
from environment.grid_map import (
    MAP_INFO,
    CELL_GOAL,
    CELL_TRAP,
    CELL_TREASURE,
    CELL_WALL,
    NUM_STATES,
    NUM_TREASURE_MASKS,
    index_to_pos,
    pos_to_index,
    split_state_id,
    state_id,
    treasure_index_at,
)

#: Default reward schedule (the one used for training — never modify).
DEFAULT_REWARDS: dict[str, float] = {
    "goal": cfg.REWARD_GOAL,
    "treasure": cfg.REWARD_TREASURE,
    "trap": cfg.REWARD_TRAP,
    "step": cfg.REWARD_STEP,
}


class TreasureHunterEnv:
    """10×10 Gridworld with treasures, traps, walls, and stochastic slips.

    Parameters
    ----------
    slip_prob : float
        Probability that the intended action is replaced by a uniform
        random action.  0 → deterministic.
    max_steps : int
        Episode step limit (timeout → truncation, not true terminal).
    seed : int | None
        Seed for the environment's RNG (slip and start sampling).
    start_positions : list[tuple[int, int]] | None
        Set of valid initial agent positions.  ``None`` (default) means the
        original single start cell, so the original RNG stream is unchanged.
        When several positions are given, ``reset()`` samples one uniformly.
    rewards : dict[str, float] | None
        Optional overrides for ``{"goal", "treasure", "trap", "step"}``.
        ``None`` (default) keeps the training reward schedule.
    """

    def __init__(
        self,
        slip_prob: float = cfg.SLIP_PROB,
        max_steps: int = cfg.MAX_STEPS,
        seed: int | None = None,
        start_positions: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
        rewards: dict[str, float] | None = None,
    ) -> None:
        self.slip_prob = slip_prob
        self.max_steps = max_steps
        self._rng = np.random.default_rng(seed)

        # ── Start-state distribution ──
        if start_positions is None:
            self._start_positions: tuple[tuple[int, int], ...] = (MAP_INFO.start_pos,)
        else:
            self._start_positions = tuple((int(r), int(c)) for r, c in start_positions)
            if not self._start_positions:
                raise ValueError("start_positions must contain at least one cell")
            for r, c in self._start_positions:
                if not (0 <= r < cfg.GRID_SIZE and 0 <= c < cfg.GRID_SIZE):
                    raise ValueError(f"start position {(r, c)} is out of bounds")
                if MAP_INFO.grid[r, c] == CELL_WALL:
                    raise ValueError(f"start position {(r, c)} is a wall cell")
                if (r, c) == MAP_INFO.goal_pos:
                    raise ValueError(f"start position {(r, c)} is the goal cell")

        # ── Reward schedule ──
        self._rewards: dict[str, float] = dict(DEFAULT_REWARDS)
        if rewards is not None:
            unknown = set(rewards) - set(DEFAULT_REWARDS)
            if unknown:
                raise ValueError(f"Unknown reward keys: {sorted(unknown)}")
            self._rewards.update({k: float(v) for k, v in rewards.items()})

        # Map data (read-only references)
        self._grid = MAP_INFO.grid
        self._start_pos = MAP_INFO.start_pos
        self._goal_pos = MAP_INFO.goal_pos
        self._treasure_positions = MAP_INFO.treasure_positions
        self._n_treasures = cfg.NUM_TREASURES
        self._n_actions = cfg.NUM_ACTIONS
        self._deltas = cfg.ACTION_DELTAS

        # Episode state (set by reset)
        self._agent_row: int = 0
        self._agent_col: int = 0
        self._treasure_mask: int = 0
        self._step_count: int = 0
        self._done: bool = True

    # ── public constants ────────────────────────────────────

    def get_num_states(self) -> int:
        return NUM_STATES

    def get_num_actions(self) -> int:
        return self._n_actions

    def get_start_positions(self) -> tuple[tuple[int, int], ...]:
        """Return the (read-only) set of valid initial positions."""
        return self._start_positions

    def get_rewards(self) -> dict[str, float]:
        """Return a copy of the active reward schedule."""
        return dict(self._rewards)

    # ── state encoding ──────────────────────────────────────

    def state_to_index(self, row: int, col: int, treasure_mask: int) -> int:
        """Encode (row, col, treasure_mask) → int state index."""
        return state_id(pos_to_index(row, col), treasure_mask)

    def index_to_state(self, idx: int) -> tuple[tuple[int, int], int]:
        """Decode int state index → ((row, col), treasure_mask)."""
        pos_idx, tmask = split_state_id(idx)
        return index_to_pos(pos_idx), tmask

    # ── reset ───────────────────────────────────────────────

    def reset(self) -> int:
        """Reset environment and return the initial state index.

        With several ``start_positions`` one is sampled uniformly.  With the
        default single start cell no random number is consumed, preserving
        the original environment RNG stream exactly.
        """
        if len(self._start_positions) == 1:
            self._agent_row, self._agent_col = self._start_positions[0]
        else:
            idx = int(self._rng.integers(0, len(self._start_positions)))
            self._agent_row, self._agent_col = self._start_positions[idx]
        self._treasure_mask = 0
        self._step_count = 0
        self._done = False
        return self._get_state_index()

    # ── step ────────────────────────────────────────────────

    def step(self, action: int) -> tuple[int, float, bool, dict[str, Any]]:
        """Take one step.  Returns (next_state, reward, done, info).

        info is initialised as {"goal_reached": False, "truncated": False}
        at the start of every call, then updated.
        """
        if self._done:
            raise RuntimeError("Episode is done; call reset() first.")

        info: dict[str, Any] = {
            "goal_reached": False,
            "truncated": False,
            "treasure_collected": False,
            "trap_hit": False,
            "event": "step",
        }
        self._step_count += 1

        # Stochastic slip
        if self.slip_prob > 0 and self._rng.random() < self.slip_prob:
            executed = int(self._rng.integers(0, self._n_actions))
        else:
            executed = action

        # Apply deterministic transition
        old_row, old_col, old_mask = self._agent_row, self._agent_col, self._treasure_mask
        new_row, new_col, new_mask, reward = self._deterministic_step(
            old_row, old_col, old_mask, executed,
        )
        self._agent_row = new_row
        self._agent_col = new_col
        self._treasure_mask = new_mask

        # Reward-agnostic event flags (used by the robustness evaluation, since
        # reward values change across variants and cannot be compared to cfg).
        info["treasure_collected"] = new_mask != old_mask
        info["trap_hit"] = (
            (new_row, new_col) != (old_row, old_col)
            and self._grid[new_row, new_col] == CELL_TRAP
        )
        info["event"] = (
            "treasure" if info["treasure_collected"]
            else "trap" if info["trap_hit"]
            else "step"
        )

        done = False

        # Check goal (true terminal)
        if (self._agent_row, self._agent_col) == self._goal_pos:
            done = True
            info["goal_reached"] = True
            info["event"] = "goal"

        # Check timeout (truncation) — only if goal was NOT just reached
        if not done and self._step_count >= self.max_steps:
            done = True
            info["truncated"] = True

        self._done = done
        return self._get_state_index(), reward, done, info

    # ── deterministic_step (shared by step and transition model) ─

    def _deterministic_step(
        self,
        row: int,
        col: int,
        treasure_mask: int,
        action: int,
    ) -> tuple[int, int, int, float]:
        """Pure function: given (row, col, mask, action), return
        (new_row, new_col, new_mask, reward).

        This is the SINGLE source of truth for transition logic.
        """
        dr, dc = self._deltas[action]
        nr, nc = row + dr, col + dc

        # Boundary / wall check
        if not (0 <= nr < cfg.GRID_SIZE and 0 <= nc < cfg.GRID_SIZE):
            # Out of bounds → stay in place
            return row, col, treasure_mask, self._rewards["step"]
        if self._grid[nr, nc] == CELL_WALL:
            return row, col, treasure_mask, self._rewards["step"]

        cell = int(self._grid[nr, nc])

        if cell == CELL_GOAL:
            return nr, nc, treasure_mask, self._rewards["goal"]

        if cell == CELL_TRAP:
            return nr, nc, treasure_mask, self._rewards["trap"]

        if cell == CELL_TREASURE:
            tidx = treasure_index_at(nr, nc)
            if tidx is not None and not (treasure_mask & (1 << tidx)):
                # Uncollected treasure
                new_mask = treasure_mask | (1 << tidx)
                return nr, nc, new_mask, self._rewards["treasure"]
            # Already collected → empty
            return nr, nc, treasure_mask, self._rewards["step"]

        # Empty cell or start cell
        return nr, nc, treasure_mask, self._rewards["step"]

    # ── transition model for Value Iteration ────────────────

    def get_transition_model(self) -> dict[int, dict[int, list[tuple[int, float, float]]]]:
        """Build the full transition model P[s][a] = [(s', prob, reward), ...].

        Uses the same _deterministic_step as step() to guarantee consistency.
        Goal states are terminal (not included as source states).

        Returns
        -------
        P : dict[int, dict[int, list[tuple[int, float, float]]]]
            P[s][a] = list of (next_state_index, probability, reward)
        """
        P: dict[int, dict[int, list[tuple[int, float, float]]]] = {}
        goal_r, goal_c = self._goal_pos

        for s in range(NUM_STATES):
            pos_idx, tmask = split_state_id(s)
            r, c = index_to_pos(pos_idx)

            # Skip wall cells (invalid state)
            if self._grid[r, c] == CELL_WALL:
                continue
            # Skip goal states (terminal, V = 0)
            if (r, c) == (goal_r, goal_c):
                continue

            P[s] = {}
            for intended_a in range(self._n_actions):
                # Accumulate outcomes: {next_state: (prob, reward)}
                outcomes: dict[int, tuple[float, float]] = {}

                for exec_a in range(self._n_actions):
                    if exec_a == intended_a:
                        prob = (1.0 - self.slip_prob) + self.slip_prob / self._n_actions
                    else:
                        prob = self.slip_prob / self._n_actions

                    if prob <= 0.0:
                        continue

                    nr, nc, nmask, rew = self._deterministic_step(r, c, tmask, exec_a)
                    ns = state_id(pos_to_index(nr, nc), nmask)

                    if ns in outcomes:
                        old_prob, old_rew = outcomes[ns]
                        outcomes[ns] = (old_prob + prob, old_rew)
                    else:
                        outcomes[ns] = (prob, rew)

                P[s][intended_a] = [(ns, p, rw) for ns, (p, rw) in outcomes.items()]

        return P

    # ── helpers ─────────────────────────────────────────────

    def _get_state_index(self) -> int:
        return self.state_to_index(self._agent_row, self._agent_col, self._treasure_mask)

    def get_agent_pos(self) -> tuple[int, int]:
        """Current agent position (for rendering)."""
        return self._agent_row, self._agent_col

    def get_treasure_mask(self) -> int:
        """Current treasure bitmask (for rendering)."""
        return self._treasure_mask

    def get_step_count(self) -> int:
        return self._step_count

    def render(self, mode: str = "human") -> None:
        """Placeholder for Pygame rendering (Phase 6)."""
        pass
