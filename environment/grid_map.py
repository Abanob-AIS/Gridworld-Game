"""
grid_map.py — Map definition and cell types for the Smart Treasure Hunter.

The 10×10 grid is stored row-major.  Treasures are numbered T0..T4 in
row-major scan order.  Cell type constants, position lookups, and a
validity mask for the state space are all derived here.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

import config as cfg

# ── Cell types ──────────────────────────────────────────────
CELL_EMPTY: int = 0
CELL_WALL: int = 1
CELL_TREASURE: int = 2
CELL_TRAP: int = 3
CELL_START: int = 4
CELL_GOAL: int = 5

CELL_CHAR_TO_TYPE: dict[str, int] = {
    ".": CELL_EMPTY,
    "W": CELL_WALL,
    "T": CELL_TREASURE,
    "X": CELL_TRAP,
    "A": CELL_START,
    "G": CELL_GOAL,
}

CELL_TYPE_TO_CHAR: dict[int, str] = {v: k for k, v in CELL_CHAR_TO_TYPE.items()}

# ── Raw map (must match design doc §2.2 exactly) ───────────
_RAW_MAP: list[str] = [
    "A . . W . . . . . .",   # row 0
    ". W . W . T . W . .",   # row 1
    ". W . . . . . W . .",   # row 2
    ". . . W W . . . . T",   # row 3
    ". T . W . . X . . .",   # row 4
    ". . . . . W . . W .",   # row 5
    "W W . . . W . . W .",   # row 6
    ". . . X . . . . . .",   # row 7
    ". T . . . W . T . .",   # row 8
    ". . . . . . . . . G",   # row 9
]

# ── Parse map ──────────────────────────────────────────────


class MapInfo(NamedTuple):
    """Immutable container holding all map-derived data."""
    grid: np.ndarray              # (10, 10) int array of cell types
    start_pos: tuple[int, int]
    goal_pos: tuple[int, int]
    treasure_positions: list[tuple[int, int]]  # row-major order T0..T4
    trap_positions: list[tuple[int, int]]
    wall_positions: list[tuple[int, int]]
    # valid_position[r, c] = True if the agent can stand there
    valid_position: np.ndarray    # (10, 10) bool


def _parse_map() -> MapInfo:
    """Parse ``_RAW_MAP`` into a :class:`MapInfo`."""
    rows = cfg.GRID_SIZE
    cols = cfg.GRID_SIZE
    grid = np.zeros((rows, cols), dtype=np.int32)
    start: tuple[int, int] | None = None
    goal: tuple[int, int] | None = None
    treasures: list[tuple[int, int]] = []
    traps: list[tuple[int, int]] = []
    walls: list[tuple[int, int]] = []

    for r, line in enumerate(_RAW_MAP):
        tokens = line.split()
        assert len(tokens) == cols, f"Row {r}: expected {cols} tokens, got {len(tokens)}"
        for c, tok in enumerate(tokens):
            ctype = CELL_CHAR_TO_TYPE[tok]
            grid[r, c] = ctype
            pos = (r, c)
            if ctype == CELL_START:
                assert start is None, "Multiple starts"
                start = pos
            elif ctype == CELL_GOAL:
                assert goal is None, "Multiple goals"
                goal = pos
            elif ctype == CELL_TREASURE:
                treasures.append(pos)
            elif ctype == CELL_TRAP:
                traps.append(pos)
            elif ctype == CELL_WALL:
                walls.append(pos)

    assert start is not None and goal is not None
    valid = grid != CELL_WALL
    return MapInfo(
        grid=grid,
        start_pos=start,
        goal_pos=goal,
        treasure_positions=treasures,  # already row-major from scan
        trap_positions=traps,
        wall_positions=walls,
        valid_position=valid,
    )


MAP_INFO: MapInfo = _parse_map()

# ── Convenience derived constants ──────────────────────────
NUM_POSITIONS: int = cfg.GRID_SIZE * cfg.GRID_SIZE          # 100
NUM_TREASURE_MASKS: int = 1 << cfg.NUM_TREASURES            # 32
NUM_STATES: int = NUM_POSITIONS * NUM_TREASURE_MASKS         # 3200


def pos_to_index(row: int, col: int) -> int:
    """Row-major position index in [0, 100)."""
    return row * cfg.GRID_SIZE + col


def index_to_pos(idx: int) -> tuple[int, int]:
    """Inverse of :func:`pos_to_index`."""
    return divmod(idx, cfg.GRID_SIZE)


def state_id(pos_idx: int, treasure_mask: int) -> int:
    """Combined state index: ``pos_idx * 32 + treasure_mask``."""
    return pos_idx * NUM_TREASURE_MASKS + treasure_mask


def split_state_id(sid: int) -> tuple[int, int]:
    """Inverse of :func:`state_id` → ``(pos_idx, treasure_mask)``."""
    return divmod(sid, NUM_TREASURE_MASKS)


def treasure_index_at(row: int, col: int) -> int | None:
    """Return the treasure number T0..T4 at ``(row, col)``, or None."""
    pos = (row, col)
    for i, tp in enumerate(MAP_INFO.treasure_positions):
        if tp == pos:
            return i
    return None


def is_valid_state(pos_idx: int, treasure_mask: int) -> bool:
    """True if the agent can physically occupy ``pos_idx`` with that mask."""
    r, c = index_to_pos(pos_idx)
    if not MAP_INFO.valid_position[r, c]:
        return False
    # Consistency: if agent is on a treasure cell, that treasure must be
    # collected (bit set) — after stepping onto it.  Actually the agent CAN
    # be on a treasure cell before collecting (the state *before* stepping
    # is the same cell with the bit unset in the predecessor state, but after
    # stepping onto it the bit IS set).  So the only truly invalid states are
    # wall cells.  We keep it simple: walls are invalid.
    return True
