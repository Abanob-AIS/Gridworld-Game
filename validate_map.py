"""
validate_map.py — Map Validation for Smart Treasure Hunter.

Checks:
  1. Element counts: 16 walls, 5 treasures, 2 traps, 1 start, 1 goal.
  2. BFS: a path exists from start to goal.
  3. Every treasure is reachable from the start.
  4. A start-to-goal path exists that avoids BOTH traps.

Usage:
    python validate_map.py          (prints results to stdout)
    python validate_map.py --json   (also writes experiments/results/validate_map.json)
"""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
from environment.grid_map import (
    MAP_INFO,
    CELL_WALL,
)

ROWS = cfg.GRID_SIZE
COLS = cfg.GRID_SIZE
DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


# ── BFS helpers ─────────────────────────────────────────────

def bfs_reachable(
    start: tuple[int, int],
    blocked: set[tuple[int, int]] | None = None,
) -> set[tuple[int, int]]:
    """Return all cells reachable from *start*, treating walls and
    *blocked* cells as impassable."""
    if blocked is None:
        blocked = set()
    visited: set[tuple[int, int]] = {start}
    queue: deque[tuple[int, int]] = deque([start])
    grid = MAP_INFO.grid
    while queue:
        r, c = queue.popleft()
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                if (nr, nc) not in visited and grid[nr, nc] != CELL_WALL and (nr, nc) not in blocked:
                    visited.add((nr, nc))
                    queue.append((nr, nc))
    return visited


def bfs_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    blocked: set[tuple[int, int]] | None = None,
) -> list[tuple[int, int]] | None:
    """Return shortest path (list of cells) avoiding walls and *blocked*."""
    if blocked is None:
        blocked = set()
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    queue: deque[tuple[int, int]] = deque([start])
    grid = MAP_INFO.grid
    while queue:
        r, c = queue.popleft()
        if (r, c) == goal:
            path: list[tuple[int, int]] = []
            node: tuple[int, int] | None = goal
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1]
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                if (nr, nc) not in parent and grid[nr, nc] != CELL_WALL and (nr, nc) not in blocked:
                    parent[(nr, nc)] = (r, c)
                    queue.append((nr, nc))
    return None


# ── Checks ──────────────────────────────────────────────────

def run_checks() -> dict:
    """Run all 4 checks and return a results dict."""
    results: dict = {"checks": {}, "all_passed": True}

    # Check 1: counts
    expected = {
        "start": (1, 1),
        "goal": (1, 1),
        "walls": (len(MAP_INFO.wall_positions), 16),
        "treasures": (len(MAP_INFO.treasure_positions), cfg.NUM_TREASURES),
        "traps": (len(MAP_INFO.trap_positions), 2),
    }
    counts_ok = True
    count_detail: dict = {}
    for name, (actual, exp) in expected.items():
        ok = actual == exp
        count_detail[name] = {"expected": exp, "actual": actual, "ok": ok}
        if not ok:
            counts_ok = False
    results["checks"]["element_counts"] = {"ok": counts_ok, "detail": count_detail}
    if not counts_ok:
        results["all_passed"] = False

    # Check 2: start-to-goal reachability
    start = MAP_INFO.start_pos
    goal = MAP_INFO.goal_pos
    reachable = bfs_reachable(start)
    path_ok = goal in reachable
    results["checks"]["start_to_goal"] = {"ok": path_ok}
    if not path_ok:
        results["all_passed"] = False

    # Check 3: all treasures reachable
    treasure_detail: dict = {}
    treasures_ok = True
    for i, tp in enumerate(MAP_INFO.treasure_positions):
        ok = tp in reachable
        treasure_detail[f"T{i}_at_{tp}"] = ok
        if not ok:
            treasures_ok = False
    results["checks"]["all_treasures_reachable"] = {"ok": treasures_ok, "detail": treasure_detail}
    if not treasures_ok:
        results["all_passed"] = False

    # Check 4: trap-free path
    trap_set = set(MAP_INFO.trap_positions)
    trap_free = bfs_path(start, goal, blocked=trap_set)
    trap_ok = trap_free is not None
    results["checks"]["trap_free_path"] = {
        "ok": trap_ok,
        "path_length": len(trap_free) - 1 if trap_free else None,
        "path": [list(p) for p in trap_free] if trap_free else None,
    }
    if not trap_ok:
        results["all_passed"] = False

    return results


def main() -> None:
    results = run_checks()

    print("=" * 60)
    print("Smart Treasure Hunter — Map Validation")
    print("=" * 60)

    # Print map
    print("\nMap layout:")
    print("    " + " ".join(str(c) for c in range(COLS)))
    for r in range(ROWS):
        chars = []
        for c in range(COLS):
            from environment.grid_map import CELL_TYPE_TO_CHAR
            chars.append(CELL_TYPE_TO_CHAR[int(MAP_INFO.grid[r, c])])
        print(f"  {r} " + " ".join(chars))
    print()

    # Print treasure ordering
    print("Treasure ordering (row-major):")
    for i, tp in enumerate(MAP_INFO.treasure_positions):
        print(f"  T{i}: {tp}")
    print()

    for check_name, check_data in results["checks"].items():
        status = "PASS" if check_data["ok"] else "FAIL"
        print(f"CHECK {check_name}: [{status}]")
        if "detail" in check_data:
            for k, v in check_data["detail"].items():
                print(f"  {k}: {v}")
        if "path_length" in check_data and check_data["path_length"] is not None:
            print(f"  Shortest trap-free path: {check_data['path_length']} steps")
        print()

    print("=" * 60)
    if results["all_passed"]:
        print("RESULT: ALL CHECKS PASSED — map is valid.")
    else:
        print("RESULT: SOME CHECKS FAILED — see above.")
    print("=" * 60)

    if "--json" in sys.argv:
        out_path = Path(__file__).resolve().parent / "experiments" / "results" / "validate_map.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
