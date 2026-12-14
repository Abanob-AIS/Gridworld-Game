"""
visitation.py — State-visitation heatmaps and coverage statistics (Phase 3).

For every relevant agent (VI, Q-Learning, REINFORCE) under the original
condition, and for the three agents under the variant-1 start distribution,
greedy frozen-policy rollouts are replayed and the number of visits to every
grid cell is counted.  The script also records how many distinct *full*
states (position x treasure mask) were visited, how many valid cells were
never entered, and the success rate of the same rollouts.

The heatmaps use one shared colour scale per condition so that panels can be
compared directly.  Walls are drawn in grey; the start, goal, treasures and
traps are marked.

Usage (from the project root):
    python analysis_scripts/visitation.py
    python analysis_scripts/visitation.py --episodes-per-seed 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

import config as cfg
from agents.actor_critic import TabularActorCritic  # noqa: F401  (documented extension)
from agents.reinforce_agent import ReinforceAgent
from bonus.variants import (
    ORIGINAL,
    VARIANT_1_START,
    load_frozen_policy,
    make_env,
)
from environment.grid_map import (
    CELL_GOAL,
    CELL_START,
    CELL_TRAP,
    CELL_TREASURE,
    CELL_WALL,
    MAP_INFO,
    NUM_STATES,
)
from visualization.figure_utils import save_figure

OUT_DIR = PROJECT_ROOT / "experiments/results/final"
METHODS = ("vi", "ql", "rf")
LABELS = {"vi": "Value Iteration", "ql": "Q-Learning", "rf": "REINFORCE"}

# Q-Learning has five frozen policies; aggregate their rollouts per method.
QL_SEEDS = tuple(cfg.TRAINING_SEEDS)
RF_SEEDS = tuple(cfg.TRAINING_SEEDS)


def _select(agent, method: str, state: int, env) -> int:
    if method == "rf":
        return int(agent.select_action(state, greedy=True, env=env))
    return int(agent.select_action(state, greedy=True))


def collect(method: str, spec, eval_seeds, episodes_per_seed: int) -> dict:
    """Roll out all frozen policies of *method* and accumulate visits."""
    counts = np.zeros((cfg.GRID_SIZE, cfg.GRID_SIZE), dtype=np.int64)
    state_set: set[int] = set()
    returns: list[float] = []
    successes: list[bool] = []
    steps: list[int] = []

    seeds = (0,) if method == "vi" else (QL_SEEDS if method == "ql" else RF_SEEDS)
    for policy_seed in seeds:
        agent = load_frozen_policy(method, policy_seed)
        for seed in eval_seeds:
            for episode in range(episodes_per_seed):
                env = make_env(spec, seed=seed * 10000 + episode)
                state = env.reset()
                done = False
                info = {"goal_reached": False}
                ep_return = 0.0
                ep_steps = 0

                row, col = env.get_agent_pos()
                counts[row, col] += 1
                state_set.add(int(state))

                while not done:
                    action = _select(agent, method, state, env)
                    state, reward, done, info = env.step(action)
                    ep_return += reward
                    ep_steps += 1
                    row, col = env.get_agent_pos()
                    counts[row, col] += 1
                    state_set.add(int(state))

                returns.append(ep_return)
                successes.append(bool(info.get("goal_reached")))
                steps.append(ep_steps)

    n_episodes = len(returns)
    valid_cells = int((MAP_INFO.grid != CELL_WALL).sum())
    visited_cells = int((counts > 0).sum())
    # Approved denominator: all non-terminal, non-wall states used by VI.
    env_probe = make_env(ORIGINAL, seed=0)
    valid_states = len(env_probe.get_transition_model())

    return {
        "method": method,
        "condition": spec.key,
        "policies": len(seeds),
        "episodes": n_episodes,
        "visits": counts.tolist(),
        "visits_per_episode": (counts / max(n_episodes, 1)).round(3).tolist(),
        "visited_cells": visited_cells,
        "valid_cells": valid_cells,
        "unvisited_valid_cells": valid_cells - visited_cells,
        "visited_full_states": len(state_set),
        "valid_full_states": valid_states,
        "state_coverage": len(state_set) / valid_states,
        "success_rate": float(np.mean(successes)),
        "mean_return": float(np.mean(returns)),
        "mean_steps": float(np.mean(steps)),
    }


def plot_condition(results: dict[str, dict], spec, stem: str, title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3))
    vmax = max(np.max(np.array(results[m]["visits_per_episode"])) for m in METHODS)
    # A power norm keeps the frequent start cells from hiding the thin paths.
    norm = PowerNorm(gamma=0.4, vmin=0.0, vmax=vmax)

    grid = MAP_INFO.grid
    wall_mask = grid == CELL_WALL

    for ax, method in zip(axes, METHODS):
        entry = results[method]
        data = np.array(entry["visits_per_episode"], dtype=float)
        masked = np.ma.masked_where(wall_mask, data)
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("#8a8a8a")
        im = ax.imshow(masked, cmap=cmap, norm=norm, origin="upper")

        for r in range(cfg.GRID_SIZE):
            for c in range(cfg.GRID_SIZE):
                cell = int(grid[r, c])
                if cell == CELL_WALL:
                    continue
                if cell == CELL_START:
                    ax.text(c, r, "S", ha="center", va="center",
                            color="white", fontsize=8, fontweight="bold")
                elif cell == CELL_GOAL:
                    ax.text(c, r, "G", ha="center", va="center",
                            color="white", fontsize=8, fontweight="bold")
                elif cell == CELL_TRAP:
                    ax.text(c, r, "X", ha="center", va="center",
                            color="#ffd0d0", fontsize=8)
                elif cell == CELL_TREASURE:
                    ax.text(c, r, "T", ha="center", va="center",
                            color="#fff3b0", fontsize=8)

        ax.set_xticks(range(0, cfg.GRID_SIZE, 2))
        ax.set_yticks(range(0, cfg.GRID_SIZE, 2))
        ax.set_title(
            f"{LABELS[method]}\n"
            f"coverage {entry['state_coverage']:.1%} | success {entry['success_rate']:.1%}",
            fontsize=9,
        )
        ax.set_xlabel("column")
        ax.set_ylabel("row")

    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, extend="max",
                 label="Visits per episode (shared power scale)")
    fig.suptitle(title, fontsize=11)
    save_figure(fig, stem)


def main() -> int:
    parser = argparse.ArgumentParser(description="State-visitation heatmaps")
    parser.add_argument("--episodes-per-seed", type=int, default=20,
                        help="Episodes per evaluation seed (default 20; 5 seeds)")
    parser.add_argument("--replot", action="store_true",
                        help="Redraw the figures from the stored visitation.json")
    args = parser.parse_args()

    if args.replot:
        with open(OUT_DIR / "visitation.json", encoding="utf-8") as handle:
            payload = json.load(handle)
        plot_condition(payload["original"], ORIGINAL, "visitation_original",
                       "State visitation on the original environment "
                       "(greedy frozen policies)")
        plot_condition(payload["variant1_start"], VARIANT_1_START, "visitation_variant1",
                       "State visitation under the V1 start distribution "
                       "(south-west starts; shared scale within the condition)")
        return 0

    payload: dict = {
        "protocol": {
            "eval_seeds": list(cfg.EVAL_SEEDS),
            "episodes_per_seed": args.episodes_per_seed,
            "episodes_per_policy": args.episodes_per_seed * len(cfg.EVAL_SEEDS),
            "policy_seeds": {"vi": [0], "ql": list(QL_SEEDS), "rf": list(RF_SEEDS)},
            "action_selection": "greedy, frozen checkpoints",
            "note": (
                "Counts are grid-cell visits (position), accumulated over all "
                "policies and episodes of a method. State coverage is the "
                "fraction of non-terminal, non-wall full states visited."
            ),
        },
        "original": {},
        "variant1_start": {},
    }

    for key, spec in (("original", ORIGINAL), ("variant1_start", VARIANT_1_START)):
        print(f"== {spec.label} ==")
        for method in METHODS:
            print(f"  {LABELS[method]} ...", end=" ", flush=True)
            entry = collect(method, spec, cfg.EVAL_SEEDS, args.episodes_per_seed)
            payload[key][method] = entry
            print(f"success={entry['success_rate']:.1%}, "
                  f"coverage={entry['state_coverage']:.1%}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "visitation.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    plot_condition(payload["original"], ORIGINAL, "visitation_original",
                   "State visitation on the original environment (greedy frozen policies)")
    plot_condition(payload["variant1_start"], VARIANT_1_START, "visitation_variant1",
                   "State visitation under the V1 start distribution "
                   "(south-west starts; same colour scale within the condition)")
    print(f"Visitation results: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
