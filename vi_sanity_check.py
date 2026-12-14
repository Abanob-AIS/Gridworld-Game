"""
vi_sanity_check.py — Reward sanity check using Value Iteration (design doc §2.3).

Runs VI on a deterministic environment (SLIP_PROB=0) and prints:
- Optimal policy total undiscounted return
- Path taken (cell sequence)
- Treasures collected
- Whether any traps are stepped on

Results saved to experiments/results/vi_sanity.json.

STOP CONDITION: If the optimal policy skips ALL treasures, this is a
degenerate result — stop and report to the user.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
from agents.value_iteration import ValueIterationAgent
from environment.game_env import TreasureHunterEnv
from environment.grid_map import MAP_INFO, CELL_TYPE_TO_CHAR


def main() -> None:
    print("=" * 60)
    print("VALUE ITERATION — REWARD SANITY CHECK (SLIP_PROB=0)")
    print("=" * 60)

    # Deterministic environment
    env = TreasureHunterEnv(slip_prob=0.0, seed=0)
    agent = ValueIterationAgent(env, gamma=cfg.VI_GAMMA, theta=cfg.VI_THETA)

    print(f"\nRunning VI (gamma={cfg.VI_GAMMA}, theta={cfg.VI_THETA})...")
    agent.solve()
    print(f"  Converged in {agent.iterations} iterations ({agent.wall_time:.3f}s)")
    print(f"  Final delta: {agent.delta_history[-1]:.2e}")

    # Run the policy on a fresh deterministic env
    eval_env = TreasureHunterEnv(slip_prob=0.0, seed=0)
    result = agent.run_sanity_check(eval_env)

    print(f"\n--- Sanity Check Results ---")
    print(f"  Goal reached: {result['goal_reached']}")
    print(f"  Total undiscounted return: {result['total_return']:.1f}")
    print(f"  Steps taken: {result['steps']}")
    print(f"  Treasures collected: {result['treasures_collected']} / {cfg.NUM_TREASURES}")
    print(f"  Traps hit: {result['traps_hit']}")
    print(f"  Path: {' -> '.join(str(p) for p in result['path'])}")

    # Also show the V-values at start and goal
    start_s = env.state_to_index(*MAP_INFO.start_pos, 0)
    print(f"\n  V(start, mask=0) = {agent.V[start_s]:.4f}")

    # Save results
    output_path = Path("experiments/results/vi_sanity.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_result = {
        "total_return": result["total_return"],
        "path": [list(p) for p in result["path"]],
        "treasures_collected": result["treasures_collected"],
        "traps_hit": result["traps_hit"],
        "steps": result["steps"],
        "goal_reached": result["goal_reached"],
        "vi_iterations": agent.iterations,
        "vi_wall_time_s": round(agent.wall_time, 4),
        "vi_final_delta": agent.delta_history[-1],
        "v_start": float(agent.V[start_s]),
        "gamma": cfg.VI_GAMMA,
        "theta": cfg.VI_THETA,
    }
    with open(output_path, "w") as f:
        json.dump(save_result, f, indent=2)
    print(f"\n  Results saved to {output_path}")

    # STOP CONDITION CHECK
    if result["treasures_collected"] == 0:
        print("\n" + "!" * 60)
        print("STOP CONDITION: VI optimal policy skips ALL treasures!")
        print("This is a degenerate result. Examine the reward structure.")
        print("!" * 60)
        sys.exit(1)

    if not result["goal_reached"]:
        print("\n" + "!" * 60)
        print("STOP CONDITION: VI optimal policy does NOT reach the goal!")
        print("!" * 60)
        sys.exit(1)

    print("\n✓ Sanity check PASSED — policy reaches goal and collects treasures.")


if __name__ == "__main__":
    main()
