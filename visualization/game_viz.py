"""
game_viz.py — High-level Pygame visualization entrypoint.

Usage from main.py or directly:
    python -m visualization.game_viz --method vi
    python -m visualization.game_viz --method all --headless --record results/demo

Every demo loads a frozen checkpoint, runs it greedily in the real
environment and draws the episode with the Pygame renderer. The renderer
only reads the state; it never chooses actions.

Missing checkpoints produce a short message and exit code 1 instead of a
traceback.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfg
from bonus.variants import CONDITIONS, ORIGINAL, make_env
from environment.renderer import replay_policy

DEFAULT_CHECKPOINTS = Path("experiments/checkpoints")


def _missing(kind: str, path: Path) -> SystemExit:
    """Return an informative exit for a missing checkpoint."""
    return SystemExit(
        f"{kind} checkpoint not found: {path}\n"
        f"Train the models first:  python main.py train\n"
        f"(or pass --checkpoints <dir> if the checkpoints live elsewhere)"
    )


def _run(
    agent,
    method_name: str,
    slug: str,
    seed: int | None,
    fps: float,
    pause_key: bool,
    headless: bool,
    record_dir: Path | None,
    variant: str = "original",
) -> dict:
    """Replay one agent and print/return its episode summary."""
    if variant not in CONDITIONS:
        raise SystemExit(f"Unknown variant {variant!r}. Choose from {sorted(CONDITIONS)}")
    spec = CONDITIONS[variant]
    demo_env = make_env(spec, seed=42)
    label = method_name if variant == "original" else f"{method_name} [{spec.label}]"
    result = replay_policy(
        agent,
        demo_env,
        method_name=label,
        fps=fps,
        pause_key=pause_key,
        headless=headless,
        record_dir=record_dir,
        slug=slug,
    )
    # Force an early exit if the user closed the window during playback.
    print(
        f"  {result['method']}: return={result['total_return']:.1f}, "
        f"steps={result['steps']}, treasures={result['treasures_collected']}, "
        f"goal={result['goal_reached']}, timeout={result['truncated']}"
    )
    if record_dir is not None:
        for key in ("start_screenshot", "final_screenshot", "gif"):
            if key in result:
                print(f"    saved {key}: {result[key]}")
    return {"slug": slug, "seed": seed, "variant": variant, **result}


def demo_vi(
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS,
    fps: float = 3.0,
    pause_key: bool = False,
    headless: bool = False,
    record_dir: Path | None = None,
    variant: str = "original",
) -> dict:
    """Demo Value Iteration policy."""
    from agents.value_iteration import ValueIterationAgent

    path = Path(checkpoints_dir) / "vi_stochastic.npz"
    if not path.exists():
        raise _missing("Value Iteration", path)
    env = make_env(ORIGINAL, seed=0)
    agent = ValueIterationAgent(env)
    agent.load(path)
    return _run(agent, "Value Iteration", "vi", None, fps, pause_key, headless, record_dir,
                variant=variant)


def demo_ql(
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS,
    seed: int | None = None,
    fps: float = 3.0,
    pause_key: bool = False,
    headless: bool = False,
    record_dir: Path | None = None,
    variant: str = "original",
) -> dict:
    """Demo Q-Learning policy (default: first training seed)."""
    from agents.q_learning import QLearningAgent

    if seed is None:
        seed = cfg.TRAINING_SEEDS[0]
    path = Path(checkpoints_dir) / f"ql_seed{seed}.npz"
    if not path.exists():
        raise _missing(f"Q-Learning (seed {seed})", path)
    agent = QLearningAgent(seed=seed)
    agent.load(path)
    return _run(agent, f"Q-Learning (seed={seed})", f"ql_seed{seed}", seed,
                fps, pause_key, headless, record_dir, variant=variant)


def demo_reinforce(
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS,
    seed: int | None = None,
    fps: float = 3.0,
    pause_key: bool = False,
    headless: bool = False,
    record_dir: Path | None = None,
    variant: str = "original",
) -> dict:
    """Demo REINFORCE policy (default: first training seed)."""
    from agents.reinforce_agent import ReinforceAgent

    if seed is None:
        seed = cfg.TRAINING_SEEDS[0]
    base = Path(checkpoints_dir) / f"rf_seed{seed}"
    if not base.with_suffix(".npz").exists():
        raise _missing(f"REINFORCE (seed {seed})", base.with_suffix(".npz"))
    agent = ReinforceAgent(seed=seed)
    agent.load(base)
    return _run(agent, f"REINFORCE (seed={seed})", f"rf_seed{seed}", seed,
                fps, pause_key, headless, record_dir, variant=variant)


def main() -> int:
    parser = argparse.ArgumentParser(description="Game visualization demo")
    parser.add_argument("--method", default="vi", choices=["vi", "ql", "rf", "all"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fps", type=float, default=3.0,
                        help="Playback speed in steps per second (0 = as fast as possible)")
    parser.add_argument("--pause-key", action="store_true",
                        help="Enable SPACE key to pause/resume playback")
    parser.add_argument("--headless", action="store_true",
                        help="Draw off-screen (no window). Use with --record to make evidence files.")
    parser.add_argument("--record", type=Path, default=None,
                        help="Directory for screenshots + GIF (e.g. results/demo)")
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINTS,
                        help="Checkpoint directory (default: experiments/checkpoints)")
    parser.add_argument("--variant", default="original",
                        choices=list(CONDITIONS),
                        help="Environment condition to run in (default: original)")
    args = parser.parse_args()

    summaries = []
    try:
        if args.method in ("vi", "all"):
            print("=== Demo: Value Iteration ===")
            summaries.append(demo_vi(args.checkpoints, args.fps, args.pause_key,
                                     args.headless, args.record, variant=args.variant))
        if args.method in ("ql", "all"):
            print("=== Demo: Q-Learning ===")
            summaries.append(demo_ql(args.checkpoints, args.seed, args.fps, args.pause_key,
                                     args.headless, args.record, variant=args.variant))
        if args.method in ("rf", "all"):
            print("=== Demo: REINFORCE ===")
            summaries.append(demo_reinforce(args.checkpoints, args.seed, args.fps,
                                            args.pause_key, args.headless, args.record,
                                            variant=args.variant))
    except SystemExit as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    if args.record is not None and summaries:
        out = Path(args.record) / "demo_summary.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "note": (
                "Genuine rollouts of the frozen checkpoints through the Pygame renderer. "
                "Screenshots are rendered frames of those episodes; the GIFs are the "
                "full frame sequences of the same episodes."
            ),
            "environment": {"slip_prob": cfg.SLIP_PROB, "max_steps": cfg.MAX_STEPS,
                            "demo_env_seed": 42, "variant": args.variant},
            "demos": summaries,
        }
        with open(out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"\nDemo summary written to {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
