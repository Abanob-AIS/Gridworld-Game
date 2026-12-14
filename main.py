"""
main.py — CLI entry point for the Smart Treasure Hunter project.

Usage:
    python main.py validate-map    # Run map validation
    python main.py test            # Run all tests
    python main.py sanity          # Run VI reward sanity check
    python main.py tune            # Run tuning (3 configs each)
    python main.py train           # Train all agents (5 seeds)
    python main.py eval            # Evaluate all agents
    python main.py plots           # Generate all plots
    python main.py demo [--method vi|ql|rf|all]  # Pygame demo
    python main.py demo --method all --headless --record results/demo
    python main.py bonus           # Bonus: frozen policies on 3 variants
    python main.py all             # Everything except demo and bonus
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"


def run_validate_map():
    print("=== Map Validation ===")
    subprocess.run([sys.executable, "validate_map.py", "--json"], check=True)


def run_tests():
    print("=== Running All Tests ===")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        capture_output=False,
    )
    return result.returncode


def run_sanity():
    print("=== VI Reward Sanity Check ===")
    subprocess.run([sys.executable, "vi_sanity_check.py"], check=True)


def run_tune():
    print("=== Tuning ===")
    subprocess.run([sys.executable, "run_experiments.py", "--phase", "tune"], check=True)


def run_train():
    print("=== Training ===")
    subprocess.run([sys.executable, "run_experiments.py", "--phase", "train"], check=True)


def run_eval():
    print("=== Evaluation ===")
    subprocess.run([sys.executable, "run_experiments.py", "--phase", "eval"], check=True)


def run_plots():
    print("=== Generating Plots ===")
    # Import here to avoid circular imports
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from visualization.plots import generate_all_plots
    from visualization.policy_viz import generate_policy_viz
    generate_all_plots()
    generate_policy_viz()


def run_bonus():
    """Bonus task: evaluate frozen policies on the three held-out variants."""
    print("=== Bonus: Robustness under unseen environments ===")
    subprocess.run([sys.executable, "-m", "bonus.evaluate_robustness"], check=True)
    subprocess.run([sys.executable, "-m", "bonus.analysis"], check=True)
    subprocess.run([sys.executable, "-m", "bonus.plots"], check=True)


def run_demo(
    method: str = "vi",
    seed: int | None = None,
    fps: float = 3.0,
    pause_key: bool = False,
    headless: bool = False,
    record: str | None = None,
    checkpoints: str | None = None,
    variant: str = "original",
):
    print(f"=== Demo ({method}, {variant}) ===")
    cmd = [sys.executable, "-m", "visualization.game_viz", "--method", method, "--fps", str(fps)]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    if pause_key:
        cmd.append("--pause-key")
    if headless:
        cmd.append("--headless")
    if record:
        cmd.extend(["--record", record])
    if checkpoints:
        cmd.extend(["--checkpoints", checkpoints])
    if variant != "original":
        cmd.extend(["--variant", variant])
    return subprocess.run(cmd).returncode


def main():
    parser = argparse.ArgumentParser(
        description="Smart Treasure Hunter — RL Project CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "command",
        choices=["validate-map", "test", "sanity", "tune", "train", "eval",
                 "plots", "demo", "bonus", "all"],
        help="Command to run",
    )
    parser.add_argument("--method", default="vi",
                        choices=["vi", "ql", "rf", "all"],
                        help="Method for demo (default: vi)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed for demo")
    parser.add_argument("--fps", type=float, default=3.0,
                        help="Playback speed in frames per second for demo (default: 3)")
    parser.add_argument("--pause-key", action="store_true",
                        help="Enable SPACE key to pause/resume demo playback")
    parser.add_argument("--headless", action="store_true",
                        help="Render the demo off-screen (no window)")
    parser.add_argument("--record", default=None, metavar="DIR",
                        help="Save demo screenshots and GIFs to DIR (e.g. results/demo)")
    parser.add_argument("--checkpoints", default=None, metavar="DIR",
                        help="Checkpoint directory (default: experiments/checkpoints)")
    parser.add_argument("--variant", default="original",
                        choices=["original", "variant1_start", "variant2_transition",
                                 "variant3_reward", "variant3b_treasure_only"],
                        help="Environment condition for the demo (default: original)")

    args = parser.parse_args()

    if args.command == "validate-map":
        run_validate_map()
    elif args.command == "test":
        rc = run_tests()
        sys.exit(rc)
    elif args.command == "sanity":
        run_sanity()
    elif args.command == "tune":
        run_tune()
    elif args.command == "train":
        run_train()
    elif args.command == "eval":
        run_eval()
    elif args.command == "plots":
        run_plots()
    elif args.command == "demo":
        rc = run_demo(args.method, args.seed, fps=args.fps, pause_key=args.pause_key,
                      headless=args.headless, record=args.record,
                      checkpoints=args.checkpoints, variant=args.variant)
        if rc != 0:
            sys.exit(rc)
    elif args.command == "bonus":
        run_bonus()
    elif args.command == "all":
        run_validate_map()
        rc = run_tests()
        if rc != 0:
            print("Tests failed! Stopping.")
            sys.exit(rc)
        run_sanity()
        run_tune()
        run_train()
        run_eval()
        run_plots()
        print("\n✅ All phases complete! Use 'python main.py demo' for Pygame visualization "
              "and 'python main.py bonus' for the robustness bonus.")


if __name__ == "__main__":
    main()
