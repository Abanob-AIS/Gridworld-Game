"""timing_benchmark.py — reproducibility check for the reported training times.

Purpose
-------
The report quotes wall-clock training times that were recorded once, during the
original experiment run, without hardware metadata.  This script re-measures the
same quantities on the machine it is run on and records the missing context:

  * CPU model, core count, OS, Python and NumPy versions,
  * whether a GPU is used (this project is CPU-only NumPy),
  * training time and evaluation time as separate measurements,
  * environment construction, checkpoint loading and (for VI) the transition
    model build, which are *outside* the reported algorithm timings,
  * repeated measurements with mean, standard deviation, median and range.

What it does NOT do
-------------------
It never writes a checkpoint and never modifies `experiments/results/`.
Policies are trained in memory for the timing only; the stored baseline results
and the reported return numbers are untouched.

Run
---
    python analysis_scripts/timing_benchmark.py
    python analysis_scripts/timing_benchmark.py --reps 3 --eval-reps 5

Output: experiments/results/timing_benchmark.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import config as cfg
from agents.q_learning import QLearningAgent
from agents.reinforce_agent import ReinforceAgent
from agents.value_iteration import ValueIterationAgent
from environment.game_env import TreasureHunterEnv

OUT_PATH = PROJECT_ROOT / "experiments/results/timing_benchmark.json"

#: REINFORCE settings of the selected configuration C2 (entropy bonus 0.01).
RF_ENTROPY_BETA = 0.01


# ── metadata ─────────────────────────────────────────────────

def _cpu_name() -> str:
    """Best-effort CPU name without extra dependencies."""
    proc = platform.processor()
    if proc and proc.strip():
        return proc.strip()
    return "unknown"


def _windows_os() -> dict[str, Any]:
    """Return the verified Windows name and build, or {} if not available.

    ``platform.platform()`` reports the NT version (10.0) and therefore prints
    "Windows-10" even on Windows 11.  The build number decides the product
    name: builds from 22000 onwards are Windows 11.
    """
    if sys.platform != "win32":
        return {}
    info: dict[str, Any] = {}
    try:
        import winreg

        path = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            def read(name: str) -> Any:
                try:
                    return winreg.QueryValueEx(key, name)[0]
                except OSError:
                    return None

            build = read("CurrentBuildNumber") or read("CurrentBuild")
            info["os_build"] = str(build) if build is not None else None
            info["os_ubr"] = read("UBR")
            info["os_display_version"] = read("DisplayVersion")
            info["os_registry_product_name"] = read("ProductName")
            if build is not None and int(build) >= 22000:
                info["os_name"] = "Windows 11"
            elif build is not None:
                info["os_name"] = "Windows 10"
            info["os_note"] = (
                "Derived from the build number. platform.platform() and the "
                "registry ProductName can still report 'Windows 10' on "
                "Windows 11 because they keep the NT version 10.0."
            )
    except Exception:  # pragma: no cover - non-Windows or locked registry
        info["os_name"] = "unverified"
    return info


def collect_metadata() -> dict[str, Any]:
    import matplotlib
    import pygame
    import scipy

    meta: dict[str, Any] = {
        "cpu": _cpu_name(),
        "cpu_logical_cores": os.cpu_count(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "pygame": pygame.version.ver,
        "gpu_used": False,
        "gpu_note": "No GPU runtime is installed or imported; all agents are NumPy on the CPU.",
        "thread_env": {k: os.environ.get(k) for k in
                       ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "timer": "time.perf_counter() (monotonic, high resolution)",
        "platform_note": (
            "'platform' is the raw platform.platform() string and may read "
            "'Windows-10' because that API uses the NT version."
        ),
    }
    meta.update(_windows_os())
    return meta


# ── statistics ───────────────────────────────────────────────

def summarize(samples: list[float]) -> dict[str, float]:
    arr = np.asarray(samples, dtype=float)
    return {
        "n_reps": int(arr.size),
        "mean_s": float(arr.mean()),
        "std_s": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median_s": float(np.median(arr)),
        "min_s": float(arr.min()),
        "max_s": float(arr.max()),
        "samples_s": [float(x) for x in arr],
    }


def timed(fn: Callable[[], Any]) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


# ── measured units ───────────────────────────────────────────

def vi_units(reps: int) -> dict[str, Any]:
    def build_model() -> None:
        TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0).get_transition_model()

    def plan() -> None:
        agent = ValueIterationAgent(
            TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0),
            gamma=cfg.VI_GAMMA,
            theta=cfg.VI_THETA,
        )
        agent.solve()

    model_samples = [timed(build_model) for _ in range(reps)]
    plan_samples = [timed(plan) for _ in range(reps)]
    return {
        "transition_model_build": summarize(model_samples),
        "planning_solve": summarize(plan_samples),
        "note": (
            "planning_solve is timestamped inside ValueIterationAgent.solve(); the "
            "transition-model build happens before that timer starts and is "
            "therefore reported separately, not added to it."
        ),
    }


def ql_units(reps: int) -> dict[str, Any]:
    def train() -> None:
        env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=42)
        QLearningAgent(seed=42).train(env, num_episodes=cfg.QL_NUM_EPISODES)

    return {
        "train": summarize([timed(train) for _ in range(reps)]),
        "episodes": cfg.QL_NUM_EPISODES,
        "note": "Timer wraps the episode loop only; agent construction and checkpoint saving are excluded.",
    }


def rf_units(reps: int) -> dict[str, Any]:
    def train() -> None:
        env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=42)
        ReinforceAgent(seed=42, entropy_beta=RF_ENTROPY_BETA).train(
            env, num_episodes=cfg.RF_NUM_EPISODES
        )

    return {
        "train": summarize([timed(train) for _ in range(reps)]),
        "episodes": cfg.RF_NUM_EPISODES,
        "note": (
            "Timer wraps the episode loop only; encoder, network and checkpoint "
            "saving are excluded. entropy_beta=0.01 matches the selected "
            "configuration C2 used for the stored REINFORCE checkpoints."
        ),
    }


def env_and_load_units(reps: int) -> dict[str, Any]:
    ckpt = PROJECT_ROOT / "experiments/checkpoints"

    def make_env() -> None:
        TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=2000)

    def load_vi() -> None:
        agent = ValueIterationAgent(TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0))
        agent.load(ckpt / "vi_stochastic.npz")

    def load_ql() -> None:
        QLearningAgent(seed=42).load(ckpt / "ql_seed42.npz")

    def load_rf() -> None:
        ReinforceAgent(seed=42).load(ckpt / "rf_seed42")

    return {
        "env_construction": summarize([timed(make_env) for _ in range(reps)]),
        "checkpoint_load_vi": summarize([timed(load_vi) for _ in range(reps)]),
        "checkpoint_load_ql": summarize([timed(load_ql) for _ in range(reps)]),
        "checkpoint_load_rf": summarize([timed(load_rf) for _ in range(reps)]),
    }


def evaluation_units(reps: int, eval_seeds: list[int], episodes_per_seed: int) -> dict[str, Any]:
    """Evaluate one frozen checkpoint per method, no training, 500 episodes."""
    ckpt = PROJECT_ROOT / "experiments/checkpoints"

    def vi_policy() -> ValueIterationAgent:
        agent = ValueIterationAgent(TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0))
        agent.load(ckpt / "vi_stochastic.npz")
        return agent

    def ql_policy() -> QLearningAgent:
        agent = QLearningAgent(seed=42)
        agent.load(ckpt / "ql_seed42.npz")
        return agent

    def rf_policy() -> ReinforceAgent:
        agent = ReinforceAgent(seed=42)
        agent.load(ckpt / "rf_seed42")
        return agent

    def rollout(agent: Any, method: str) -> None:
        for seed in eval_seeds:
            for ep in range(episodes_per_seed):
                env = TreasureHunterEnv(
                    slip_prob=cfg.SLIP_PROB, max_steps=cfg.MAX_STEPS,
                    seed=seed * 10000 + ep,
                )
                s = env.reset()
                done = False
                while not done:
                    if method == "rf":
                        a = agent.select_action(s, greedy=True, env=env)
                    else:
                        a = agent.select_action(s, greedy=True)
                    s, _, done, _ = env.step(a)

    units: dict[str, Any] = {}
    for method, factory in (("vi", vi_policy), ("ql", ql_policy), ("rf", rf_policy)):
        agent = factory()  # outside the timing window
        # Warm-up: one episode, not recorded.
        rollout(agent, method)
        agent = factory()  # fresh policy so the warm-up cannot affect the timing
        units[method] = summarize([timed(lambda a=agent, m=method: rollout(a, m)) for _ in range(reps)])
        units[method]["episodes"] = len(eval_seeds) * episodes_per_seed
    return {
        "per_policy": units,
        "note": (
            "Each repetition runs the same 5 x 100 greedy episodes and constructs a "
            "fresh environment per episode; the frozen policy is loaded outside the "
            "timer. No training occurs."
        ),
    }


# ── main ─────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=3, help="training repetitions")
    parser.add_argument("--eval-reps", type=int, default=3, help="evaluation repetitions")
    args = parser.parse_args()

    print("Collecting metadata ...")
    payload: dict[str, Any] = {
        "metadata": collect_metadata(),
        "protocol": {
            "training_reps": args.reps,
            "evaluation_reps": args.eval_reps,
            "training_seed": 42,
            "eval_seeds": list(cfg.EVAL_SEEDS),
            "episodes_per_eval_seed": cfg.EVAL_EPISODES,
            "episodes": cfg.QL_NUM_EPISODES,
            "gamma": cfg.GAMMA,
            "slip_prob": cfg.SLIP_PROB,
            "writes_checkpoints": False,
            "modifies_stored_results": False,
        },
        "units": {},
    }

    # Warm-up: one short episode and one tiny solve, not recorded.
    print("Warm-up ...")
    warm = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=1)
    QLearningAgent(seed=1).train(warm, num_episodes=5)

    print(f"Value Iteration ({args.reps} reps) ...")
    payload["units"]["value_iteration"] = vi_units(args.reps)

    print(f"Q-Learning training ({args.reps} reps) ...")
    payload["units"]["q_learning"] = ql_units(args.reps)

    print(f"REINFORCE training ({args.reps} reps) ...")
    payload["units"]["reinforce"] = rf_units(args.reps)

    print(f"Environment + checkpoint loading ({args.reps} reps) ...")
    payload["units"]["setup"] = env_and_load_units(args.reps)

    print(f"Evaluation, 500 frozen episodes per method ({args.eval_reps} reps) ...")
    payload["units"]["evaluation"] = evaluation_units(args.eval_reps, list(cfg.EVAL_SEEDS), cfg.EVAL_EPISODES)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(f"\nWrote {OUT_PATH}")
    print("CPU:", payload["metadata"]["cpu"])
    for key in ("value_iteration", "q_learning", "reinforce", "evaluation"):
        print(f"\n[{key}]")
        for name, value in payload["units"][key].items():
            if isinstance(value, dict) and "mean_s" in value:
                print(f"  {name:26s} mean {value['mean_s']:.3f}s  sd {value['std_s']:.3f}s  "
                      f"median {value['median_s']:.3f}s  n={value['n_reps']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
