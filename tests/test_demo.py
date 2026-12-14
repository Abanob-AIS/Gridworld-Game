"""
test_demo.py — Tests for the Pygame renderer and the demo entry point.

Runs headless (SDL dummy driver), so no window is needed. The checks are:

* the renderer produces the same episode as a plain rollout (it must not
  change the agent's decisions),
* screenshots and a GIF of a real episode can be written,
* a missing checkpoint gives a clear error instead of a traceback.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config as cfg
from environment.game_env import TreasureHunterEnv
from environment.renderer import replay_policy
from visualization.game_viz import demo_vi

CHECKPOINT = PROJECT_ROOT / "experiments/checkpoints/vi_stochastic.npz"
needs_checkpoint = pytest.mark.skipif(
    not CHECKPOINT.exists(), reason="VI checkpoint not trained yet"
)


def _plain_rollout(agent, env) -> tuple[float, int, bool]:
    """Evaluate the same policy without any renderer."""
    s = env.reset()
    total, steps, done = 0.0, 0, False
    info = {"goal_reached": False}
    while not done:
        a = agent.select_action(s, greedy=True)
        s, r, done, info = env.step(a)
        total += r
        steps += 1
    return total, steps, bool(info.get("goal_reached"))


@needs_checkpoint
def test_renderer_does_not_change_the_episode():
    from agents.value_iteration import ValueIterationAgent

    env_for_policy = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0)
    agent = ValueIterationAgent(env_for_policy)
    agent.load(CHECKPOINT)

    plain_return, plain_steps, plain_goal = _plain_rollout(
        agent, TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=42)
    )
    result = replay_policy(
        agent,
        TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=42),
        method_name="Value Iteration",
        fps=0,               # as fast as possible
        initial_pause=0.0,
        final_pause=0.0,
        headless=True,
    )
    assert result["total_return"] == pytest.approx(plain_return)
    assert result["steps"] == plain_steps
    assert result["goal_reached"] == plain_goal
    assert result["goal_reached"] is True


@needs_checkpoint
def test_headless_recording_writes_evidence(tmp_path: Path):
    summary = demo_vi(checkpoints_dir=CHECKPOINT.parent, fps=0, headless=True,
                      record_dir=tmp_path)
    assert summary["goal_reached"] is True
    for key in ("start_screenshot", "final_screenshot"):
        path = Path(summary[key])
        assert path.exists() and path.stat().st_size > 0
    gif = Path(summary["gif"])
    assert gif.exists() and gif.stat().st_size > 0
    assert (tmp_path / "demo_vi_final.png").exists()


@needs_checkpoint
def test_demo_selects_environment_variant():
    summary = demo_vi(checkpoints_dir=CHECKPOINT.parent, fps=0, headless=True,
                      variant="variant1_start")
    assert summary["variant"] == "variant1_start"
    assert summary["steps"] >= 1
    assert summary["distinct_cells_visited"] >= 1


def test_missing_checkpoint_is_reported(tmp_path: Path):
    with pytest.raises(SystemExit) as exc:
        demo_vi(checkpoints_dir=tmp_path, fps=0, headless=True)
    assert "checkpoint not found" in str(exc.value)
    assert "main.py train" in str(exc.value)
