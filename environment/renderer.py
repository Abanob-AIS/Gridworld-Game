"""
renderer.py — Pygame rendering engine for the Smart Treasure Hunter.

Renders:
  - Grid with walls, treasures, traps, start, goal
  - Agent position (animated)
  - HUD: method, step count, return, treasures collected, status
  - Policy replay mode: watch the agent follow a frozen policy

Two display modes are supported:

* windowed (default) — opens a Pygame window,
* headless (``headless=True`` or ``SDL_VIDEODRIVER=dummy``) — draws into an
  off-screen surface. Used to verify the renderer and to record screenshots /
  animated GIFs without a display.

Frame capture does not affect the agent: the renderer only reads the
environment state that the evaluation loop already uses.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
from environment.grid_map import (
    MAP_INFO,
    CELL_WALL,
    CELL_GOAL,
    CELL_TRAP,
    CELL_TREASURE,
    CELL_START,
    CELL_EMPTY,
)

# Try to import pygame; fail gracefully for headless environments
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:  # pragma: no cover - pygame is a declared dependency
    PYGAME_AVAILABLE = False


# Color constants
COLORS = {
    "bg": (240, 240, 240),
    "grid_line": (200, 200, 200),
    "wall": (64, 64, 64),
    "empty": (255, 255, 255),
    "start": (144, 238, 144),
    "goal": (65, 105, 225),
    "treasure": (255, 215, 0),
    "treasure_collected": (200, 200, 180),
    "trap": (255, 68, 68),
    "agent": (0, 150, 0),
    "text": (0, 0, 0),
    "hud_bg": (50, 50, 50),
    "hud_text": (255, 255, 255),
}

HUD_HEIGHT = 60


class GameRenderer:
    """Pygame-based renderer for the gridworld.

    Parameters
    ----------
    cell_size : int
        Pixel size of each grid cell.
    fps : float
        Frames per second for animation.
    pause_key : bool
        SPACE toggles pause when True.
    headless : bool
        Draw into an off-screen surface instead of a window.
    capture : bool
        Keep every rendered frame in memory (for GIF export).
    """

    def __init__(
        self,
        cell_size: int = cfg.CELL_SIZE,
        fps: float = 3.0,
        pause_key: bool = False,
        headless: bool = False,
        capture: bool = False,
    ) -> None:
        if not PYGAME_AVAILABLE:
            raise ImportError("pygame is required for rendering. Install it: pip install pygame")

        self.cell_size = cell_size
        self.fps = fps
        self.pause_key = pause_key
        self.headless = bool(headless) or os.environ.get("SDL_VIDEODRIVER") == "dummy"
        self.capture = capture
        self.frames: list[bytes] = []
        self.is_paused = False
        self.grid = MAP_INFO.grid
        self.rows, self.cols = self.grid.shape

        self.width = self.cols * cell_size
        self.height = self.rows * cell_size + HUD_HEIGHT

        self._screen = None
        self._clock = None
        self._font = None
        self._initialized = False

    # ── lifecycle ───────────────────────────────────────────

    def _init_display(self) -> None:
        """Initialize Pygame (lazy init)."""
        if self._initialized:
            return
        if self.headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        if self.headless:
            self._screen = pygame.Surface((self.width, self.height))
        else:
            self._screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Smart Treasure Hunter — RL Agent")
        self._clock = pygame.time.Clock()
        self._font = pygame.font.SysFont("consolas", 14)
        self._initialized = True

    def process_events(self) -> bool:
        """Process Pygame events. Returns False if user requested quit."""
        if not self._initialized or self.headless:
            return True
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if self.pause_key and event.key == pygame.K_SPACE:
                    self.is_paused = not self.is_paused
        return True

    # ── drawing ─────────────────────────────────────────────

    def render_frame(
        self,
        agent_pos: tuple[int, int],
        treasure_mask: int = 0,
        step_count: int = 0,
        total_return: float = 0.0,
        method_name: str = "",
        status: str = "",
        tick: bool = False,
        trail: list[tuple[int, int]] | None = None,
    ) -> bool:
        """Render one frame. Returns False if window was closed.

        ``trail`` is an optional list of visited cells drawn as a thin path
        behind the agent.  It is read-only presentation data.
        """
        self._init_display()

        if not self.process_events():
            return False

        self._screen.fill(COLORS["bg"])

        # Draw grid cells
        for r in range(self.rows):
            for c in range(self.cols):
                x = c * self.cell_size
                y = r * self.cell_size
                cell = int(self.grid[r, c])

                tidx = None
                if cell == CELL_WALL:
                    color = COLORS["wall"]
                elif cell == CELL_GOAL:
                    color = COLORS["goal"]
                elif cell == CELL_TRAP:
                    color = COLORS["trap"]
                elif cell == CELL_TREASURE:
                    for i, tp in enumerate(MAP_INFO.treasure_positions):
                        if tp == (r, c):
                            tidx = i
                            break
                    if tidx is not None and (treasure_mask & (1 << tidx)):
                        color = COLORS["treasure_collected"]
                    else:
                        color = COLORS["treasure"]
                elif cell == CELL_START:
                    color = COLORS["start"]
                else:
                    color = COLORS["empty"]

                pygame.draw.rect(self._screen, color,
                                 (x, y, self.cell_size, self.cell_size))
                pygame.draw.rect(self._screen, COLORS["grid_line"],
                                 (x, y, self.cell_size, self.cell_size), 1)

                label = ""
                if cell == CELL_WALL:
                    label = "W"
                elif cell == CELL_GOAL:
                    label = "G"
                elif cell == CELL_TRAP:
                    label = "X"
                elif cell == CELL_TREASURE and tidx is not None:
                    label = "OK" if (treasure_mask & (1 << tidx)) else f"T{tidx}"
                elif cell == CELL_START:
                    label = "S"

                if label:
                    text_surf = self._font.render(label, True, COLORS["text"])
                    text_rect = text_surf.get_rect(
                        center=(x + self.cell_size // 2, y + self.cell_size // 2)
                    )
                    self._screen.blit(text_surf, text_rect)

        # Draw trajectory trail (visited cells, oldest first)
        if trail and len(trail) > 1:
            points = [
                (c * self.cell_size + self.cell_size // 2,
                 r * self.cell_size + self.cell_size // 2)
                for r, c in trail
            ]
            pygame.draw.lines(self._screen, (0, 90, 0), False, points, 2)

        # Draw agent
        ar, ac = agent_pos
        agent_x = ac * self.cell_size + self.cell_size // 2
        agent_y = ar * self.cell_size + self.cell_size // 2
        pygame.draw.circle(self._screen, COLORS["agent"],
                           (agent_x, agent_y), self.cell_size // 3)

        # Draw HUD
        hud_y = self.rows * self.cell_size
        pygame.draw.rect(self._screen, COLORS["hud_bg"],
                         (0, hud_y, self.width, HUD_HEIGHT))

        collected = bin(treasure_mask).count("1")
        headline = method_name
        if self.is_paused:
            headline += "  [PAUSED - SPACE to resume]"
        elif status:
            headline += f"  {status}"
        metrics = (
            f"Step {step_count} | Return {total_return:.1f} | "
            f"Treasures {collected}/{cfg.NUM_TREASURES}"
        )

        for offset, line in ((8, headline), (32, metrics)):
            text_surf = self._font.render(line, True, COLORS["hud_text"])
            self._screen.blit(text_surf, (10, hud_y + offset))

        if not self.headless:
            pygame.display.flip()
        if tick:
            self._clock.tick(max(int(self.fps), 1))
        return True

    # ── capture helpers (used for evidence files) ────────────

    def snapshot(self) -> None:
        """Store the current frame in memory (no-op unless capture is on)."""
        if self.capture and self._screen is not None:
            self.frames.append(pygame.image.tostring(self._screen, "RGB", False))

    def save_frame(self, path: str | Path) -> Path:
        """Write the current frame to a PNG file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(self._screen, str(path))
        return path

    def save_gif(
        self,
        path: str | Path,
        duration_ms: int = 150,
        last_frame_hold_ms: int = 2000,
        max_frames: int = 400,
    ) -> Path | None:
        """Write the captured frames as an animated GIF (needs Pillow)."""
        if not self.frames:
            return None
        try:
            import io

            from PIL import Image
        except ImportError:  # pragma: no cover - Pillow ships with matplotlib
            print("  Pillow not available: GIF not written.")
            return None

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        frames = self.frames[:max_frames]
        images = []
        for raw in frames:
            buffer = io.BytesIO()
            # Re-pack through pygame so the orientation matches the window.
            surf = pygame.image.fromstring(raw, (self.width, self.height), "RGB")
            pygame.image.save(surf, buffer, "frame.png")
            buffer.seek(0)
            images.append(Image.open(buffer).convert("RGB").copy())

        durations = [duration_ms] * len(images)
        durations[-1] = last_frame_hold_ms
        images[0].save(
            path,
            save_all=True,
            append_images=images[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        return path

    def close(self) -> None:
        """Close the Pygame display."""
        if self._initialized:
            pygame.quit()
            self._initialized = False


def replay_policy(
    agent: Any,
    env: Any,
    method_name: str = "Agent",
    cell_size: int = cfg.CELL_SIZE,
    fps: float = 3.0,
    pause_key: bool = False,
    initial_pause: float = 1.0,
    final_pause: float = 4.0,
    headless: bool = False,
    record_dir: str | Path | None = None,
    slug: str = "agent",
) -> dict[str, Any]:
    """Replay an agent's greedy policy with Pygame visualization.

    Parameters
    ----------
    agent : BaseAgent
        Trained agent with select_action().
    env : TreasureHunterEnv
        Environment to step in.
    method_name : str
        Name shown on the HUD.
    cell_size : int
        Pixel size per cell.
    fps : float
        Playback speed in steps per second. 0 runs as fast as possible
        (used for headless verification and recording).
    pause_key : bool
        SPACE toggles pause/resume.
    initial_pause, final_pause : float
        Seconds to hold the first and the last frame (0 disables).
    headless : bool
        Draw off-screen (no window).
    record_dir : path or None
        If given, save a start and a final screenshot plus an animated GIF.
    slug : str
        File-name prefix for the recorded files.

    Returns
    -------
    result : dict
        Episode result: return, steps, goal_reached, treasures_collected,
        plus the recorded file paths when ``record_dir`` is set.
    """
    import time
    from agents.reinforce_agent import ReinforceAgent

    renderer = GameRenderer(
        cell_size=cell_size, fps=fps, pause_key=pause_key,
        headless=headless, capture=record_dir is not None,
    )
    is_reinforce = isinstance(agent, ReinforceAgent)
    fast = fps <= 0

    s = env.reset()
    total_return = 0.0
    step_count = 0
    done = False
    info = {"goal_reached": False, "truncated": False}

    pos = env.get_agent_pos()
    mask = env.get_treasure_mask()
    trail: list[tuple[int, int]] = [pos]

    # 1. Initial frame
    running = renderer.render_frame(pos, mask, step_count, total_return,
                                    method_name, status="[START]", trail=trail)
    renderer.snapshot()
    recorded: dict[str, str] = {}
    if record_dir is not None and running:
        recorded["start_screenshot"] = str(
            renderer.save_frame(Path(record_dir) / f"demo_{slug}_start.png")
        )

    # 2. Hold the first frame (window stays responsive)
    if running and initial_pause > 0 and not fast:
        start_wait = time.time()
        while running and (time.time() - start_wait < initial_pause):
            running = renderer.process_events()
            renderer._clock.tick(30)

    step_duration = 0.0 if fast else 1.0 / max(fps, 0.01)

    # 3. Playback loop — greedy actions only; the renderer never decides.
    while not done and running:
        if is_reinforce:
            a = agent.select_action(s, greedy=True, env=env)
        else:
            a = agent.select_action(s, greedy=True)

        s, r, done, info = env.step(a)
        total_return += r
        step_count += 1

        pos = env.get_agent_pos()
        mask = env.get_treasure_mask()
        trail.append(pos)

        running = renderer.render_frame(pos, mask, step_count, total_return,
                                        method_name, trail=trail)
        renderer.snapshot()
        if not running:
            break

        if not fast:
            step_start = time.time()
            while running and not renderer.is_paused and time.time() - step_start < step_duration:
                running = renderer.process_events()
                renderer._clock.tick(60)
            while running and renderer.is_paused:
                running = renderer.process_events()
                renderer._clock.tick(30)

    # 4. Final frame with the episode outcome
    final_status = "[GOAL REACHED!]" if info.get("goal_reached", False) else (
        "[TIMEOUT]" if info.get("truncated", False) else "[FINISHED]"
    )
    compiled = True
    if renderer._initialized:
        compiled = renderer.render_frame(pos, mask, step_count, total_return,
                                         method_name, status=final_status, trail=trail)
        renderer.snapshot()
        if record_dir is not None:
            recorded["final_screenshot"] = str(
                renderer.save_frame(Path(record_dir) / f"demo_{slug}_final.png")
            )

    # 5. Keep the window open so the outcome can be read
    if compiled and final_pause > 0 and not fast and not renderer.headless:
        final_start = time.time()
        while running and (time.time() - final_start < final_pause):
            running = renderer.process_events()
            renderer._clock.tick(30)

    if record_dir is not None:
        gif = renderer.save_gif(Path(record_dir) / f"demo_{slug}.gif",
                                duration_ms=120, last_frame_hold_ms=2000)
        if gif is not None:
            recorded["gif"] = str(gif)

    renderer.close()

    result = {
        "total_return": total_return,
        "steps": step_count,
        "goal_reached": bool(info.get("goal_reached", False)),
        "truncated": bool(info.get("truncated", False)),
        "treasures_collected": bin(mask).count("1"),
        "final_position": list(pos),
        "distinct_cells_visited": len(set(trail)),
        "method": method_name,
        "headless": renderer.headless,
        "frames_rendered": step_count + 2,
    }
    result.update(recorded)
    return result
