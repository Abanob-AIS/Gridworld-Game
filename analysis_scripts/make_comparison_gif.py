"""
make_comparison_gif.py — Side-by-side comparison GIF of the three agents.

The composition uses the *already recorded* episode GIFs in ``results/demo``
(genuine rendered frames of the frozen policies).  Nothing is re-simulated or
fabricated: this script only resizes, labels and interleaves frames.

Important: each agent runs in its own environment instance with the same
environment seed (42) and the same slip probability, but the agents choose
different action sequences.  Every action consumes a different number of
random draws for slip, so identical seeds do NOT imply identical stochastic
transitions.  The GIF compares behaviour, not paired transitions.

Usage (from the project root):
    python analysis_scripts/make_comparison_gif.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = PROJECT_ROOT / "results/demo"

from PIL import Image, ImageDraw

AGENTS = [
    ("Value Iteration", DEMO_DIR / "demo_vi.gif", (46, 125, 50)),
    ("Q-Learning (seed 42)", DEMO_DIR / "demo_ql_seed42.gif", (21, 101, 192)),
    ("REINFORCE (seed 42)", DEMO_DIR / "demo_rf_seed42.gif", (230, 81, 0)),
]

PANEL = 330          # per-agent pixel width in the output
HEADER = 30          # label band height
GAP = 6


def main() -> int:
    missing = [str(path) for _, path, _ in AGENTS if not path.exists()]
    if missing:
        print("Missing recorded GIFs:\n  " + "\n  ".join(missing))
        print("Record them first:  python main.py demo --method all --headless "
              "--record results/demo --fps 0")
        return 1

    gifs = []
    for label, path, color in AGENTS:
        image = Image.open(path)
        gifs.append({"label": label, "path": path, "image": image, "color": color})

    n_frames = min(getattr(g["image"], "n_frames", 1) for g in gifs)
    duration = gifs[0]["image"].info.get("duration", 120)

    width = PANEL * len(gifs) + GAP * (len(gifs) + 1)
    height = PANEL + HEADER + 2 * GAP
    frames = []

    for index in range(n_frames):
        canvas = Image.new("RGB", (width, height), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        for panel, gif in enumerate(gifs):
            gif["image"].seek(index)
            frame = gif["image"].convert("RGB").resize((PANEL, PANEL), Image.LANCZOS)
            x = GAP + panel * (PANEL + GAP)
            canvas.paste(frame, (x, HEADER + GAP))
            draw.rectangle([x, 4, x + PANEL, HEADER - 2], fill=gif["color"])
            draw.text((x + 8, 9), gif["label"], fill="white")
        frames.append(canvas)

    out_path = DEMO_DIR / "comparison_vi_ql_rf.gif"
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )

    summary = {
        "note": (
            "Composed from the recorded per-agent episode GIFs in results/demo. "
            "Frames are genuine renderer output; only resizing, labelling and "
            "interleaving were applied. Each agent used its own environment "
            "instance with seed 42; action sequences differ, so slip draws are "
            "not paired across panels."
        ),
        "agents": [
            {"label": label, "source": str(path.relative_to(PROJECT_ROOT))}
            for label, path, _ in AGENTS
        ],
        "frames": n_frames,
        "duration_ms": duration,
        "output": str(out_path.relative_to(PROJECT_ROOT)),
    }
    with open(DEMO_DIR / "comparison_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Wrote {out_path} ({n_frames} frames, {out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
