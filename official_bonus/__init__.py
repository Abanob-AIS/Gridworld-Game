"""official_bonus — Official AIE322 bonus experiment.

Kept separate from ``bonus/`` (the earlier exploratory robustness study) and
from the original baseline artefacts:

    experiments/official_bonus/checkpoints/   five seeded VI planning runs
    experiments/official_bonus/results/       inventory, freeze manifest,
                                              raw episodes, statistics, figures
    experiments/checkpoints/                  reused QL / REINFORCE runs (read-only)

Nothing in the original baseline directories is overwritten.
"""
from __future__ import annotations

from pathlib import Path

import config as cfg

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_DIR = PROJECT_ROOT / "experiments" / "official_bonus"
CHECKPOINT_DIR = OFFICIAL_DIR / "checkpoints"
RESULT_DIR = OFFICIAL_DIR / "results"
FIGURE_DIRS = (PROJECT_ROOT / "experiments" / "figures", PROJECT_ROOT / "report" / "figures")

#: Seeds of the five seeded Value Iteration planning runs.  These are planning
#: seeds (initial V + tie-breaking), not training seeds of a learning agent.
PLAN_SEEDS: tuple[int, ...] = tuple(cfg.TRAINING_SEEDS)

#: Q-Learning / REINFORCE runs reused from the original baseline experiment.
REUSED_SEEDS: tuple[int, ...] = tuple(cfg.TRAINING_SEEDS)
