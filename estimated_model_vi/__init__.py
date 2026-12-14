"""estimated_model_vi — Estimated-Model Value Iteration (EM-VI) extension.

A separate research experiment.  It does **not** replace or modify the official
Dynamic-Programming / Value-Iteration baseline:

    official VI   plans on the known, original MDP
    EM-VI         plans on an MDP estimated from randomly collected transitions
    Q-Learning    model-free, unchanged
    REINFORCE     model-free, unchanged

Layout (all outputs stay inside the extension directory):

    experiments/estimated_model_vi/data/      recorded transitions (auditable)
    experiments/estimated_model_vi/results/   results, statistics, tables, logs
    experiments/estimated_model_vi/figures/   figures

Nothing in ``experiments/checkpoints/``, ``experiments/results/`` or
``experiments/official_bonus/`` is read for writing.  The known model is used in
this package only to generate experience (through ``env.step``) and to evaluate
the frozen EM-VI policy (through ``env.step``).
"""
from __future__ import annotations

from pathlib import Path

import config as cfg

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTENSION_DIR = PROJECT_ROOT / "experiments" / "estimated_model_vi"
DATA_DIR = EXTENSION_DIR / "data"
RESULT_DIR = EXTENSION_DIR / "results"
FIGURE_DIR = EXTENSION_DIR / "figures"

#: Transition budgets of the sample-efficiency study.
SAMPLE_SIZES: tuple[int, ...] = (500, 1_000, 2_500, 5_000, 10_000, 20_000)

#: Independent data-collection seeds (one nested dataset per seed).
SEEDS: tuple[int, ...] = tuple(cfg.TRAINING_SEEDS)

#: Largest dataset collected per seed; every smaller budget is its prefix.
MAX_SAMPLE: int = max(SAMPLE_SIZES)

#: Guard against a non-converging estimated model.
MAX_ITERATIONS: int = 5_000

#: A (s, a) pair has at most one outcome per executed action, so 4 + 1 prior
#: outcome slots are enough for the estimated transition table.
MAX_OUTCOMES: int = cfg.NUM_ACTIONS + 1

#: Documented strategy for unobserved state-action pairs.
UNOBSERVED_PRIOR: str = "self_loop_mean_observed_reward"

__all__ = [
    "PROJECT_ROOT",
    "EXTENSION_DIR",
    "DATA_DIR",
    "RESULT_DIR",
    "FIGURE_DIR",
    "SAMPLE_SIZES",
    "SEEDS",
    "MAX_SAMPLE",
    "MAX_ITERATIONS",
    "MAX_OUTCOMES",
    "UNOBSERVED_PRIOR",
]
