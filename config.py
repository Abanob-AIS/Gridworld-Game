"""
config.py — Central configuration for the Smart Treasure Hunter project.

All hyperparameters, environment settings, and experimental constants.
Every module imports from this file so changes propagate consistently.

Design-document version: v4 (with v4 fixes 1-7 applied).
"""
from __future__ import annotations

# ══════════════════════════════════════════════════════════════
# ENVIRONMENT
# ══════════════════════════════════════════════════════════════
GRID_SIZE: int = 10
MAX_STEPS: int = 200
NUM_TREASURES: int = 5
NUM_ACTIONS: int = 4

# Actions  (row-delta, col-delta)
ACTION_UP: int = 0
ACTION_DOWN: int = 1
ACTION_LEFT: int = 2
ACTION_RIGHT: int = 3
ACTION_DELTAS: list[tuple[int, int]] = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ACTION_NAMES: list[str] = ["UP", "DOWN", "LEFT", "RIGHT"]

# Stochastic transitions
# Effective P(intended executes) = (1-SLIP_PROB) + SLIP_PROB/4 = 0.925
SLIP_PROB: float = 0.1

# ══════════════════════════════════════════════════════════════
# REWARDS  (same for all three methods — NEVER change to help an algo)
# ══════════════════════════════════════════════════════════════
REWARD_GOAL: float = 100.0
REWARD_TREASURE: float = 20.0
REWARD_TRAP: float = -15.0
REWARD_STEP: float = -1.0

# ══════════════════════════════════════════════════════════════
# SHARED TRAINING
# ══════════════════════════════════════════════════════════════
TRAIN_EPISODES: int = 5_000
GAMMA: float = 0.99
TRAINING_SEEDS: list[int] = [42, 123, 456, 789, 1024]

# ══════════════════════════════════════════════════════════════
# VALUE ITERATION
# ══════════════════════════════════════════════════════════════
VI_GAMMA: float = GAMMA
VI_THETA: float = 1e-6          # Convergence threshold (max |ΔV|)
VI_TIE_TOL: float = 1e-9       # Ties within this → lowest action index

# ══════════════════════════════════════════════════════════════
# Q-LEARNING
# ══════════════════════════════════════════════════════════════
QL_GAMMA: float = GAMMA
QL_ALPHA: float = 0.1
QL_EPSILON_START: float = 1.0
QL_EPSILON_MIN: float = 0.01
QL_EPSILON_DECAY: float = 0.999   # per-episode multiplicative decay
QL_NUM_EPISODES: int = TRAIN_EPISODES
QL_SUPPLEMENTARY_EPISODES: int = 10_000

# ══════════════════════════════════════════════════════════════
# REINFORCE  (NumPy MLP — no PyTorch / autograd)
# ══════════════════════════════════════════════════════════════
RF_GAMMA: float = GAMMA
RF_LR: float = 0.001
RF_ADAM_BETA1: float = 0.9
RF_ADAM_BETA2: float = 0.999
RF_ADAM_EPSILON: float = 1e-8
RF_HIDDEN_SIZE: int = 128
RF_NUM_EPISODES: int = TRAIN_EPISODES
RF_GRAD_CLIP: float = 1.0
RF_ENTROPY_BETA: float = 0.0     # default; Plan B tries 0.01

# Batch return normalization
RF_NORMALIZE: str = "batch"       # "batch" (default) or "per_episode"
RF_BATCH_EPISODES: int = 10
RF_NORM_EPSILON: float = 1e-8

# State encoding
RF_STATE_ENCODING: str = "onehot"
RF_INPUT_DIM_ONEHOT: int = GRID_SIZE * GRID_SIZE + NUM_TREASURES   # 105
RF_INPUT_DIM_COMPACT: int = 2 + NUM_TREASURES                      # 7

# ══════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════
EVAL_EPISODES: int = 100
NUM_SEEDS: int = 5
EVAL_SEEDS: list[int] = [2000, 3000, 4000, 5000, 6000]

# Validation seeds (for tuning only — disjoint from train and eval)
VAL_SEEDS: list[int] = [7000, 8000, 9000]
VAL_EPISODES: int = 50

# Sample efficiency
SAMPLE_EFFICIENCY_THRESHOLD: float = 0.9
SAMPLE_EFF_WINDOW: int = 100

# ══════════════════════════════════════════════════════════════
# TUNING GRIDS  (3 configs each, selected on VAL_SEEDS)
# ══════════════════════════════════════════════════════════════
QL_TUNING_GRID: dict = {
    "alpha": [0.05, 0.1, 0.2],
}
RF_TUNING_GRID: dict = {
    "C1": {"lr": 0.001, "entropy_beta": 0.0,  "batch_episodes": 10},
    "C2": {"lr": 0.001, "entropy_beta": 0.01, "batch_episodes": 10},
    "C3": {"lr": 0.001, "entropy_beta": 0.0,  "batch_episodes": 5},
}

# ══════════════════════════════════════════════════════════════
# GREEDY TIE-BREAKING
# ══════════════════════════════════════════════════════════════
GREEDY_TIEBREAK: str = "lowest_index"

# ══════════════════════════════════════════════════════════════
# VISUALIZATION
# ══════════════════════════════════════════════════════════════
CELL_SIZE: int = 60
FPS: int = 10
