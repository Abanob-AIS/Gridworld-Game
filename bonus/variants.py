"""variants.py — Held-out environment variants for the robustness bonus.

Exactly one design factor is changed per variant, and the observation /
action interfaces are untouched (same 3,200 state indices, same 4 actions,
same 200-step episode limit, same success definition = goal reached).

    original             training environment (SLIP_PROB=0.10, start (0,0),
                         rewards goal +100 / treasure +20 / trap -15 / step -1)
    variant1_start       starting-state distribution: uniform over 8 cells in
                         the south-west region instead of the single (0,0) cell
    variant2_transition  transition dynamics: SLIP_PROB 0.10 -> 0.30, i.e. the
                         intended action executes with P = 0.30/4 + 0.70 = 0.775
                         instead of P = 0.10/4 + 0.90 = 0.925
    variant3_reward      reward schedule: goal +100 (unchanged), treasure
                         +20 -> +5, trap -15 -> -30, step -1 -> -2; terminal
                         conditions unchanged (original experiment, kept as-is)
    variant3b_treasure_only
                         single reward component: treasure +20 -> +5 and
                         nothing else changes (goal +100, trap -15, step -1)

Variants are used for evaluation only: they are never used for training or
hyper-parameter selection, and the learned policies are frozen.

Note on the reward variants: ``variant3_reward`` changes three reward values at
once (treasure, trap and step), so it tests the *reward schedule* as one design
factor but cannot attribute a change to one component.  ``variant3b_treasure_only``
is the strict single-factor counterpart: only the treasure reward moves.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import config as cfg
from agents.q_learning import QLearningAgent
from agents.reinforce_agent import ReinforceAgent
from agents.value_iteration import ValueIterationAgent
from environment.game_env import DEFAULT_REWARDS, TreasureHunterEnv
from environment.grid_map import MAP_INFO

# Relative checkpoint paths are resolved against the project root, so the
# loader works from any working directory (the default stays the same).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ══════════════════════════════════════════════════════════════
# Method registry
# ══════════════════════════════════════════════════════════════
METHODS: tuple[str, ...] = ("vi", "ql", "rf")
METHOD_LABELS: dict[str, str] = {
    "vi": "Value Iteration",
    "ql": "Q-Learning",
    "rf": "REINFORCE",
}

#: Training seeds whose frozen checkpoints are evaluated.
#: Value Iteration is a deterministic planner (no seed); its single policy is
#: replicated over the five evaluation seed blocks, which is documented as a
#: method-specific difference in the report.
POLICY_SEEDS: dict[str, tuple[int, ...]] = {
    "vi": (0,),
    "ql": tuple(cfg.TRAINING_SEEDS),
    "rf": tuple(cfg.TRAINING_SEEDS),
}

# ══════════════════════════════════════════════════════════════
# Variant definitions
# ══════════════════════════════════════════════════════════════

#: South-west region of the map: eight empty, non-goal cells.
VARIANT_1_START_POSITIONS: tuple[tuple[int, int], ...] = (
    (7, 0), (7, 1), (7, 2),
    (8, 0), (8, 2),
    (9, 0), (9, 1), (9, 2),
)


@dataclass(frozen=True)
class VariantSpec:
    """One evaluation condition.

    Attributes
    ----------
    key : str
        Machine-readable identifier (also used as JSON / npz key prefix).
    label : str
        Short human-readable name for tables and figures.
    factor : str
        The single design factor that is changed (or ``"none"``).
    description : str
        Precise description of the change, suitable for the report.
    slip_prob : float
        Action-slip probability of the evaluation environment.
    start_positions : tuple[tuple[int, int], ...]
        Valid initial agent positions (uniformly sampled when > 1).
    rewards : dict[str, float]
        Active reward schedule.
    """

    key: str
    label: str
    factor: str
    description: str
    slip_prob: float
    start_positions: tuple[tuple[int, int], ...] = field(default_factory=tuple)
    rewards: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable description (used to persist the configuration)."""
        return {
            "key": self.key,
            "label": self.label,
            "factor": self.factor,
            "description": self.description,
            "slip_prob": self.slip_prob,
            "start_positions": [list(p) for p in self.start_positions],
            "n_start_positions": len(self.start_positions),
            "rewards": dict(self.rewards),
            "max_steps": cfg.MAX_STEPS,
        }


ORIGINAL = VariantSpec(
    key="original",
    label="Original",
    factor="none",
    description=(
        "Training environment: start (0,0), SLIP_PROB=0.10, rewards "
        "goal +100 / treasure +20 / trap -15 / step -1."
    ),
    slip_prob=cfg.SLIP_PROB,
    start_positions=(MAP_INFO.start_pos,),
    rewards=dict(DEFAULT_REWARDS),
)

VARIANT_1_START = VariantSpec(
    key="variant1_start",
    label="V1: Start state",
    factor="starting-state distribution",
    description=(
        "Starting-state distribution only: the agent starts uniformly in one "
        "of 8 empty cells of the south-west region "
        f"{list(VARIANT_1_START_POSITIONS)} instead of (0,0). "
        "Map elements, dynamics and rewards are unchanged."
    ),
    slip_prob=cfg.SLIP_PROB,
    start_positions=VARIANT_1_START_POSITIONS,
    rewards=dict(DEFAULT_REWARDS),
)

VARIANT_2_TRANSITION = VariantSpec(
    key="variant2_transition",
    label="V2: Dynamics",
    factor="transition dynamics",
    description=(
        "Transition dynamics only: SLIP_PROB is raised from 0.10 to 0.30. "
        "The intended action executes with P=0.775 (instead of 0.925) and each "
        "other action with P=0.075 (instead of 0.025). Start, map and rewards "
        "are unchanged."
    ),
    slip_prob=0.30,
    start_positions=(MAP_INFO.start_pos,),
    rewards=dict(DEFAULT_REWARDS),
)

VARIANT_3_REWARD = VariantSpec(
    key="variant3_reward",
    label="V3: Reward",
    factor="reward schedule",
    description=(
        "Reward schedule only: treasure reward +20 -> +5, trap penalty "
        "-15 -> -30, step cost -1 -> -2; goal reward +100 unchanged. "
        "Terminal conditions (goal terminal, 200-step truncation) unchanged."
    ),
    slip_prob=cfg.SLIP_PROB,
    start_positions=(MAP_INFO.start_pos,),
    rewards={"goal": 100.0, "treasure": 5.0, "trap": -30.0, "step": -2.0},
)

VARIANT_3B_TREASURE_ONLY = VariantSpec(
    key="variant3b_treasure_only",
    label="V3b: Treasure only",
    factor="one reward component (treasure reward)",
    description=(
        "One reward component only: treasure reward +20 -> +5. Goal reward "
        "(+100), trap penalty (-15), step cost (-1), start, map and terminal "
        "conditions are unchanged. Strict single-factor counterpart of V3."
    ),
    slip_prob=cfg.SLIP_PROB,
    start_positions=(MAP_INFO.start_pos,),
    rewards={"goal": cfg.REWARD_GOAL, "treasure": 5.0,
             "trap": cfg.REWARD_TRAP, "step": cfg.REWARD_STEP},
)

CONDITIONS: dict[str, VariantSpec] = {
    ORIGINAL.key: ORIGINAL,
    VARIANT_1_START.key: VARIANT_1_START,
    VARIANT_2_TRANSITION.key: VARIANT_2_TRANSITION,
    VARIANT_3_REWARD.key: VARIANT_3_REWARD,
    VARIANT_3B_TREASURE_ONLY.key: VARIANT_3B_TREASURE_ONLY,
}

VARIANT_KEYS: tuple[str, ...] = tuple(CONDITIONS)


# ══════════════════════════════════════════════════════════════
# Environment + policy construction
# ══════════════════════════════════════════════════════════════

def make_env(spec: VariantSpec, seed: int | None = None) -> TreasureHunterEnv:
    """Instantiate the environment described by *spec*.

    The original condition passes ``None`` for both overrides so the RNG
    stream and every code path are byte-identical to the training setup.
    """
    if spec.key == ORIGINAL.key:
        return TreasureHunterEnv(
            slip_prob=spec.slip_prob,
            max_steps=cfg.MAX_STEPS,
            seed=seed,
        )
    return TreasureHunterEnv(
        slip_prob=spec.slip_prob,
        max_steps=cfg.MAX_STEPS,
        seed=seed,
        start_positions=list(spec.start_positions),
        rewards=dict(spec.rewards),
    )


def load_frozen_policy(
    method: str,
    seed: int,
    checkpoints_dir: str | Path = "experiments/checkpoints",
) -> Any:
    """Load an already-trained policy from disk.  No training is performed.

    Raises
    ------
    FileNotFoundError
        If the checkpoint for this method/seed is missing.
    """
    checkpoints_dir = Path(checkpoints_dir)
    if not checkpoints_dir.is_absolute():
        checkpoints_dir = PROJECT_ROOT / checkpoints_dir
    if method == "vi":
        path = checkpoints_dir / "vi_stochastic.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        agent = ValueIterationAgent(TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0))
        agent.load(path)
        return agent
    if method == "ql":
        path = checkpoints_dir / f"ql_seed{seed}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        agent = QLearningAgent(seed=seed)
        agent.load(path)
        return agent
    if method == "rf":
        path = checkpoints_dir / f"rf_seed{seed}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        agent = ReinforceAgent(seed=seed)
        agent.load(checkpoints_dir / f"rf_seed{seed}")
        return agent
    raise ValueError(f"Unknown method: {method!r}")


def _select_action(agent: Any, method: str, state: int, env: TreasureHunterEnv) -> int:
    """Greedy (deterministic) action selection, identical for all conditions."""
    if method == "rf":
        return int(agent.select_action(state, greedy=True, env=env))
    return int(agent.select_action(state, greedy=True))


# ══════════════════════════════════════════════════════════════
# Frozen-policy rollouts
# ══════════════════════════════════════════════════════════════

def evaluate_frozen_policy(
    agent: Any,
    method: str,
    spec: VariantSpec,
    eval_seeds: Iterable[int] | None = None,
    episodes_per_seed: int = cfg.EVAL_EPISODES,
    collect_failures: int = 0,
    policy_seed: int | None = None,
) -> dict[str, Any]:
    """Roll out a frozen policy in one condition.

    Uses exactly the original evaluation protocol: the same evaluation seed
    blocks, ``seed * 10000 + episode`` environment seeding, greedy action
    selection, ``MAX_STEPS`` episode limit, and success = goal reached.

    Parameters
    ----------
    collect_failures : int
        If > 0, record up to this many failed (timed-out) episodes with their
        trajectory and loop statistics, for the failure-case analysis.
    policy_seed : int | None
        Training seed of the frozen policy (recorded in failure cases).

    Returns
    -------
    dict with per-episode lists (returns, success, steps, treasures, traps,
    timeouts, start positions), per-seed means, and optional failure cases.
    """
    eval_seeds = list(cfg.EVAL_SEEDS if eval_seeds is None else eval_seeds)
    returns: list[float] = []
    successes: list[bool] = []
    steps_list: list[int] = []
    treasures_list: list[int] = []
    traps_list: list[int] = []
    timeouts: list[bool] = []
    start_positions: list[tuple[int, int]] = []
    per_seed_returns: dict[str, list[float]] = {}
    failure_cases: list[dict[str, Any]] = []

    for seed in eval_seeds:
        seed_returns: list[float] = []
        for episode in range(episodes_per_seed):
            env = make_env(spec, seed=seed * 10000 + episode)
            state = env.reset()
            start = env.get_agent_pos()
            start_positions.append(start)

            ep_return = 0.0
            ep_steps = 0
            ep_treasures = 0
            ep_traps = 0
            path: list[tuple[int, int]] = [start]
            visit_counts: dict[tuple[int, int], int] = {start: 1}

            done = False
            info: dict[str, Any] = {"goal_reached": False, "truncated": False}
            while not done:
                action = _select_action(agent, method, state, env)
                state, reward, done, info = env.step(action)
                ep_return += reward
                ep_steps += 1
                if info.get("treasure_collected"):
                    ep_treasures += 1
                if info.get("trap_hit"):
                    ep_traps += 1
                pos = env.get_agent_pos()
                path.append(pos)
                visit_counts[pos] = visit_counts.get(pos, 0) + 1

            succeeds = bool(info.get("goal_reached"))
            returns.append(ep_return)
            successes.append(succeeds)
            steps_list.append(ep_steps)
            treasures_list.append(ep_treasures)
            traps_list.append(ep_traps)
            timeouts.append(bool(info.get("truncated")))
            seed_returns.append(ep_return)

            # Failure = episode did not reach the goal within the step limit.
            if collect_failures and not succeeds and len(failure_cases) < collect_failures:
                failure_cases.append(
                    {
                        "method": method,
                        "condition": spec.key,
                        "policy_seed": policy_seed,
                        "env_seed": seed * 10000 + episode,
                        "start_position": list(start),
                        "steps": ep_steps,
                        "return": round(float(ep_return), 4),
                        "treasures": ep_treasures,
                        "traps": ep_traps,
                        "final_position": list(path[-1]),
                        "final_treasure_mask": int(env.get_treasure_mask()),
                        "distinct_cells_visited": len(visit_counts),
                        "most_visited_cell": list(max(visit_counts, key=visit_counts.get)),
                        "most_visited_count": int(max(visit_counts.values())),
                        "path": [list(p) for p in path],
                        "note": (
                            "timeout: the frozen policy did not reach the goal "
                            "within the 200-step limit"
                        ),
                    }
                )

        per_seed_returns[str(seed)] = [float(x) for x in seed_returns]

    return {
        "condition": spec.key,
        "method": method,
        "eval_seeds": eval_seeds,
        "episodes_per_seed": episodes_per_seed,
        "episode_limit": cfg.MAX_STEPS,
        "returns": [float(x) for x in returns],
        "success": [bool(x) for x in successes],
        "steps": [int(x) for x in steps_list],
        "treasures": [int(x) for x in treasures_list],
        "traps": [int(x) for x in traps_list],
        "timeout": [bool(x) for x in timeouts],
        "start_positions": [[int(r), int(c)] for r, c in start_positions],
        "per_seed_returns": per_seed_returns,
        "failure_cases": failure_cases,
    }


# ══════════════════════════════════════════════════════════════
# Summaries
# ══════════════════════════════════════════════════════════════

# Two-sided 95% Student-t critical values for small samples.
_T_CRIT_975: dict[int, float] = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
}


def t_critical_95(n: int) -> float:
    """Two-sided 95% t critical value for a sample of size *n*."""
    df = max(n - 1, 1)
    return _T_CRIT_975.get(df, 1.960)


def summarize_policy_result(result: dict[str, Any]) -> dict[str, Any]:
    """Summarise one (method, policy, condition) result block."""
    returns = np.asarray(result["returns"], dtype=float)
    success = np.asarray(result["success"], dtype=float)
    steps = np.asarray(result["steps"], dtype=float)
    treasures = np.asarray(result["treasures"], dtype=float)
    traps = np.asarray(result["traps"], dtype=float)
    timeout = np.asarray(result["timeout"], dtype=float)
    starts = np.asarray(result["start_positions"], dtype=int)

    start_entropy = 0.0
    unique_starts: list[list[int]] = []
    if len(starts):
        unique, counts = np.unique(starts, axis=0, return_counts=True)
        unique_starts = [[int(r), int(c)] for r, c in unique]
        p = counts / counts.sum()
        start_entropy = float(-(p * np.log(p)).sum())

    return {
        "n_episodes": int(returns.size),
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "sem_return": float(returns.std(ddof=1) / np.sqrt(returns.size)) if returns.size > 1 else 0.0,
        "mean_success": float(success.mean()),
        "std_success": float(success.std()),
        "success_rate": float(success.mean()),
        "timeout_fraction": float(timeout.mean()),
        "mean_steps": float(steps.mean()),
        "std_steps": float(steps.std()),
        "mean_treasures": float(treasures.mean()),
        "mean_traps": float(traps.mean()),
        "per_eval_seed_return": {
            k: float(np.mean(v)) for k, v in result["per_seed_returns"].items()
        },
        "unique_start_positions": unique_starts,
        "start_entropy_nats": start_entropy,
        "failure_cases": result.get("failure_cases", []),
    }


def config_payload(
    episodes_per_seed: int = cfg.EVAL_EPISODES,
    eval_seeds: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Full reproducibility payload: variants, seeds, protocol constants."""
    eval_seeds = list(cfg.EVAL_SEEDS if eval_seeds is None else eval_seeds)
    return {
        "protocol": {
            "eval_seeds": eval_seeds,
            "episodes_per_eval_seed": episodes_per_seed,
            "episodes_per_policy": episodes_per_seed * len(eval_seeds),
            "episode_limit_max_steps": cfg.MAX_STEPS,
            "success_definition": "goal cell reached within max_steps",
            "action_selection": "greedy / deterministic (frozen policy)",
            "gamma": cfg.GAMMA,
            "training_seeds": list(cfg.TRAINING_SEEDS),
            "policy_seeds": {m: list(s) for m, s in POLICY_SEEDS.items()},
            "checkpoints": "experiments/checkpoints",
            "note": (
                "No training, fine-tuning, re-planning or hyper-parameter "
                "selection was performed on any variant."
            ),
        },
        "conditions": {key: spec.to_dict() for key, spec in CONDITIONS.items()},
    }


def save_json(payload: Any, path: str | Path) -> Path:
    """Write JSON with numpy-safe conversion."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _convert(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_convert(v) for v in obj]
        return obj

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_convert(payload), handle, indent=2)
    return path
