"""collect.py — Random, reproducible transition collection.

Protocol
--------
* Behaviour policy: uniform random over the four legal actions.  The
  environment raises on an illegal action index, so the sampler never produces
  one.
* Two independent RNG streams per seed, derived from one ``SeedSequence``:

      np.random.SeedSequence(seed).spawn(2)
      -> child 0 : environment seed (slip + start sampling)
      -> child 1 : action-sampling generator

* Episodes end at the goal (true terminal) or after ``MAX_STEPS`` (truncation).
  After the end of an episode the environment is reset and collection goes on,
  so one dataset spans several episodes.
* Only real ``env.step`` calls are counted.  ``reset`` returns a state but is
  not a transition and is never counted.
* Nested design: one stream of ``MAX_SAMPLE`` transitions is collected per
  seed and every smaller budget is a *prefix* of that stream.  A budget-N
  dataset therefore extends the budget-N/2 dataset of the same seed with newer
  transitions only.

The collector never calls ``get_transition_model`` and never inspects the true
transition table, so the data are the only information available to the
estimator.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import config as cfg
from environment.game_env import TreasureHunterEnv
from environment.grid_map import NUM_STATES
from estimated_model_vi import DATA_DIR, MAX_SAMPLE, SAMPLE_SIZES, SEEDS

#: Fields recorded for every collected transition.
FIELDS: tuple[str, ...] = (
    "states",
    "actions",
    "next_states",
    "rewards",
    "done",
    "episode",
    "step_in_episode",
)


def derive_generators(seed: int) -> tuple[int, np.random.Generator]:
    """Return ``(environment_seed, action_generator)`` for one data seed."""
    env_seq, action_seq = np.random.SeedSequence(int(seed)).spawn(2)
    env_seed = int(env_seq.generate_state(1, dtype=np.uint32)[0])
    return env_seed, np.random.default_rng(action_seq)


def collect_transitions(
    seed: int,
    n_transitions: int,
    slip_prob: float = cfg.SLIP_PROB,
    max_steps: int = cfg.MAX_STEPS,
) -> dict[str, Any]:
    """Collect exactly *n_transitions* random transitions with one seed.

    Returns a dict of arrays.  ``len(arrays["states"]) == n_transitions`` and
    ``arrays["states"][i]`` is the state **before** ``arrays["actions"][i]``.
    """
    n_transitions = int(n_transitions)
    if n_transitions <= 0:
        raise ValueError("n_transitions must be positive")

    env_seed, action_rng = derive_generators(seed)
    env = TreasureHunterEnv(slip_prob=slip_prob, max_steps=max_steps, seed=env_seed)

    states = np.empty(n_transitions, dtype=np.int32)
    actions = np.empty(n_transitions, dtype=np.int32)
    next_states = np.empty(n_transitions, dtype=np.int32)
    rewards = np.empty(n_transitions, dtype=np.float64)
    done = np.empty(n_transitions, dtype=bool)
    episode = np.empty(n_transitions, dtype=np.int32)
    step_in_episode = np.empty(n_transitions, dtype=np.int32)

    state = int(env.reset())
    episode_index = 0
    step_index = 0
    for i in range(n_transitions):
        action = int(action_rng.integers(0, cfg.NUM_ACTIONS))
        next_state, reward, is_done, _info = env.step(action)

        states[i] = state
        actions[i] = action
        next_states[i] = int(next_state)
        rewards[i] = float(reward)
        done[i] = bool(is_done)
        episode[i] = episode_index
        step_in_episode[i] = step_index

        step_index += 1
        if is_done:
            # Next episode: the reset state is a source state, not a transition.
            state = int(env.reset())
            episode_index += 1
            step_index = 0
        else:
            state = int(next_state)

    return {
        "states": states,
        "actions": actions,
        "next_states": next_states,
        "rewards": rewards,
        "done": done,
        "episode": episode,
        "step_in_episode": step_in_episode,
        "meta": {
            "seed": int(seed),
            "n_transitions": n_transitions,
            "env_seed": int(env_seed),
            "behaviour_policy": "uniform random over the four legal actions",
            "slip_prob": float(slip_prob),
            "max_steps": int(max_steps),
            "episodes_completed": int(episode_index + (0 if done[-1] else 1)),
        },
    }


def collect_dataset(seed: int, n_transitions: int = MAX_SAMPLE) -> dict[str, Any]:
    """Collect the full per-seed stream (default: ``MAX_SAMPLE`` transitions)."""
    return collect_transitions(seed, n_transitions)


def dataset_summary(arrays: dict[str, Any], n_transitions: int) -> dict[str, Any]:
    """Coverage and visitor statistics of the first *n_transitions* samples."""
    states = np.asarray(arrays["states"][:n_transitions], dtype=np.int64)
    actions = np.asarray(arrays["actions"][:n_transitions], dtype=np.int64)
    next_states = np.asarray(arrays["next_states"][:n_transitions], dtype=np.int64)
    rewards = np.asarray(arrays["rewards"][:n_transitions], dtype=np.float64)
    done = np.asarray(arrays["done"][:n_transitions], dtype=bool)

    n_actions = cfg.NUM_ACTIONS
    sa_keys = np.unique(states * n_actions + actions)
    source_states = np.unique(states)
    next_only = np.setdiff1d(np.unique(next_states), source_states)
    any_state = np.unique(np.concatenate([states, next_states]))

    observed_sa_per_state = np.bincount(
        sa_keys // n_actions, minlength=NUM_STATES
    )[source_states]
    unobserved_sa_in_observed_states = int(
        np.sum(n_actions - observed_sa_per_state)
    )

    return {
        "n_transitions": int(n_transitions),
        "n_actions_per_state": int(n_actions),
        "declared_states": int(NUM_STATES),
        "unique_source_states": int(source_states.size),
        "unique_next_states": int(np.unique(next_states).size),
        "unique_states_any_role": int(any_state.size),
        "states_seen_only_as_next_state": int(next_only.size),
        "observed_state_action_pairs": int(sa_keys.size),
        "unobserved_state_action_pairs_in_observed_states": unobserved_sa_in_observed_states,
        "state_coverage_fraction": float(any_state.size / NUM_STATES),
        "state_action_coverage_fraction": float(sa_keys.size / (any_state.size * n_actions)),
        "episodes_started": int(np.count_nonzero(done) + 1),
        "terminal_transitions": int(np.count_nonzero(done)),
        "mean_reward": float(rewards.mean()),
        "max_reward_observed": float(rewards.max()),
        "treasure_reward_transitions": int(np.count_nonzero(rewards > 0)),
    }


def collect_all(
    seeds: Iterable[int] = SEEDS,
    sizes: Iterable[int] = SAMPLE_SIZES,
    save: bool = True,
) -> dict[str, Any]:
    """Collect the nested dataset of every seed and write it to disk."""
    sizes = tuple(sorted(int(s) for s in sizes))
    seeds = tuple(int(s) for s in seeds)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    index: dict[str, Any] = {
        "behaviour_policy": "uniform random over the four legal actions",
        "nested_design": (
            "one stream of max(sizes) transitions per seed; budget N is the "
            "prefix of that stream"
        ),
        "seeds": list(seeds),
        "sizes": list(sizes),
        "rng_derivation": (
            "np.random.SeedSequence(seed).spawn(2): child 0 -> environment "
            "seed, child 1 -> action generator"
        ),
        "environment": {
            "slip_prob": float(cfg.SLIP_PROB),
            "max_steps": int(cfg.MAX_STEPS),
            "start_positions": [[0, 0]],
            "rewards": {
                "goal": cfg.REWARD_GOAL,
                "treasure": cfg.REWARD_TREASURE,
                "trap": cfg.REWARD_TRAP,
                "step": cfg.REWARD_STEP,
            },
        },
        "datasets": {},
    }

    for seed in seeds:
        arrays = collect_dataset(seed, n_transitions=max(sizes))
        path = DATA_DIR / f"transitions_seed{seed}.npz"
        if save:
            np.savez_compressed(
                path,
                **{name: arrays[name] for name in FIELDS},
                env_seed=np.asarray(arrays["meta"]["env_seed"], dtype=np.int64),
            )
        entry: dict[str, Any] = {
            "file": str(path.relative_to(DATA_DIR.parent.parent.parent)).replace("\\", "/"),
            "env_seed": arrays["meta"]["env_seed"],
            "episodes_completed": arrays["meta"]["episodes_completed"],
            "budgets": {},
        }
        for n in sizes:
            entry["budgets"][str(n)] = dataset_summary(arrays, n)
        index["datasets"][str(seed)] = entry
        print(
            f"  seed {seed:>5}: {max(sizes)} transitions, "
            f"{entry['budgets'][str(max(sizes))]['unique_source_states']} source states, "
            f"{entry['budgets'][str(max(sizes))]['observed_state_action_pairs']} (s,a) pairs"
        )

    index["wall_time_s"] = round(time.perf_counter() - start, 2)
    if save:
        (DATA_DIR / "dataset_index.json").write_text(
            json.dumps(index, indent=2), encoding="utf-8"
        )
    return index


def load_dataset(seed: int, n_transitions: int | None = None) -> dict[str, np.ndarray]:
    """Load a saved dataset, optionally truncated to the first N transitions."""
    path = DATA_DIR / f"transitions_seed{seed}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run `python -m estimated_model_vi.run_all` first"
        )
    with np.load(path) as data:
        arrays = {name: np.asarray(data[name]) for name in FIELDS}
    if n_transitions is not None:
        n_transitions = int(n_transitions)
        if n_transitions > len(arrays["states"]):
            raise ValueError(
                f"budget {n_transitions} exceeds the saved stream "
                f"({len(arrays['states'])} transitions)"
            )
        arrays = {name: values[:n_transitions] for name, values in arrays.items()}
    return arrays


def dataset_path(seed: int) -> Path:
    return DATA_DIR / f"transitions_seed{seed}.npz"
