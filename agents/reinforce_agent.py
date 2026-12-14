"""
reinforce_agent.py — REINFORCE (policy gradient) agent using NumPy MLP.

Monte-Carlo policy gradient with batch return normalization.
No bootstrapping (uses full returns-to-go from observed trajectory).

Design doc reference: §3.3.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg
from agents.base_agent import BaseAgent
from agents.policy_network import PolicyNetwork
from environment.game_env import TreasureHunterEnv
from environment.grid_map import NUM_STATES


def _encode_state(
    env: TreasureHunterEnv,
    state_idx: int,
    encoding: str = "onehot",
) -> np.ndarray:
    """Encode a state index into a feature vector.

    Parameters
    ----------
    env : TreasureHunterEnv
    state_idx : int
    encoding : str
        "onehot" → 105-dim; "compact" → 7-dim.
    """
    (row, col), tmask = env.index_to_state(state_idx)

    if encoding == "onehot":
        pos_vec = np.zeros(cfg.GRID_SIZE * cfg.GRID_SIZE, dtype=np.float64)
        pos_vec[row * cfg.GRID_SIZE + col] = 1.0
        t_bits = np.array(
            [(tmask >> i) & 1 for i in range(cfg.NUM_TREASURES)],
            dtype=np.float64,
        )
        return np.concatenate([pos_vec, t_bits])

    elif encoding == "compact":
        return np.array(
            [
                row / (cfg.GRID_SIZE - 1),
                col / (cfg.GRID_SIZE - 1),
            ]
            + [(tmask >> i) & 1 for i in range(cfg.NUM_TREASURES)],
            dtype=np.float64,
        )

    raise ValueError(f"Unknown encoding: {encoding!r}")


class ReinforceAgent(BaseAgent):
    """REINFORCE agent with NumPy MLP.

    Parameters
    ----------
    input_dim : int
        Feature dimension (105 for onehot, 7 for compact).
    encoding : str
        "onehot" or "compact".
    hidden_size : int
        Hidden layer size.
    lr : float
        Adam learning rate.
    gamma : float
        Discount factor.
    entropy_beta : float
        Entropy bonus coefficient (0 = no bonus).
    batch_episodes : int
        Number of episodes per gradient update.
    normalize : str
        "batch" or "per_episode".
    grad_clip : float
        Max gradient global norm.
    seed : int | None
        RNG seed (weight init + action sampling).
    """

    def __init__(
        self,
        input_dim: int = cfg.RF_INPUT_DIM_ONEHOT,
        encoding: str = cfg.RF_STATE_ENCODING,
        hidden_size: int = cfg.RF_HIDDEN_SIZE,
        lr: float = cfg.RF_LR,
        gamma: float = cfg.RF_GAMMA,
        entropy_beta: float = cfg.RF_ENTROPY_BETA,
        batch_episodes: int = cfg.RF_BATCH_EPISODES,
        normalize: str = cfg.RF_NORMALIZE,
        grad_clip: float = cfg.RF_GRAD_CLIP,
        seed: int | None = None,
    ) -> None:
        self.encoding = encoding
        self.gamma = gamma
        self.entropy_beta = entropy_beta
        self.batch_episodes = batch_episodes
        self.normalize = normalize
        self.input_dim = input_dim

        # Separate RNG for action sampling
        self._rng = np.random.default_rng(seed)

        # Build network with separate seed for weight init
        # Derive weight seed from agent seed
        weight_seed = seed if seed is not None else None
        self.network = PolicyNetwork(
            input_dim=input_dim,
            hidden_size=hidden_size,
            n_actions=cfg.NUM_ACTIONS,
            lr=lr,
            grad_clip=grad_clip,
            seed=weight_seed,
        )

        # Training logs
        self.episode_returns: list[float] = []
        self.episode_lengths: list[int] = []
        self.episode_treasures: list[int] = []
        self.cumulative_steps: list[int] = []
        self.wall_time: float = 0.0
        self._total_steps: int = 0

    # ── Training ────────────────────────────────────────────

    def train(
        self,
        env: TreasureHunterEnv,
        num_episodes: int = cfg.RF_NUM_EPISODES,
    ) -> None:
        """Train the REINFORCE agent for *num_episodes* episodes.

        Uses batch return normalization: accumulates batch_episodes,
        then normalizes all returns across the batch before computing
        the gradient.
        """
        t0 = time.perf_counter()

        batch_states: list[np.ndarray] = []
        batch_actions: list[int] = []
        batch_returns: list[float] = []
        batch_ep_count = 0

        for ep in range(num_episodes):
            # ── Collect one episode ──
            s = env.reset()
            ep_states: list[np.ndarray] = []
            ep_actions: list[int] = []
            ep_rewards: list[float] = []
            ep_treasures = 0

            done = False
            while not done:
                x = _encode_state(env, s, self.encoding)
                probs, _ = self.network.forward(x)

                # Sample action
                a = int(self._rng.choice(cfg.NUM_ACTIONS, p=probs))

                ep_states.append(x)
                ep_actions.append(a)

                s_next, reward, done, info = env.step(a)
                ep_rewards.append(reward)
                self._total_steps += 1

                if reward == cfg.REWARD_TREASURE:
                    ep_treasures += 1

                s = s_next

            # ── Compute returns-to-go ──
            T = len(ep_rewards)
            returns = np.zeros(T, dtype=np.float64)
            G = 0.0
            for t in range(T - 1, -1, -1):
                G = ep_rewards[t] + self.gamma * G
                returns[t] = G

            # Accumulate into batch
            batch_states.extend(ep_states)
            batch_actions.extend(ep_actions)
            batch_returns.extend(returns.tolist())
            batch_ep_count += 1

            # Log
            ep_return = sum(ep_rewards)
            self.episode_returns.append(ep_return)
            self.episode_lengths.append(T)
            self.episode_treasures.append(ep_treasures)
            self.cumulative_steps.append(self._total_steps)

            # ── Batch update ──
            if batch_ep_count >= self.batch_episodes:
                self._batch_update(batch_states, batch_actions, batch_returns)
                batch_states = []
                batch_actions = []
                batch_returns = []
                batch_ep_count = 0

        # Handle remaining episodes in partial batch
        if batch_ep_count > 0:
            self._batch_update(batch_states, batch_actions, batch_returns)

        self.wall_time += time.perf_counter() - t0

    def _batch_update(
        self,
        states: list[np.ndarray],
        actions: list[int],
        returns: list[float],
    ) -> None:
        """Normalize returns and perform one gradient update."""
        X = np.array(states)                # (N, input_dim)
        A = np.array(actions, dtype=np.int64)  # (N,)
        G = np.array(returns, dtype=np.float64)  # (N,)

        # Batch return normalization
        if self.normalize == "batch":
            g_mean = np.mean(G)
            g_std = np.std(G)
            G = (G - g_mean) / (g_std + cfg.RF_NORM_EPSILON)
        # per_episode normalization is handled differently (not default)

        # Forward pass (batch)
        probs, cache = self.network.forward(X)

        # Backward pass
        grads = self.network.backward(cache, A, G, self.entropy_beta)

        # Update
        self.network.update(grads)

    # ── BaseAgent interface ─────────────────────────────────

    def select_action(self, state: int, greedy: bool = False, env: TreasureHunterEnv | None = None) -> int:
        """Select an action from the policy.

        greedy=True → argmax (for evaluation).
        greedy=False → sample from π(·|s).

        Note: requires env to encode the state. If env is None,
        raises an error (this agent needs the env for state encoding).
        """
        if env is None:
            raise ValueError("ReinforceAgent.select_action requires env for state encoding")

        x = _encode_state(env, state, self.encoding)
        probs, _ = self.network.forward(x)

        if greedy:
            # Tie-break: lowest index
            max_p = np.max(probs)
            tied = np.where(probs >= max_p - 1e-9)[0]
            return int(tied[0])

        return int(self._rng.choice(cfg.NUM_ACTIONS, p=probs))

    def get_policy(self) -> PolicyNetwork:
        """Return the policy network."""
        return self.network

    def save(self, path: Path) -> None:
        """Save network weights and training logs."""
        path = Path(path)
        self.network.save(str(path.with_suffix(".npz")))
        # Save logs separately
        log_path = path.with_suffix(".logs.npz")
        np.savez(
            log_path,
            episode_returns=np.array(self.episode_returns),
            episode_lengths=np.array(self.episode_lengths),
            episode_treasures=np.array(self.episode_treasures),
            cumulative_steps=np.array(self.cumulative_steps),
            wall_time=self.wall_time,
        )

    def load(self, path: Path) -> None:
        """Load network weights."""
        path = Path(path)
        self.network.load(str(path.with_suffix(".npz")))
        log_path = path.with_suffix(".logs.npz")
        if log_path.exists():
            data = np.load(log_path)
            self.episode_returns = data["episode_returns"].tolist()
            self.episode_lengths = data["episode_lengths"].tolist()
            if "wall_time" in data:
                self.wall_time = float(data["wall_time"])
