"""
policy_network.py — NumPy MLP with manual forward pass, backprop, and Adam.

Architecture: input_dim → hidden_size (ReLU) → n_actions (softmax)
Single hidden layer.  No PyTorch / autograd.

Weight init:
  - Hidden: He init (std = sqrt(2/fan_in))
  - Output: small scale (0.01)

Gradient clipping: global-norm clipping.
NaN check after each update.

Design doc reference: §3.3, §4.2.
"""
from __future__ import annotations

from typing import Any

import numpy as np

import config as cfg


class PolicyNetwork:
    """NumPy MLP for REINFORCE.

    Parameters
    ----------
    input_dim : int
        Input feature dimension.
    hidden_size : int
        Number of hidden units (ReLU activation).
    n_actions : int
        Number of output actions (softmax).
    lr : float
        Learning rate for Adam.
    beta1, beta2, adam_eps : float
        Adam optimizer parameters.
    grad_clip : float
        Max gradient global norm.
    seed : int | None
        RNG seed for weight initialization.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = cfg.RF_HIDDEN_SIZE,
        n_actions: int = cfg.NUM_ACTIONS,
        lr: float = cfg.RF_LR,
        beta1: float = cfg.RF_ADAM_BETA1,
        beta2: float = cfg.RF_ADAM_BETA2,
        adam_eps: float = cfg.RF_ADAM_EPSILON,
        grad_clip: float = cfg.RF_GRAD_CLIP,
        seed: int | None = None,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.n_actions = n_actions
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.adam_eps = adam_eps
        self.grad_clip = grad_clip

        rng = np.random.default_rng(seed)

        # He init for hidden layer
        he_std = np.sqrt(2.0 / input_dim)
        self.W1 = rng.normal(0, he_std, size=(input_dim, hidden_size)).astype(np.float64)
        self.b1 = np.zeros(hidden_size, dtype=np.float64)

        # Small-scale init for output layer
        self.W2 = rng.normal(0, 0.01, size=(hidden_size, n_actions)).astype(np.float64)
        self.b2 = np.zeros(n_actions, dtype=np.float64)

        # Adam state
        self._params = [self.W1, self.b1, self.W2, self.b2]
        self._m = [np.zeros_like(p) for p in self._params]
        self._v = [np.zeros_like(p) for p in self._params]
        self._t = 0  # Adam timestep

    # ── Forward pass ────────────────────────────────────────

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Forward pass: x → hidden (ReLU) → logits → softmax probabilities.

        Parameters
        ----------
        x : np.ndarray
            Input features, shape (input_dim,) or (batch, input_dim).

        Returns
        -------
        probs : np.ndarray
            Action probabilities, shape (n_actions,) or (batch, n_actions).
        cache : dict
            Intermediate values for backpropagation.
        """
        single = x.ndim == 1
        if single:
            x = x[np.newaxis, :]  # (1, input_dim)

        # Hidden layer
        z1 = x @ self.W1 + self.b1              # (batch, hidden)
        h1 = np.maximum(0, z1)                   # ReLU

        # Output layer
        logits = h1 @ self.W2 + self.b2          # (batch, n_actions)

        # Numerically stable softmax
        logits_max = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        # Clamp for numerical stability in log
        probs = np.clip(probs, 1e-8, 1.0 - 1e-8)

        cache = {"x": x, "z1": z1, "h1": h1, "logits": logits, "probs": probs}

        if single:
            return probs[0], cache
        return probs, cache

    # ── Backward pass ───────────────────────────────────────

    def backward(
        self,
        cache: dict[str, Any],
        actions: np.ndarray,
        advantages: np.ndarray,
        entropy_beta: float = 0.0,
    ) -> list[np.ndarray]:
        """Compute gradients of the REINFORCE loss.

        Loss = -(1/N) * sum(log π(a|s) * Ĝ) - β * (1/N) * sum(H(π))

        Parameters
        ----------
        cache : dict
            From forward pass (batch mode).
        actions : np.ndarray, shape (N,)
            Actions taken (int indices).
        advantages : np.ndarray, shape (N,)
            Normalized returns-to-go.
        entropy_beta : float
            Entropy bonus coefficient.

        Returns
        -------
        grads : list[np.ndarray]
            [dW1, db1, dW2, db2] — gradients for the NEGATIVE loss
            (we do gradient ASCENT on J, so these are the direction to add).
        """
        x = cache["x"]       # (N, input_dim)
        h1 = cache["h1"]     # (N, hidden)
        z1 = cache["z1"]     # (N, hidden)
        probs = cache["probs"]  # (N, n_actions)
        N = x.shape[0]

        # ── Policy gradient: d/d_logits of log π(a|s) * advantage ──
        # d log π(a|s) / d logits = (one_hot(a) - probs)
        one_hot_a = np.zeros_like(probs)
        one_hot_a[np.arange(N), actions] = 1.0

        # dL/d_logits from policy gradient (maximize, so positive direction)
        # = (1/N) * (one_hot - probs) * advantage[:, None]
        d_logits = (one_hot_a - probs) * advantages[:, np.newaxis] / N

        # ── Entropy bonus: d/d_logits of H(π) ──
        if entropy_beta > 0:
            # H(π) = -sum(π log π)
            # dH/d_logits = -sum_a (d π_a/d logit_j * (log π_a + 1))
            #             = -sum_a ((δ_{aj} - π_a) π_j (log π_a + 1))
            # Simplified: dH/d_logits_j = -(log π_j + 1) * π_j + sum_a π_a (log π_a +1) * π_j
            #           = π_j * (sum_a π_a (log π_a + 1) - (log π_j + 1))
            # This is more simply: dH/d_logits = -probs * (log_probs + 1) + probs * sum(probs*(log_probs+1))
            # Even simpler derivation using the softmax Jacobian:
            # dH/d_logit_j = -sum_a dπ_a/dz_j * (log π_a + 1)
            #              = -sum_a π_a(δ_{aj} - π_j)(log π_a + 1)
            # For j: = -π_j(log π_j + 1) + π_j * sum_a π_a(log π_a + 1)
            log_probs = np.log(probs)
            lp1 = log_probs + 1.0
            # mean_lp1 = sum_a π_a * (log π_a + 1) for each sample
            mean_lp1 = np.sum(probs * lp1, axis=1, keepdims=True)  # (N,1)
            dH_dlogits = probs * (mean_lp1 - lp1)  # (N, n_actions)
            d_logits += entropy_beta * dH_dlogits / N

        # ── Backprop through output layer ──
        dW2 = h1.T @ d_logits         # (hidden, n_actions)
        db2 = np.sum(d_logits, axis=0)  # (n_actions,)

        # ── Backprop through ReLU ──
        dh1 = d_logits @ self.W2.T     # (N, hidden)
        dz1 = dh1 * (z1 > 0).astype(np.float64)  # ReLU derivative

        # ── Backprop through hidden layer ──
        dW1 = x.T @ dz1               # (input_dim, hidden)
        db1 = np.sum(dz1, axis=0)      # (hidden,)

        return [dW1, db1, dW2, db2]

    # ── Adam update ─────────────────────────────────────────

    def update(self, grads: list[np.ndarray]) -> None:
        """Apply one Adam step (gradient ASCENT — grads point uphill).

        Includes global-norm gradient clipping and NaN check.
        """
        # Global-norm gradient clipping
        global_norm = np.sqrt(sum(np.sum(g ** 2) for g in grads))
        if global_norm > self.grad_clip:
            scale = self.grad_clip / (global_norm + 1e-8)
            grads = [g * scale for g in grads]

        self._t += 1
        for i, (param, grad) in enumerate(zip(self._params, grads)):
            self._m[i] = self.beta1 * self._m[i] + (1 - self.beta1) * grad
            self._v[i] = self.beta2 * self._v[i] + (1 - self.beta2) * (grad ** 2)

            m_hat = self._m[i] / (1 - self.beta1 ** self._t)
            v_hat = self._v[i] / (1 - self.beta2 ** self._t)

            # Gradient ASCENT (maximize J)
            param += self.lr * m_hat / (np.sqrt(v_hat) + self.adam_eps)

        # NaN check
        for p in self._params:
            if np.any(np.isnan(p)):
                raise RuntimeError("NaN detected in network parameters after update!")

        # Sync references (in case arrays were replaced)
        self.W1, self.b1, self.W2, self.b2 = self._params

    # ── Utility ─────────────────────────────────────────────

    def get_params(self) -> list[np.ndarray]:
        """Return a list of parameter arrays [W1, b1, W2, b2]."""
        return [p.copy() for p in self._params]

    def set_params(self, params: list[np.ndarray]) -> None:
        """Set parameters from a list [W1, b1, W2, b2]."""
        for i, p in enumerate(params):
            self._params[i][:] = p
        self.W1, self.b1, self.W2, self.b2 = self._params

    def save(self, path: str) -> None:
        """Save network weights."""
        np.savez(
            path,
            W1=self.W1, b1=self.b1,
            W2=self.W2, b2=self.b2,
        )

    def load(self, path: str) -> None:
        """Load network weights."""
        data = np.load(path)
        self.W1[:] = data["W1"]
        self.b1[:] = data["b1"]
        self.W2[:] = data["W2"]
        self.b2[:] = data["b2"]
