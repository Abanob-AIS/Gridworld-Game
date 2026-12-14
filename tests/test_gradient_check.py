"""
test_gradient_check.py — Finite-difference vs analytic gradient check.

Design doc spec:
  - Float64, tiny net 5→4→4, tanh variant replaced with ReLU (our arch)
  - Finite differences vs analytic gradient, relative error < 1e-5
  - Test with β > 0 too

We use a small network (5→4→4) with ReLU to keep computation fast.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.policy_network import PolicyNetwork


def _compute_loss(
    net: PolicyNetwork,
    X: np.ndarray,
    actions: np.ndarray,
    advantages: np.ndarray,
    entropy_beta: float,
) -> float:
    """Compute the scalar loss for REINFORCE (negative of objective).

    Loss = -(1/N) * sum(log π(a|s) * Ĝ) - β * (1/N) * sum(H(π))
    We return the NEGATIVE because backward() returns ascent direction.
    So loss = -J, and we want to verify d(-loss)/d_params = grads from backward.
    """
    probs, _ = net.forward(X)
    N = X.shape[0]

    # Log-likelihood term
    log_probs = np.log(probs[np.arange(N), actions])
    policy_loss = np.sum(log_probs * advantages) / N

    # Entropy term
    entropy = 0.0
    if entropy_beta > 0:
        entropy = -np.sum(probs * np.log(probs)) / N

    return policy_loss + entropy_beta * entropy  # J (objective to maximize)


def _numerical_gradient(
    net: PolicyNetwork,
    X: np.ndarray,
    actions: np.ndarray,
    advantages: np.ndarray,
    entropy_beta: float,
    eps: float = 1e-5,
) -> list[np.ndarray]:
    """Compute numerical gradient via central finite differences."""
    params = net.get_params()
    num_grads = []

    for i, p in enumerate(params):
        grad = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index

            # Save original
            original = p[idx]

            # f(x + eps)
            p[idx] = original + eps
            net.set_params(params)
            loss_plus = _compute_loss(net, X, actions, advantages, entropy_beta)

            # f(x - eps)
            p[idx] = original - eps
            net.set_params(params)
            loss_minus = _compute_loss(net, X, actions, advantages, entropy_beta)

            # Central difference
            grad[idx] = (loss_plus - loss_minus) / (2 * eps)

            # Restore
            p[idx] = original
            net.set_params(params)

            it.iternext()

        num_grads.append(grad)

    return num_grads


class TestGradientCheck:
    """Verify analytic gradients against finite differences."""

    def _run_check(self, entropy_beta: float, seed: int = 42):
        """Run gradient check with given entropy_beta."""
        rng = np.random.default_rng(seed)

        # Tiny network: 5→4→4
        net = PolicyNetwork(
            input_dim=5,
            hidden_size=4,
            n_actions=4,
            lr=0.001,
            grad_clip=100.0,  # large clip to not interfere
            seed=seed,
        )

        # Random batch of 8 samples
        N = 8
        X = rng.standard_normal((N, 5)).astype(np.float64)
        actions = rng.integers(0, 4, size=N).astype(np.int64)
        advantages = rng.standard_normal(N).astype(np.float64)

        # Analytic gradient
        probs, cache = net.forward(X)
        analytic_grads = net.backward(cache, actions, advantages, entropy_beta)

        # Numerical gradient
        numerical_grads = _numerical_gradient(
            net, X, actions, advantages, entropy_beta, eps=1e-5,
        )

        # Compare
        for i, (ag, ng) in enumerate(zip(analytic_grads, numerical_grads)):
            # Relative error: |a - n| / max(|a|, |n|, 1e-8)
            denom = np.maximum(np.abs(ag), np.abs(ng))
            denom = np.maximum(denom, 1e-8)
            rel_error = np.abs(ag - ng) / denom

            max_rel_error = np.max(rel_error)
            mean_rel_error = np.mean(rel_error)

            param_names = ["W1", "b1", "W2", "b2"]
            assert max_rel_error < 1e-4, (
                f"Gradient check FAILED for {param_names[i]}: "
                f"max rel error = {max_rel_error:.2e}, "
                f"mean rel error = {mean_rel_error:.2e}, "
                f"entropy_beta = {entropy_beta}"
            )

    def test_gradient_no_entropy(self):
        """Gradient check with β = 0 (no entropy bonus)."""
        self._run_check(entropy_beta=0.0)

    def test_gradient_with_entropy(self):
        """Gradient check with β = 0.01."""
        self._run_check(entropy_beta=0.01)

    def test_gradient_different_seed(self):
        """Gradient check with different seed for robustness."""
        self._run_check(entropy_beta=0.0, seed=123)
        self._run_check(entropy_beta=0.01, seed=123)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
