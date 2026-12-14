"""Check actual max relative gradient error for REINFORCE gradient check."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from agents.policy_network import PolicyNetwork

def _compute_loss(net, X, actions, advantages, entropy_beta):
    probs, _ = net.forward(X)
    N = X.shape[0]
    log_probs = np.log(probs[np.arange(N), actions])
    policy_loss = np.sum(log_probs * advantages) / N
    entropy = 0.0
    if entropy_beta > 0:
        entropy = -np.sum(probs * np.log(probs)) / N
    return policy_loss + entropy_beta * entropy

def _numerical_gradient(net, X, actions, advantages, entropy_beta, eps=1e-5):
    params = net.get_params()
    num_grads = []
    for i, p in enumerate(params):
        grad = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            original = p[idx]
            p[idx] = original + eps
            net.set_params(params)
            loss_plus = _compute_loss(net, X, actions, advantages, entropy_beta)
            p[idx] = original - eps
            net.set_params(params)
            loss_minus = _compute_loss(net, X, actions, advantages, entropy_beta)
            grad[idx] = (loss_plus - loss_minus) / (2 * eps)
            p[idx] = original
            net.set_params(params)
            it.iternext()
        num_grads.append(grad)
    return num_grads

def run_check(entropy_beta, seed=42):
    rng = np.random.default_rng(seed)
    net = PolicyNetwork(input_dim=5, hidden_size=4, n_actions=4, lr=0.001, grad_clip=100.0, seed=seed)
    N = 8
    X = rng.standard_normal((N, 5)).astype(np.float64)
    actions = rng.integers(0, 4, size=N).astype(np.int64)
    advantages = rng.standard_normal(N).astype(np.float64)

    probs, cache = net.forward(X)
    analytic_grads = net.backward(cache, actions, advantages, entropy_beta)
    numerical_grads = _numerical_gradient(net, X, actions, advantages, entropy_beta)

    max_rel_err = 0.0
    param_names = ["W1", "b1", "W2", "b2"]
    for i, (ag, ng) in enumerate(zip(analytic_grads, numerical_grads)):
        denom = np.maximum(np.abs(ag), np.abs(ng))
        denom = np.maximum(denom, 1e-8)
        rel_error = np.abs(ag - ng) / denom
        mre = np.max(rel_error)
        print(f"  {param_names[i]}: max relative error = {mre:.2e}")
        max_rel_err = max(max_rel_err, mre)
    return max_rel_err

print("=== Gradient check with entropy_beta=0 ===")
err0 = run_check(entropy_beta=0.0)
print(f"  Overall max relative error: {err0:.2e}")

print("=== Gradient check with entropy_beta=0.01 ===")
err1 = run_check(entropy_beta=0.01)
print(f"  Overall max relative error: {err1:.2e}")

global_max = max(err0, err1)
print(f"\nGlobal max relative error across both: {global_max:.2e}")
if global_max < 1e-5:
    print("RECOMMENDATION: Tighten test tolerance from 1e-4 to 1e-5")
elif global_max < 1e-4:
    print("RECOMMENDATION: Keep test tolerance at 1e-4 (errors between 1e-5 and 1e-4)")
else:
    print("WARNING: Gradient error exceeds 1e-4!")
