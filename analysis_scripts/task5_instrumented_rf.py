"""
task5_instrumented_rf.py — REINFORCE with per-update instrumentation.

Adds logging of: mean policy entropy, pre-clip gradient norm, clip flag, NaN flag.
Does NOT alter any computation or consume any RNG.
Re-runs all 5 seeds and verifies exact reproducibility against saved results.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import config as cfg
from agents.policy_network import PolicyNetwork
from agents.reinforce_agent import ReinforceAgent, _encode_state
from environment.game_env import TreasureHunterEnv

RESULTS_DIR = PROJECT_ROOT / "experiments/results/final/rf_instrumented"
CHECKPOINTS_DIR = PROJECT_ROOT / "experiments/checkpoints"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)

class InstrumentedReinforceAgent(ReinforceAgent):
    """REINFORCE with per-update logging. Computation is IDENTICAL to base class."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.update_logs = []  # per-update: entropy, pre_clip_norm, clipped, nan

    def _batch_update(self, states, actions, returns):
        """Override to log metrics WITHOUT altering computation."""
        X = np.array(states)
        A = np.array(actions, dtype=np.int64)
        G = np.array(returns, dtype=np.float64)

        # Normalize (same as base class)
        if self.normalize == "batch":
            g_mean = np.mean(G)
            g_std = np.std(G)
            G = (G - g_mean) / (g_std + cfg.RF_NORM_EPSILON)

        # Forward pass
        probs, cache = self.network.forward(X)

        # --- INSTRUMENTATION: compute entropy from probs (read-only) ---
        log_probs = np.log(np.clip(probs, 1e-8, 1.0))
        per_step_entropy = -np.sum(probs * log_probs, axis=1)
        mean_entropy = float(np.mean(per_step_entropy))

        # Backward pass
        grads = self.network.backward(cache, A, G, self.entropy_beta)

        # --- INSTRUMENTATION: pre-clip gradient norm (read-only) ---
        pre_clip_norm = float(np.sqrt(sum(np.sum(g**2) for g in grads)))
        clipped = pre_clip_norm > self.network.grad_clip

        # Update (same as base class)
        self.network.update(grads)

        # --- INSTRUMENTATION: NaN check (read-only) ---
        has_nan = any(np.any(np.isnan(p)) for p in self.network._params)

        self.update_logs.append({
            "mean_entropy": mean_entropy,
            "pre_clip_norm": pre_clip_norm,
            "clipped": bool(clipped),
            "has_nan": bool(has_nan),
        })


print("=" * 60)
print("TASK 5: REINFORCE INSTRUMENTED RE-RUN")
print("=" * 60)

# Load saved training returns for reproducibility check
all_results = {}
reproducibility_passed = True

for seed in cfg.TRAINING_SEEDS:
    print(f"\n--- Seed {seed} ---")

    # Load saved returns
    saved_logs = np.load(CHECKPOINTS_DIR / f"rf_seed{seed}.logs.npz")
    saved_returns = saved_logs["episode_returns"]

    # Re-run with instrumentation
    env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=seed)
    agent = InstrumentedReinforceAgent(
        input_dim=cfg.RF_INPUT_DIM_ONEHOT,
        encoding="onehot",
        hidden_size=cfg.RF_HIDDEN_SIZE,
        lr=0.001,
        gamma=cfg.RF_GAMMA,
        entropy_beta=0.01,  # C2 config
        batch_episodes=10,
        seed=seed,
    )

    t0 = time.perf_counter()
    agent.train(env, num_episodes=cfg.RF_NUM_EPISODES)
    wall_time = time.perf_counter() - t0

    # Reproducibility check
    new_returns = np.array(agent.episode_returns)
    max_diff = float(np.max(np.abs(new_returns - saved_returns)))
    reproduces = max_diff < 1e-9

    print(f"  Wall time: {wall_time:.1f}s")
    print(f"  Max return diff from saved: {max_diff:.2e}")
    print(f"  Reproduces: {'YES' if reproduces else 'NO - STOP CONDITION 2'}")

    if not reproduces:
        reproducibility_passed = False
        print("  *** STOP CONDITION 2: Reproducibility check FAILED ***")
        print("  Discarding instrumented run. Keeping original results.")
        all_results[f"seed_{seed}"] = {
            "seed": seed,
            "reproducibility": False,
            "max_diff": max_diff,
        }
        break

    # Extract instrumentation data
    logs = agent.update_logs
    n_updates = len(logs)
    entropies = [l["mean_entropy"] for l in logs]
    norms = [l["pre_clip_norm"] for l in logs]
    clipped_flags = [l["clipped"] for l in logs]
    nan_flags = [l["has_nan"] for l in logs]

    frac_clipped = sum(clipped_flags) / n_updates
    nan_count = sum(nan_flags)

    # Entropy at key updates
    entropy_at = {}
    for u in [1, 50, 250, 500]:
        if u <= n_updates:
            entropy_at[str(u)] = entropies[u-1]

    # MA(100) for still-rising check
    returns = agent.episode_returns
    ma100_last500 = float(np.mean(returns[-500:]))
    ma100_prev500 = float(np.mean(returns[-1000:-500])) if len(returns) >= 1000 else None
    within_window_std_last500 = float(np.std(returns[-500:]))
    within_window_std_prev500 = float(np.std(returns[-1000:-500])) if len(returns) >= 1000 else None

    all_results[f"seed_{seed}"] = {
        "seed": seed,
        "reproducibility": True,
        "max_diff": max_diff,
        "wall_time_s": round(wall_time, 4),
        "n_updates": n_updates,
        "entropy_at_updates": entropy_at,
        "entropy_first10_mean": float(np.mean(entropies[:10])),
        "entropy_last10_mean": float(np.mean(entropies[-10:])),
        "entropy_min": float(np.min(entropies)),
        "entropy_max": float(np.max(entropies)),
        "pre_clip_norm_mean": float(np.mean(norms)),
        "pre_clip_norm_max": float(np.max(norms)),
        "pre_clip_norm_std": float(np.std(norms)),
        "frac_clipped": frac_clipped,
        "nan_count": nan_count,
        "ma100_last500": ma100_last500,
        "ma100_prev500": ma100_prev500,
        "diff_last_vs_prev": ma100_last500 - ma100_prev500 if ma100_prev500 is not None else None,
        "within_std_last500": within_window_std_last500,
        "within_std_prev500": within_window_std_prev500,
        "all_entropies": entropies,
        "all_norms": norms,
    }

    print(f"  Updates: {n_updates}")
    print(f"  Entropy at u=1: {entropy_at.get('1','?'):.4f}, u=500: {entropy_at.get('500','?'):.4f}")
    print(f"  Frac clipped: {frac_clipped:.3f}")
    print(f"  NaN count: {nan_count}")
    print(f"  Still rising: last500={ma100_last500:.2f}, prev500={ma100_prev500:.2f}, "
          f"diff={ma100_last500 - (ma100_prev500 or 0):.2f}")

all_results["reproducibility_passed"] = reproducibility_passed

# Save (without the full entropy/norm arrays for the JSON, save those as npz)
json_results = {}
for k, v in all_results.items():
    if isinstance(v, dict):
        json_results[k] = {kk: vv for kk, vv in v.items()
                           if kk not in ("all_entropies", "all_norms")}
    else:
        json_results[k] = v

save_json(json_results, RESULTS_DIR / "instrumented_results.json")

# Save full arrays for plotting
if reproducibility_passed:
    for seed in cfg.TRAINING_SEEDS:
        key = f"seed_{seed}"
        if key in all_results and isinstance(all_results[key], dict) and "all_entropies" in all_results[key]:
            np.savez(RESULTS_DIR / f"rf_instrumented_seed{seed}.npz",
                     entropies=np.array(all_results[key]["all_entropies"]),
                     norms=np.array(all_results[key]["all_norms"]))

print("\n" + "=" * 60)
print(f"TASK 5 COMPLETE. Reproducibility: {'PASSED' if reproducibility_passed else 'FAILED'}")
print(f"Results: {RESULTS_DIR}")
print("=" * 60)
