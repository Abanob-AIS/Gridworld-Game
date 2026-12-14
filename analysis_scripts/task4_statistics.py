"""
task4_statistics.py — Bootstrap CI and one-sample t-test for QL/RF vs VI.

Also RF onehot vs compact comparison.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from scipy import stats as sp_stats

RESULTS_DIR = PROJECT_ROOT / "experiments/results/final"

def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)

# Load data
with open(PROJECT_ROOT / "experiments/results/evaluation_results.json") as f:
    eval_results = json.load(f)

with open(RESULTS_DIR / "ablation_compact.json") as f:
    compact_results = json.load(f)

vi_mean = eval_results["ValueIteration"]["mean_return"]  # 153.69
vi_per_seed = list(eval_results["ValueIteration"]["per_seed_means"].values())

ql_policy_means = eval_results["QLearning"]["per_policy_means"]
rf_onehot_means = eval_results["REINFORCE"]["per_policy_means"]
rf_compact_means = [p["mean_return"] for p in compact_results["evaluation"]["greedy"]["per_policy"]]

print("=" * 60)
print("TASK 4: STATISTICS")
print("=" * 60)
print(f"VI mean: {vi_mean}")
print(f"QL policy means: {ql_policy_means}")
print(f"RF onehot means: {rf_onehot_means}")
print(f"RF compact means: {rf_compact_means}")

results = {}

# --- QL vs VI ---
print("\n--- QL vs VI ---")

# (i) Bootstrap 95% CI for QL mean
rng = np.random.default_rng(42)
n_boot = 10000
ql_arr = np.array(ql_policy_means)
boot_means = np.array([float(np.mean(rng.choice(ql_arr, size=len(ql_arr), replace=True)))
                        for _ in range(n_boot)])
ci_lower = float(np.percentile(boot_means, 2.5))
ci_upper = float(np.percentile(boot_means, 97.5))
ql_mean = float(np.mean(ql_arr))
vi_in_ci = ci_lower <= vi_mean <= ci_upper

print(f"  QL mean: {ql_mean:.2f}")
print(f"  Bootstrap 95% CI: [{ci_lower:.2f}, {ci_upper:.2f}]")
print(f"  VI mean ({vi_mean}) in CI: {vi_in_ci}")

# (ii) One-sample t-test: QL means vs VI mean
t_stat, p_value = sp_stats.ttest_1samp(ql_policy_means, vi_mean)
print(f"  One-sample t-test: t={t_stat:.3f}, p={p_value:.4f}")

# Bimodal groups
ql_high = [m for m in ql_policy_means if m > 145]
ql_low = [m for m in ql_policy_means if m <= 145]
print(f"  High group (n={len(ql_high)}): mean={np.mean(ql_high):.2f}")
print(f"  Low group  (n={len(ql_low)}): mean={np.mean(ql_low):.2f}")

results["ql_vs_vi"] = {
    "ql_policy_means": ql_policy_means,
    "ql_grand_mean": ql_mean,
    "vi_mean": vi_mean,
    "bootstrap_ci_95": [ci_lower, ci_upper],
    "vi_in_bootstrap_ci": vi_in_ci,
    "one_sample_ttest": {"t": float(t_stat), "p": float(p_value)},
    "bimodal_high": {"seeds": [42, 1024], "means": ql_high, "group_mean": float(np.mean(ql_high))},
    "bimodal_low": {"seeds": [123, 456, 789], "means": ql_low, "group_mean": float(np.mean(ql_low))},
    "n_limitation": "n=5 policies; QL distribution is bimodal (2 high, 3 low); tests are indicative only",
}

# --- RF (onehot) vs VI ---
print("\n--- RF (onehot) vs VI ---")
rf_oh_arr = np.array(rf_onehot_means)
boot_rf = np.array([float(np.mean(rng.choice(rf_oh_arr, size=len(rf_oh_arr), replace=True)))
                     for _ in range(n_boot)])
ci_rf_lower = float(np.percentile(boot_rf, 2.5))
ci_rf_upper = float(np.percentile(boot_rf, 97.5))
rf_oh_mean = float(np.mean(rf_oh_arr))

t_rf, p_rf = sp_stats.ttest_1samp(rf_onehot_means, vi_mean)
print(f"  RF onehot mean: {rf_oh_mean:.2f}")
print(f"  Bootstrap 95% CI: [{ci_rf_lower:.2f}, {ci_rf_upper:.2f}]")
print(f"  One-sample t-test: t={t_rf:.3f}, p={p_rf:.6f}")

results["rf_onehot_vs_vi"] = {
    "rf_policy_means": rf_onehot_means,
    "rf_grand_mean": rf_oh_mean,
    "vi_mean": vi_mean,
    "bootstrap_ci_95": [ci_rf_lower, ci_rf_upper],
    "one_sample_ttest": {"t": float(t_rf), "p": float(p_rf)},
}

# --- RF onehot vs RF compact ---
print("\n--- RF onehot vs RF compact ---")
t_rc, p_rc = sp_stats.ttest_ind(rf_onehot_means, rf_compact_means, equal_var=False)
rf_co_mean = float(np.mean(rf_compact_means))
print(f"  RF onehot mean: {rf_oh_mean:.2f}, RF compact mean: {rf_co_mean:.2f}")
print(f"  Welch t-test: t={t_rc:.3f}, p={p_rc:.4f}")

results["rf_onehot_vs_compact"] = {
    "onehot_means": rf_onehot_means,
    "compact_means": rf_compact_means,
    "onehot_grand_mean": rf_oh_mean,
    "compact_grand_mean": rf_co_mean,
    "welch_ttest": {"t": float(t_rc), "p": float(p_rc)},
    "significant_at_005": p_rc < 0.05,
}

save_json(results, RESULTS_DIR / "statistics.json")

print("\n" + "=" * 60)
print("TASK 4 COMPLETE")
print(f"Results: {RESULTS_DIR / 'statistics.json'}")
print("=" * 60)
