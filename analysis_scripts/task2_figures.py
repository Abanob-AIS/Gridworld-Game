"""
task2_figures.py — Generate all missing and updated figures.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from visualization.figure_utils import save_figure

RESULTS_DIR = PROJECT_ROOT / "experiments/results"
FINAL_DIR = RESULTS_DIR / "final"
FIGURES_DIR = PROJECT_ROOT / "experiments/figures"
CHECKPOINTS_DIR = PROJECT_ROOT / "experiments/checkpoints"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load data
with open(RESULTS_DIR / "evaluation_results.json") as f:
    eval_results = json.load(f)
with open(FINAL_DIR / "ablation_compact.json") as f:
    compact_results = json.load(f)
with open(RESULTS_DIR / "audit" / "section2_main_results.json") as f:
    audit_results = json.load(f)

# ══════════════════════════════════════════════════════════════
# FIGURE 1: BOX PLOT of per-episode evaluation returns
# ══════════════════════════════════════════════════════════════
print("Generating box plot...")

# Collect per-episode returns for each method
from agents.value_iteration import ValueIterationAgent
from agents.q_learning import QLearningAgent
from agents.reinforce_agent import ReinforceAgent
from environment.game_env import TreasureHunterEnv

def collect_returns(agent, is_rf=False, greedy=True):
    all_ret = []
    for seed in cfg.EVAL_SEEDS:
        for ep in range(cfg.EVAL_EPISODES):
            env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, max_steps=cfg.MAX_STEPS, seed=seed*10000+ep)
            s = env.reset(); r_tot = 0.0; done = False
            while not done:
                if is_rf:
                    a = agent.select_action(s, greedy=greedy, env=env)
                else:
                    a = agent.select_action(s, greedy=True)
                s, r, done, info = env.step(a); r_tot += r
            all_ret.append(r_tot)
    return all_ret

# VI
vi_env = TreasureHunterEnv(slip_prob=cfg.SLIP_PROB, seed=0)
vi_agent = ValueIterationAgent(vi_env); vi_agent.load(CHECKPOINTS_DIR / "vi_stochastic.npz")
vi_returns = collect_returns(vi_agent)

# QL per-seed
ql_per_seed_returns = {}
ql_all_returns = []
for seed in cfg.TRAINING_SEEDS:
    agent = QLearningAgent(seed=seed); agent.load(CHECKPOINTS_DIR / f"ql_seed{seed}.npz")
    ret = collect_returns(agent)
    ql_per_seed_returns[seed] = ret
    ql_all_returns.extend(ret)

# RF greedy
rf_all_returns = []
for seed in cfg.TRAINING_SEEDS:
    agent = ReinforceAgent(seed=seed); agent.load(CHECKPOINTS_DIR / f"rf_seed{seed}")
    ret = collect_returns(agent, is_rf=True)
    rf_all_returns.extend(ret)

fig, ax = plt.subplots(1, 1, figsize=(14, 6))
bp_data = [vi_returns] + [ql_per_seed_returns[s] for s in cfg.TRAINING_SEEDS] + [ql_all_returns, rf_all_returns]
bp_labels = [f"VI\n(n=500)"] + [f"QL s{s}\n(n=500)" for s in cfg.TRAINING_SEEDS] + [f"QL all\n(n=2500)", f"RF greedy\n(n=2500)"]
bp = ax.boxplot(bp_data, labels=bp_labels, patch_artist=True, showmeans=True,
                meanprops=dict(marker='D', markerfacecolor='red', markersize=5))
colors = ['#4CAF50'] + ['#2196F3']*5 + ['#2196F3', '#FF9800']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color); patch.set_alpha(0.6)
ax.set_ylabel("Undiscounted Return")
ax.set_title("Per-Episode Return Distribution (Greedy Evaluation, SLIP_PROB=0.1)")
ax.axhline(y=np.mean(vi_returns), color='green', linestyle='--', alpha=0.5, label=f"VI mean={np.mean(vi_returns):.1f}")
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
save_figure(fig, "boxplot_returns")

# ══════════════════════════════════════════════════════════════
# FIGURE 2: SAMPLE EFFICIENCY PLOT
# ══════════════════════════════════════════════════════════════
print("Generating sample efficiency plot...")

vi_ref = eval_results["ValueIteration"]["mean_return"]
threshold = cfg.SAMPLE_EFFICIENCY_THRESHOLD * vi_ref

fig, ax = plt.subplots(figsize=(12, 6))
window = 100

# QL curves
for seed in cfg.TRAINING_SEEDS:
    data = np.load(CHECKPOINTS_DIR / f"ql_seed{seed}.npz")
    ret = data["episode_returns"]
    ma = np.convolve(ret, np.ones(window)/window, mode='valid')
    ax.plot(range(window-1, len(ret)), ma, alpha=0.4, color='blue', linewidth=0.8)

# QL mean curve
ql_all_curves = []
for seed in cfg.TRAINING_SEEDS:
    data = np.load(CHECKPOINTS_DIR / f"ql_seed{seed}.npz")
    ret = data["episode_returns"]
    ma = np.convolve(ret, np.ones(window)/window, mode='valid')
    ql_all_curves.append(ma)
ql_mean_curve = np.mean(ql_all_curves, axis=0)
ax.plot(range(window-1, window-1+len(ql_mean_curve)), ql_mean_curve, color='blue', linewidth=2, label='QL (mean)')

# RF curves
for seed in cfg.TRAINING_SEEDS:
    data = np.load(CHECKPOINTS_DIR / f"rf_seed{seed}.logs.npz")
    ret = data["episode_returns"]
    ma = np.convolve(ret, np.ones(window)/window, mode='valid')
    ax.plot(range(window-1, len(ret)), ma, alpha=0.4, color='orange', linewidth=0.8)

# RF mean curve
rf_all_curves = []
for seed in cfg.TRAINING_SEEDS:
    data = np.load(CHECKPOINTS_DIR / f"rf_seed{seed}.logs.npz")
    ret = data["episode_returns"]
    ma = np.convolve(ret, np.ones(window)/window, mode='valid')
    rf_all_curves.append(ma)
rf_mean_curve = np.mean(rf_all_curves, axis=0)
ax.plot(range(window-1, window-1+len(rf_mean_curve)), rf_mean_curve, color='orange', linewidth=2, label='RF onehot (mean)')

# Threshold
ax.axhline(y=threshold, color='red', linestyle='--', linewidth=1.5, label=f'90% VI = {threshold:.1f}')
ax.axhline(y=vi_ref, color='green', linestyle=':', linewidth=1, label=f'VI mean = {vi_ref:.1f}')

# Crossing markers
from evaluation.metrics import sample_efficiency
for seed in cfg.TRAINING_SEEDS:
    data = np.load(CHECKPOINTS_DIR / f"ql_seed{seed}.npz")
    se = sample_efficiency(data["episode_returns"].tolist(), data["cumulative_steps"].tolist(), vi_ref)
    if se["episode_reached"]:
        ep = se["episode_reached"]
        ax.axvline(x=ep, color='blue', alpha=0.2, linewidth=0.5)
        ax.plot(ep, threshold, 'bv', markersize=5)

ax.set_xlabel("Episode")
ax.set_ylabel("MA(100) Return")
ax.set_title("Sample Efficiency: MA(100) Training Return vs Episode")
ax.legend(loc='lower right')
ax.grid(alpha=0.3)
plt.tight_layout()
save_figure(fig, "sample_efficiency")

# ══════════════════════════════════════════════════════════════
# FIGURE 3: PER-TREASURE FREQUENCY CHART
# ══════════════════════════════════════════════════════════════
print("Generating per-treasure frequency chart...")

with open(RESULTS_DIR / "audit" / "section3_treasures.json") as f:
    treasure_data = json.load(f)

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(5)
width = 0.15

methods = [
    ("VI", treasure_data["VI"]["per_treasure_freq"], '#4CAF50'),
    ("QL s42/1024\n(T0+T1+T2+T4)", treasure_data["QL_seed42"]["per_treasure_freq"], '#2196F3'),
    ("QL s123\n(T2+T3+T4)", treasure_data["QL_seed123"]["per_treasure_freq"], '#1565C0'),
    ("RF onehot", treasure_data["RF_seed123"]["per_treasure_freq"], '#FF9800'),
]

for i, (name, freq, color) in enumerate(methods):
    ax.bar(x + i*width, freq, width, label=name, color=color, alpha=0.8)

ax.set_xticks(x + width*1.5)
ax.set_xticklabels([f"T{i}\n{cfg.GRID_SIZE}" for i in range(5)])
# Fix labels to show positions
positions = ["(1,5)", "(3,9)", "(4,1)", "(8,1)", "(8,7)"]
ax.set_xticklabels([f"T{i}\n{positions[i]}" for i in range(5)])
ax.set_ylabel("Collection Frequency")
ax.set_title("Per-Treasure Collection Frequency by Method (Greedy Eval, SLIP_PROB=0.1)")
ax.legend()
ax.set_ylim(0, 1.1)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
save_figure(fig, "per_treasure_freq")

# ══════════════════════════════════════════════════════════════
# FIGURE 4: ABLATION COMPARISON (training curves + bar chart)
# ══════════════════════════════════════════════════════════════
print("Generating ablation comparison figure...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Training curves: onehot vs compact
for seed in cfg.TRAINING_SEEDS:
    data = np.load(CHECKPOINTS_DIR / f"rf_seed{seed}.logs.npz")
    ret = data["episode_returns"]
    ma = np.convolve(ret, np.ones(window)/window, mode='valid')
    ax1.plot(range(window-1, len(ret)), ma, alpha=0.3, color='blue', linewidth=0.8)

    data_c = np.load(CHECKPOINTS_DIR / f"rf_compact_seed{seed}.logs.npz")
    ret_c = data_c["episode_returns"]
    ma_c = np.convolve(ret_c, np.ones(window)/window, mode='valid')
    ax1.plot(range(window-1, len(ret_c)), ma_c, alpha=0.3, color='red', linewidth=0.8)

# Mean curves
oh_curves = []
co_curves = []
for seed in cfg.TRAINING_SEEDS:
    d1 = np.load(CHECKPOINTS_DIR / f"rf_seed{seed}.logs.npz")["episode_returns"]
    d2 = np.load(CHECKPOINTS_DIR / f"rf_compact_seed{seed}.logs.npz")["episode_returns"]
    oh_curves.append(np.convolve(d1, np.ones(window)/window, mode='valid'))
    co_curves.append(np.convolve(d2, np.ones(window)/window, mode='valid'))

min_len = min(len(c) for c in oh_curves + co_curves)
oh_mean = np.mean([c[:min_len] for c in oh_curves], axis=0)
oh_std = np.std([c[:min_len] for c in oh_curves], axis=0)
co_mean = np.mean([c[:min_len] for c in co_curves], axis=0)
co_std = np.std([c[:min_len] for c in co_curves], axis=0)

episodes = range(window-1, window-1+min_len)
ax1.plot(episodes, oh_mean, color='blue', linewidth=2, label='One-hot (105-dim)')
ax1.fill_between(episodes, oh_mean-oh_std, oh_mean+oh_std, alpha=0.15, color='blue')
ax1.plot(episodes, co_mean, color='red', linewidth=2, label='Compact (7-dim)')
ax1.fill_between(episodes, co_mean-co_std, co_mean+co_std, alpha=0.15, color='red')
ax1.set_xlabel("Episode")
ax1.set_ylabel("MA(100) Return")
ax1.set_title("Training Curves: One-hot vs Compact Encoding")
ax1.legend()
ax1.grid(alpha=0.3)

# Bar chart
oh_means = eval_results["REINFORCE"]["per_policy_means"]
co_means = [p["mean_return"] for p in compact_results["evaluation"]["greedy"]["per_policy"]]
x_pos = [0, 1]
ax2.bar(x_pos, [np.mean(oh_means), np.mean(co_means)],
        yerr=[np.std(oh_means), np.std(co_means)],
        color=['blue', 'red'], alpha=0.7, capsize=5, width=0.6)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(['One-hot\n(105-dim)', 'Compact\n(7-dim)'])
ax2.set_ylabel("Mean Return (± std across 5 policies)")
ax2.set_title("Evaluation Return: One-hot vs Compact")
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
save_figure(fig, "ablation_comparison")

# ══════════════════════════════════════════════════════════════
# FIGURE 5: ENTROPY vs UPDATE (if Task 5 data available)
# ══════════════════════════════════════════════════════════════
instr_path = FINAL_DIR / "rf_instrumented" / "instrumented_results.json"
if instr_path.exists():
    print("Generating entropy plot...")
    with open(instr_path) as f:
        instr_data = json.load(f)
    if instr_data.get("reproducibility_passed"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        for seed in cfg.TRAINING_SEEDS:
            key = f"seed_{seed}"
            npz_path = FINAL_DIR / "rf_instrumented" / f"rf_instrumented_seed{seed}.npz"
            if npz_path.exists():
                d = np.load(npz_path)
                entropies = d["entropies"]
                norms = d["norms"]
                ax1.plot(entropies, alpha=0.6, linewidth=0.8, label=f"seed {seed}")
                ax2.plot(norms, alpha=0.6, linewidth=0.8, label=f"seed {seed}")
        ax1.set_xlabel("Gradient Update #")
        ax1.set_ylabel("Mean Policy Entropy (nats)")
        ax1.set_title("Policy Entropy per Update")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)
        ax2.set_xlabel("Gradient Update #")
        ax2.set_ylabel("Pre-clip Gradient Norm")
        ax2.set_title("Gradient Norm per Update")
        ax2.axhline(y=cfg.RF_GRAD_CLIP, color='red', linestyle='--', label=f'Clip threshold={cfg.RF_GRAD_CLIP}')
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3)
        plt.tight_layout()
        save_figure(fig, "entropy_and_gradnorm")
else:
    print("Skipping entropy plot (Task 5 not yet complete)")

# ══════════════════════════════════════════════════════════════
# CAPTIONS
# ══════════════════════════════════════════════════════════════
captions = """# Figure Captions

## boxplot_returns.png
Per-episode undiscounted return distribution for each method under greedy evaluation with SLIP_PROB=0.1. VI: 1 policy × 500 episodes. QL: 5 policies × 500 episodes each (one box per seed + pooled). RF: 5 policies × 500 episodes pooled. Red diamonds indicate means. QL seeds 42 and 1024 achieve VI-level returns; seeds 123, 456, 789 converge to a lower strategy.

## sample_efficiency.png
MA(100) training return vs episode for Q-Learning (blue) and REINFORCE (orange). Thin lines: individual seeds. Thick line: mean across 5 seeds. Red dashed: 90% of VI mean (138.3). Blue triangles: first crossing per QL seed. REINFORCE never crosses the threshold within 5000 episodes. Smoothing window: 100 episodes.

## per_treasure_freq.png
Collection frequency of each treasure T0–T4 by method under greedy evaluation (SLIP_PROB=0.1). VI collects T0, T1, T2, T4 almost always (T3 at 5%). QL seeds 42/1024 follow the VI strategy; QL seed 123 (representative of 123/456/789) collects T2+T3+T4 instead. RF collects mainly T2 and T4.

## ablation_comparison.png
Left: MA(100) training return curves for one-hot (105-dim, blue) and compact (7-dim, red) REINFORCE encoding. Thin lines: individual seeds. Thick lines: mean across 5 seeds. Shaded band: ±1 std. Right: Final evaluation return (mean ± std across 5 policies). One-hot dramatically outperforms compact (119.7 vs 23.1).

## entropy_and_gradnorm.png
Left: Mean policy entropy (nats) per gradient update for each seed. Right: Pre-clip gradient global norm per update. Red dashed line: clipping threshold (1.0).
"""
with open(FIGURES_DIR / "captions.md", "w") as f:
    f.write(captions)
print("Saved captions.md")

print("\n" + "=" * 60)
print("TASK 2 COMPLETE")
print("=" * 60)
