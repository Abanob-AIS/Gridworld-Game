# Figure Captions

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
