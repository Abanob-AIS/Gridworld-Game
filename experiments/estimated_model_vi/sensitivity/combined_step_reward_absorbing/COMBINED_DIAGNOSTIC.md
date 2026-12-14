# EM-VI diagnostic — step-reward prior combined with absorbing unknown states

This is a **diagnostic experiment**, not the primary EM-VI result.  Nothing in
`results/`, in the earlier sensitivity files or in the step-reward files was
changed.  No transition was collected, no agent was trained and no official
experiment was run.  Every output of this experiment is in this folder.

## What was combined, and why

Two fallback problems were each fixed once, separately:

1. The dataset-mean reward used for an unobserved action makes staying still
   cheaper than a real move, so the frozen policy can prefer to wait.
2. A state that was never observed as a transition source keeps no outcome, so
   its value stays 0 and the planner walks into it as if it were free.

The first is fixed by paying `cfg.REWARD_STEP` = -1.0 (the
documented ordinary move reward) for unobserved pairs.  The second is fixed by
giving such a non-goal state a self-loop and planning in it.  This experiment
puts both fixes in one model and compares it with each fix alone and with the
primary rule.

## Exact variant definitions

| Variant | Unobserved (s, a) in an observed state | State never seen as a source, non-goal | Planner updates |
|---|---|---|---|
| Primary | self-loop, dataset mean reward | no outcome, V = 0 | observed states only |
| Step prior | self-loop, `cfg.REWARD_STEP` = -1.0 | no outcome, V = 0 | observed states only |
| Absorbing unknown | self-loop, dataset mean reward | self-loop, dataset mean reward | every non-terminal state |
| Combined | self-loop, `cfg.REWARD_STEP` = -1.0 | self-loop, `cfg.REWARD_STEP` = -1.0 | every non-terminal state |

Rules that all four variants keep:

* A known goal state (an episode ends there and it pays the largest observed
  reward) has no outgoing estimate, so its value stays 0.  It is terminal.
* An observed transition keeps its estimated probability and reward exactly.
* No invented successor: a fallback self-loop stays in the same state, and an
  absorbing unknown state never moves to another state.
* The only design information used for the prior is the constant
  -1.0.  The true transition model and the true reward function are
  never read.

The combined model therefore has one prior constant (-1) in both places.  Its
value floor is `-1 / (1 - 0.99)` = -100.0.  The measured mean
value of the unknown non-goal states in the combined plans is
-100.00.

## Protocol

* 30 saved datasets: 5 seeds ×
  6 budgets (500, 1000, 2500, 5000, 10000, 20000).
* 4 variants each, so 120 plans.
* 5 evaluation blocks × 100 episodes = 500 episodes per plan;
  60,000 evaluation episodes in total.  A frozen
  policy always sees the same 500
  episodes of its dataset, and the four variants of one dataset are therefore
  paired on exactly the same episodes.
* gamma = 0.99, theta = 1e-06, tie tolerance =
  max(theta, 1e-09) = 1e-06, at most 5000
  iterations, tie-break seeded with the dataset seed (identical for the four
  variants).
* Same evaluator, same 200-step limit, same success definition as the primary run.

## Results: mean return

| N | Primary | Step prior | Absorbing unknown | Combined |
|---|---|---|---|---|
| 500 | -224.90 ± 228.80 | -240.83 ± 137.86 | -156.37 ± 24.84 | -196.06 ± 73.06 |
| 1000 | -102.90 ± 164.47 | -65.12 ± 147.00 | -90.80 ± 119.52 | -60.34 ± 167.93 |
| 2500 | 9.32 ± 96.79 | 12.36 ± 112.17 | 15.47 ± 100.07 | 14.82 ± 117.71 |
| 5000 | 62.37 ± 117.47 | 55.89 ± 116.93 | 63.37 ± 103.08 | 66.16 ± 111.51 |
| 10000 | 111.79 ± 42.04 | 94.51 ± 78.13 | 123.18 ± 42.51 | 101.16 ± 68.50 |
| 20000 | 139.72 ± 4.82 | 138.53 ± 2.71 | 138.20 ± 5.85 | 141.85 ± 8.52 |

Mean ± 95% t-interval over the five data seeds.

## Results: goal success rate (%)

| N | Primary | Step prior | Absorbing unknown | Combined |
|---|---|---|---|---|
| 500 | 8.4 ± 9.8 | 6.2 ± 7.7 | 1.8 ± 1.7 | 2.4 ± 3.4 |
| 1000 | 35.0 ± 57.0 | 37.8 ± 61.6 | 31.7 ± 53.6 | 37.9 ± 62.8 |
| 2500 | 75.5 ± 35.1 | 76.9 ± 36.7 | 78.9 ± 34.9 | 78.0 ± 39.4 |
| 5000 | 83.9 ± 35.6 | 83.0 ± 37.5 | 86.2 ± 29.4 | 86.8 ± 32.9 |
| 10000 | 97.6 ± 3.0 | 91.0 ± 18.0 | 98.4 ± 3.7 | 91.0 ± 17.5 |
| 20000 | 99.0 ± 1.5 | 98.9 ± 1.8 | 98.8 ± 1.1 | 99.6 ± 0.9 |

## Paired difference against the primary variant

| N | Primary mean return | Step prior | Absorbing unknown | Combined |
|---|---|---|---|---|
| 500 | -224.90 | -15.93 (1/3/1) | +68.54 (1/2/2) | +28.84 (1/4/0) |
| 1000 | -102.90 | +37.78 (4/0/1) | +12.10 (2/1/2) | +42.56 (5/0/0) |
| 2500 | 9.32 | +3.04 (2/3/0) | +6.15 (3/1/1) | +5.49 (2/3/0) |
| 5000 | 62.37 | -6.48 (2/3/0) | +1.00 (2/3/0) | +3.79 (2/3/0) |
| 10000 | 111.79 | -17.28 (2/3/0) | +11.39 (3/2/0) | -10.64 (3/2/0) |
| 20000 | 139.72 | -1.19 (2/3/0) | -1.52 (2/3/0) | +2.14 (3/2/0) |

Each cell is the mean paired difference and, in brackets, how many seeds are
better / worse / equal than the primary variant on the same dataset.

## Coverage and fallback counters (mean over 5 seeds)

| N | Observed states | Fallback pairs | Unknown non-goal states | Mass into unknown non-goal | Primary chooses fallback | Combined chooses fallback | Primary: fallback strictly better | Combined: fallback strictly better |
|---|---|---|---|---|---|---|---|---|
| 500 | 96 | 148 | 3104 | 0.41% | 7.8% | 15.3% | 8.2 | 0.4 |
| 1000 | 156 | 232 | 3043 | 0.19% | 10.2% | 12.3% | 15.8 | 0.6 |
| 2500 | 260 | 355 | 2939 | 0.22% | 14.1% | 10.9% | 34.8 | 1.2 |
| 5000 | 417 | 555 | 2780 | 0.20% | 12.8% | 11.4% | 57.2 | 1.0 |
| 10000 | 603 | 720 | 2591 | 0.19% | 11.5% | 8.9% | 68.2 | 1.4 |
| 20000 | 812 | 909 | 2380 | 0.21% | 11.3% | 8.2% | 90.8 | 1.2 |

Denominators, stated exactly: state coverage is measured over the 3200 declared
states; fallback pairs are counted within observed states (observed states × 4
cells), not over the full 12,800-cell state-action space; the mass column is the
share of the observed (s, a) probability mass that lands in an unknown non-goal
state, so it answers "where do the learned transitions send the agent?".  The
counters are data properties: they are equal for the four variants, and only the
chosen-action columns depend on the planned value function.

## Policy agreement with the primary policy (visited states)

| N | Primary | Step prior | Absorbing unknown | Combined |
|---|---|---|---|---|
| 500 | 100.0% | 82.2% | 90.6% | 71.8% |
| 1000 | 100.0% | 78.9% | 91.4% | 73.8% |
| 2500 | 100.0% | 80.4% | 87.0% | 75.1% |
| 5000 | 100.0% | 80.1% | 82.4% | 74.6% |
| 10000 | 100.0% | 84.2% | 88.6% | 80.2% |
| 20000 | 100.0% | 86.8% | 85.8% | 81.3% |

## Planning records

Iterations per seed (all plans converged: True):

| N | Primary | Step prior | Absorbing unknown | Combined |
|---|---|---|---|---|
| 500 | 1376, 1372, 78, 1376, 1376 | 1376, 1376, 77, 1376, 1376 | 1385, 1372, 1370, 1392, 1379 | 1376, 1376, 1376, 1376, 1376 |
| 1000 | 1376, 1329, 1360, 1376, 1376 | 1376, 1376, 1376, 1376, 1376 | 1376, 1329, 1360, 1384, 1385 | 1376, 1376, 1376, 1376, 1376 |
| 2500 | 1369, 1356, 1370, 1375, 1376 | 1376, 1376, 1376, 1376, 1376 | 1369, 1356, 1370, 1375, 1378 | 1376, 1376, 1376, 1376, 1376 |
| 5000 | 1365, 1361, 1366, 1376, 1368 | 1376, 1376, 1376, 1376, 1376 | 1365, 1361, 1366, 1376, 1368 | 1376, 1376, 1376, 1376, 1376 |
| 10000 | 1360, 1363, 1376, 1375, 1372 | 1376, 1376, 1376, 1376, 1376 | 1360, 1363, 1379, 1375, 1372 | 1376, 1376, 1376, 1376, 1376 |
| 20000 | 1360, 1364, 1375, 1375, 1372 | 1376, 1376, 1376, 1376, 1376 | 1360, 1364, 1375, 1375, 1372 | 1376, 1376, 1376, 1376, 1376 |

## Per-run detail

| N | Seed | Variant | Mean return | Success | Mean length | Converged | Iterations |
|---|---|---|---|---|---|---|---|
| 500 | 42 | Primary | -120.40 | 4.2% | 194.3 | yes | 1376 |
| 500 | 42 | Step prior | -403.51 | 3.0% | 196.2 | yes | 1376 |
| 500 | 42 | Absorbing | -128.38 | 1.4% | 198.2 | yes | 1385 |
| 500 | 42 | Combined | -156.54 | 1.0% | 199.3 | yes | 1376 |
| 1000 | 42 | Primary | -134.42 | 3.4% | 196.0 | yes | 1376 |
| 1000 | 42 | Step prior | -134.42 | 3.4% | 196.0 | yes | 1376 |
| 1000 | 42 | Absorbing | -124.92 | 0.6% | 199.5 | yes | 1376 |
| 1000 | 42 | Combined | -124.92 | 0.6% | 199.5 | yes | 1376 |
| 2500 | 42 | Primary | 47.19 | 87.4% | 82.2 | yes | 1369 |
| 2500 | 42 | Step prior | 82.27 | 96.2% | 54.7 | yes | 1376 |
| 2500 | 42 | Absorbing | 63.75 | 93.4% | 71.9 | yes | 1369 |
| 2500 | 42 | Combined | 88.65 | 97.4% | 49.3 | yes | 1376 |
| 5000 | 42 | Primary | 136.02 | 100.0% | 25.9 | yes | 1365 |
| 5000 | 42 | Step prior | 136.23 | 99.8% | 25.8 | yes | 1376 |
| 5000 | 42 | Absorbing | 134.43 | 99.4% | 27.0 | yes | 1365 |
| 5000 | 42 | Combined | 135.43 | 100.0% | 26.3 | yes | 1376 |
| 10000 | 42 | Primary | 134.89 | 99.8% | 25.5 | yes | 1360 |
| 10000 | 42 | Step prior | 137.15 | 100.0% | 25.2 | yes | 1376 |
| 10000 | 42 | Absorbing | 137.33 | 100.0% | 25.0 | yes | 1360 |
| 10000 | 42 | Combined | 137.34 | 100.0% | 25.0 | yes | 1376 |
| 20000 | 42 | Primary | 137.25 | 100.0% | 25.8 | yes | 1360 |
| 20000 | 42 | Step prior | 137.92 | 100.0% | 25.1 | yes | 1376 |
| 20000 | 42 | Absorbing | 137.59 | 99.8% | 25.2 | yes | 1360 |
| 20000 | 42 | Combined | 137.92 | 100.0% | 25.1 | yes | 1376 |
| 500 | 123 | Primary | -154.15 | 1.2% | 199.2 | yes | 1372 |
| 500 | 123 | Step prior | -160.61 | 0.2% | 199.8 | yes | 1376 |
| 500 | 123 | Absorbing | -154.15 | 1.2% | 199.2 | yes | 1372 |
| 500 | 123 | Combined | -160.61 | 0.2% | 199.8 | yes | 1376 |
| 1000 | 123 | Primary | 53.17 | 90.0% | 78.1 | yes | 1329 |
| 1000 | 123 | Step prior | 54.30 | 90.6% | 74.1 | yes | 1376 |
| 1000 | 123 | Absorbing | 53.17 | 90.0% | 78.1 | yes | 1329 |
| 1000 | 123 | Combined | 54.30 | 90.6% | 74.1 | yes | 1376 |
| 2500 | 123 | Primary | -110.25 | 28.6% | 181.2 | yes | 1356 |
| 2500 | 123 | Step prior | -119.30 | 30.4% | 177.1 | yes | 1376 |
| 2500 | 123 | Absorbing | -101.01 | 32.4% | 174.1 | yes | 1356 |
| 2500 | 123 | Combined | -143.98 | 22.6% | 185.0 | yes | 1376 |
| 5000 | 123 | Primary | -94.67 | 33.0% | 172.1 | yes | 1361 |
| 5000 | 123 | Step prior | -99.29 | 29.4% | 173.9 | yes | 1376 |
| 5000 | 123 | Absorbing | -74.68 | 44.4% | 157.7 | yes | 1361 |
| 5000 | 123 | Combined | -88.62 | 39.4% | 168.0 | yes | 1376 |
| 10000 | 123 | Primary | 136.29 | 100.0% | 26.1 | yes | 1363 |
| 10000 | 123 | Step prior | 135.02 | 99.4% | 26.7 | yes | 1376 |
| 10000 | 123 | Absorbing | 136.17 | 99.4% | 26.3 | yes | 1363 |
| 10000 | 123 | Combined | 136.43 | 99.6% | 26.2 | yes | 1376 |
| 20000 | 123 | Primary | 136.47 | 99.6% | 26.1 | yes | 1364 |
| 20000 | 123 | Step prior | 137.47 | 100.0% | 25.5 | yes | 1376 |
| 20000 | 123 | Absorbing | 135.84 | 99.6% | 26.1 | yes | 1364 |
| 20000 | 123 | Combined | 136.20 | 99.6% | 26.1 | yes | 1376 |
| 500 | 456 | Primary | -120.40 | 16.6% | 178.8 | yes | 78 |
| 500 | 456 | Step prior | -120.40 | 16.6% | 178.8 | yes | 77 |
| 500 | 456 | Absorbing | -148.20 | 3.6% | 196.9 | yes | 1370 |
| 500 | 456 | Combined | -149.66 | 5.8% | 194.5 | yes | 1376 |
| 1000 | 456 | Primary | 7.43 | 80.2% | 114.1 | yes | 1360 |
| 1000 | 456 | Step prior | 73.48 | 93.6% | 81.2 | yes | 1376 |
| 1000 | 456 | Absorbing | -41.15 | 66.2% | 146.2 | yes | 1360 |
| 1000 | 456 | Combined | 113.91 | 96.0% | 44.4 | yes | 1376 |
| 2500 | 456 | Primary | -28.31 | 70.6% | 143.0 | yes | 1370 |
| 2500 | 456 | Step prior | -43.54 | 64.2% | 148.3 | yes | 1376 |
| 2500 | 456 | Absorbing | -36.19 | 72.6% | 138.2 | yes | 1370 |
| 2500 | 456 | Combined | 0.09 | 81.0% | 114.7 | yes | 1376 |
| 5000 | 456 | Primary | 105.42 | 94.4% | 48.6 | yes | 1366 |
| 5000 | 456 | Step prior | 77.44 | 93.8% | 75.9 | yes | 1376 |
| 5000 | 456 | Absorbing | 60.30 | 89.6% | 82.1 | yes | 1366 |
| 5000 | 456 | Combined | 84.84 | 96.6% | 72.8 | yes | 1376 |
| 10000 | 456 | Primary | 66.96 | 94.4% | 77.0 | yes | 1376 |
| 10000 | 456 | Step prior | 81.04 | 95.8% | 77.3 | yes | 1376 |
| 10000 | 456 | Absorbing | 62.61 | 93.0% | 79.9 | yes | 1379 |
| 10000 | 456 | Combined | 62.13 | 89.0% | 83.8 | yes | 1376 |
| 20000 | 456 | Primary | 144.80 | 98.0% | 37.5 | yes | 1375 |
| 20000 | 456 | Step prior | 141.65 | 97.0% | 39.3 | yes | 1376 |
| 20000 | 456 | Absorbing | 141.92 | 97.8% | 39.8 | yes | 1375 |
| 20000 | 456 | Combined | 151.11 | 100.0% | 33.0 | yes | 1376 |
| 500 | 789 | Primary | -177.83 | 2.6% | 198.5 | yes | 1376 |
| 500 | 789 | Step prior | -284.29 | 5.0% | 196.3 | yes | 1376 |
| 500 | 789 | Absorbing | -177.83 | 2.6% | 198.5 | yes | 1392 |
| 500 | 789 | Combined | -284.29 | 5.0% | 196.3 | yes | 1376 |
| 1000 | 789 | Primary | -169.86 | 0.4% | 199.7 | yes | 1376 |
| 1000 | 789 | Step prior | -159.16 | 1.0% | 199.6 | yes | 1376 |
| 1000 | 789 | Absorbing | -169.86 | 0.4% | 199.7 | yes | 1384 |
| 1000 | 789 | Combined | -159.16 | 1.0% | 199.6 | yes | 1376 |
| 2500 | 789 | Primary | 64.51 | 99.6% | 61.8 | yes | 1375 |
| 2500 | 789 | Step prior | 57.26 | 97.4% | 64.8 | yes | 1376 |
| 2500 | 789 | Absorbing | 64.51 | 99.6% | 61.8 | yes | 1375 |
| 2500 | 789 | Combined | 57.26 | 97.4% | 64.8 | yes | 1376 |
| 5000 | 789 | Primary | 121.65 | 100.0% | 20.6 | yes | 1376 |
| 5000 | 789 | Step prior | 121.68 | 100.0% | 20.6 | yes | 1376 |
| 5000 | 789 | Absorbing | 120.83 | 99.8% | 21.2 | yes | 1376 |
| 5000 | 789 | Combined | 121.14 | 99.8% | 20.9 | yes | 1376 |
| 10000 | 789 | Primary | 83.58 | 97.8% | 69.2 | yes | 1375 |
| 10000 | 789 | Step prior | -10.24 | 65.4% | 103.9 | yes | 1376 |
| 10000 | 789 | Absorbing | 133.06 | 100.0% | 29.4 | yes | 1375 |
| 10000 | 789 | Combined | 23.40 | 67.2% | 102.3 | yes | 1376 |
| 20000 | 789 | Primary | 137.07 | 100.0% | 25.4 | yes | 1375 |
| 20000 | 789 | Step prior | 135.96 | 99.8% | 26.2 | yes | 1376 |
| 20000 | 789 | Absorbing | 131.97 | 98.2% | 28.3 | yes | 1375 |
| 20000 | 789 | Combined | 136.77 | 100.0% | 25.5 | yes | 1376 |
| 500 | 1024 | Primary | -551.71 | 17.2% | 190.8 | yes | 1376 |
| 500 | 1024 | Step prior | -235.35 | 6.0% | 196.1 | yes | 1376 |
| 500 | 1024 | Absorbing | -173.26 | 0.0% | 200.0 | yes | 1379 |
| 500 | 1024 | Combined | -229.19 | 0.0% | 200.0 | yes | 1376 |
| 1000 | 1024 | Primary | -270.83 | 1.0% | 199.0 | yes | 1376 |
| 1000 | 1024 | Step prior | -159.82 | 0.4% | 199.4 | yes | 1376 |
| 1000 | 1024 | Absorbing | -171.23 | 1.2% | 199.2 | yes | 1385 |
| 1000 | 1024 | Combined | -185.82 | 1.4% | 199.0 | yes | 1376 |
| 2500 | 1024 | Primary | 73.48 | 91.4% | 41.5 | yes | 1376 |
| 2500 | 1024 | Step prior | 85.13 | 96.2% | 32.3 | yes | 1376 |
| 2500 | 1024 | Absorbing | 86.31 | 96.6% | 31.5 | yes | 1378 |
| 2500 | 1024 | Combined | 72.06 | 91.8% | 39.9 | yes | 1376 |
| 5000 | 1024 | Primary | 43.45 | 92.0% | 88.9 | yes | 1368 |
| 5000 | 1024 | Step prior | 43.42 | 92.0% | 88.9 | yes | 1376 |
| 5000 | 1024 | Absorbing | 76.00 | 97.6% | 63.3 | yes | 1368 |
| 5000 | 1024 | Combined | 78.01 | 98.2% | 62.0 | yes | 1376 |
| 10000 | 1024 | Primary | 137.25 | 96.0% | 41.0 | yes | 1372 |
| 10000 | 1024 | Step prior | 129.58 | 94.2% | 44.5 | yes | 1376 |
| 10000 | 1024 | Absorbing | 146.72 | 99.4% | 36.4 | yes | 1372 |
| 10000 | 1024 | Combined | 146.49 | 99.4% | 36.5 | yes | 1376 |
| 20000 | 1024 | Primary | 143.00 | 97.4% | 38.1 | yes | 1372 |
| 20000 | 1024 | Step prior | 139.65 | 97.6% | 36.8 | yes | 1376 |
| 20000 | 1024 | Absorbing | 143.70 | 98.4% | 38.7 | yes | 1372 |
| 20000 | 1024 | Combined | 147.27 | 98.4% | 35.2 | yes | 1376 |

Full numbers: `combined_results.json` and `combined_results.csv`.

## Analysis

**1. Does the combined variant reduce artificial waiting?**  The *incentive* to
wait is gone; the number of fallback picks is not.  States where the fallback is
strictly better than every observed action fall from
8.2
to 0.4
at N = 500, and from
90.8
to 1.2
at N = 20000.  The seeded tie-break still chooses a fallback action in
15.3%
of the observed states at N = 500 (primary
7.8%)
and in 8.2%
at N = 20000 (primary
11.3%).
Those picks are ties at the value floor, where every action has the same value
and the seed decides; a tie is not a reward for waiting.  So the waiting
*advantage* is removed, but a policy can still pick the fallback by chance.

**2. Does it remove the optimistic treatment of unknown non-goal states?**
Yes, by construction: such a state now has a self-loop at -1 instead of no
outcome and V = 0.  Its value floor is `-1 / (1 - 0.99)` = -100.0, and
the planned value of every unknown non-goal state is -100.00
(identical in all runs and seeds, because each of them is a self-loop at -1).
This does not
make the value estimate correct — the real value of an unvisited non-goal cell
is unknown, and usually better than an endless loop — but it stops the planner
from treating an unknown cell as free.

**3. Does the combined variant improve, reduce or leave unchanged the return and
the success rate?**  Both change, and the sign is not constant.  Combined minus
step prior: N=500: +44.77, N=1000: +4.78, N=2500: +2.46, N=5000: +10.26, N=10000: +6.65, N=20000: +3.33.
Combined minus absorbing unknown: N=500: -39.69, N=1000: +30.46, N=2500: -0.65, N=5000: +2.78, N=10000: -22.02, N=20000: +3.65.
Combined minus primary is in the paired table above.  The success differences to
the primary are smaller than the return differences and follow no clear pattern
(see the success table).

**4. Are the differences consistent across the five seeds?**  No.  The better /
worse / equal counts in the paired table are mixed at every budget except
N = 1000, where the combined variant is better than the primary on 5 of 5 seeds.
The between-seed spread (95% t-interval) is larger than most differences between
variants.  Per-seed values are in `per_seed_comparison` and in the per-run table.

**5. Does the combined result support a stronger recommendation, or does it add
sensitivity?**  It supports a *defensible* fallback rule, not a better score.
Both fixes are justified by the model, not by the return, and the combined model
is the only one that uses both justifications and no other.  The new sensitivity
is that the -1 floor is a hard pessimism: an unknown non-goal state is valued as
an endless loop, which is not the truth either.

**6. At which budgets do the variants become practically similar?**  They never
become practically identical.  Largest absolute mean difference to the primary
for any of the three alternatives, per budget (return in points, success in
percentage points):

| N | Worst return difference | Worst success difference |
|---|---|---|
| 500 | 68.54 | 6.6 |
| 1000 | 42.56 | 3.3 |
| 2500 | 6.15 | 3.4 |
| 5000 | 6.48 | 2.9 |
| 10000 | 17.28 | 6.6 |
| 20000 | 2.14 | 0.6 |

With a strict test (worst return difference below 5 points *and* worst success
difference below 2 points), the similar budgets are:
20000.  With the looser test used
earlier (worst difference below half of the primary 95% interval), the similar
budgets are: 500, 1000, 2500, 5000, 10000, 20000; that test is
generous only because the between-seed spread is large at small budgets.

**7. Could an apparent improvement come from the assumptions and not from the
data?**  Yes.  All four variants saw exactly the same transitions; only the
assumed outcome of unseen cells differs.  A higher return therefore measures how
well one assumption fits this maze, not how much the data says.  That is why
this experiment does not select a variant by return.

## Validation

* Every model passes its checks on all 30 datasets:
  **True**.
* Observed probabilities, observed reward estimates, counts and next states are
  unchanged in every variant: **True**.
* The combined model uses -1 only for unobserved pairs, including the absorbing
  unknown self-loops: **True**.
* Unknown non-goal states follow the absorbing treatment exactly:
  **True**.
* Known goals stay terminal: **True**.
* No invented transition for an unknown state:
  **True**.
* All 120 plans converged:
  **True**.
* Repeated build and plan with the same dataset and seed give the same model,
  policy, values and iteration count: **True**.
* The primary variant is reproduced exactly from the saved datasets:
  **True**.  Cross-check against the
  earlier stored experiments:
  {'primary': 0.0, 'absorbing_unknown': 0.0} and step prior
  maximum deviation 0.0.
* The planners accept an `EstimatedMDP` only; `plan()` raises `TypeError` for
  anything else, and the estimator holds no environment object.

## Limitations

* Five data seeds only.  The t-intervals describe seed variability, not the
  uncertainty of the assumptions.
* The -1 prior is a design constant.  If the reward schedule changes, the prior
  must change with it.
* An unknown non-goal state is treated as an endless loop at -1.  That is a
  pessimistic guess; the real cell may be a treasure, a trap or an ordinary cell.
* The terminal set comes from the recorded data, not from the true model.  The
  goal is identified in 22
  of the 30 datasets; where it is not
  identified, the absorbing treatment also covers the goal cell, because the
  data never shows that cell as terminal.
* The absorbing treatment plans in every non-terminal state, which changes which
  states the planner updates, so the combined and absorbing variants differ from
  the primary in planner scope as well as in the reward prior.  This is
  documented above; it is not a hidden change to the primary planner.
* Evaluation uses the same stochastic environment with the same 500 episodes per
  plan, but a policy that walks into unobserved cells is judged here only by the
  episodes it plays.
* The 200-step limit is outside the MDP, and the between-seed spread of the
  policies at small budgets stays large.

## Recommendation

Keep the primary EM-VI results as the primary experiment.  The primary rule is
what the saved result file documents, and none of these diagnostics shows a
methodological fault large enough to replace it.

Treat the combined variant as the **best-justified fallback model** among the
diagnostics: it is the only one that removes both the artificial waiting reward
and the free-entry treatment of unknown states, and both changes follow from the
documented design or from a stated assumption rather than from the score.  Report
it with its assumptions and with the note that the -1 floor is pessimistic.

Do not put the combined numbers in place of the primary numbers, and do not pick
a variant because it scores higher.

Suggested paragraph for a later report revision (not inserted here):

> The primary EM-VI fallback model fills an unobserved action with a self-loop
> at the dataset-mean reward and leaves states that were never observed as a
> source at V = 0.  A diagnostic on the same 30 datasets shows two weaknesses in
> that rule: the mean reward makes the fallback action cheaper than a real move,
> and a value of 0 makes an unknown cell look free.  Replacing the mean by the
> documented step reward and letting unknown non-goal states absorb at that
> reward removes both effects, with known goals still terminal and every observed
> transition and reward estimate unchanged.  Because the change removes a bias
> rather than adding information, the differences in return across the four
> fallbacks are mixed and are not consistent across the five seeds; the primary
> numbers are therefore kept, and the combined model is reported as a
> sensitivity result with its assumptions.
