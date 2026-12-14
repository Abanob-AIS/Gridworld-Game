# Bonus robustness — generated tables

## Master table

| Condition | Method | Mean return | 95% CI | SD (pooled) | Success (%) | Steps | Traps | Δ vs original | Δ % | Rank |
|---|---|---|---|---|---|---|---|---|---|---|
| Original | Value Iteration | 153.69 | 0.42 | 4.16 | 100.0 | 32.0 | 0.03 | +0.00 | +0.0 | 1 |
| Original | Q-Learning | 143.72 | 9.40 | 8.45 | 100.0 | 27.5 | 0.05 | +0.00 | +0.0 | 2 |
| Original | REINFORCE | 119.74 | 0.60 | 10.22 | 100.0 | 20.9 | 0.03 | +0.00 | +0.0 | 3 |
| V1: Start state | Value Iteration | 170.70 | 0.58 | 5.06 | 100.0 | 34.4 | 0.06 | +17.01 | +11.1 | 1 |
| V1: Start state | Q-Learning | -131.33 | 111.79 | 134.41 | 22.1 | 173.2 | 0.86 | -275.04 | -191.4 | 3 |
| V1: Start state | REINFORCE | 31.46 | 43.64 | 90.16 | 88.9 | 68.7 | 0.01 | -88.28 | -73.7 | 2 |
| V2: Dynamics | Value Iteration | 142.38 | 2.00 | 9.99 | 100.0 | 42.2 | 0.18 | -11.31 | -7.4 | 1 |
| V2: Dynamics | Q-Learning | 132.32 | 6.50 | 12.49 | 100.0 | 36.1 | 0.15 | -11.39 | -7.9 | 2 |
| V2: Dynamics | REINFORCE | 109.33 | 0.69 | 13.79 | 100.0 | 26.7 | 0.13 | -10.41 | -8.7 | 3 |
| V3: Reward | Value Iteration | 65.63 | 0.60 | 8.08 | 100.0 | 32.0 | 0.03 | -88.06 | -57.3 | 3 |
| V3: Reward | Q-Learning | 69.32 | 3.89 | 9.05 | 100.0 | 27.5 | 0.05 | -74.40 | -51.8 | 2 |
| V3: Reward | REINFORCE | 72.79 | 1.46 | 14.70 | 100.0 | 20.9 | 0.03 | -46.94 | -39.2 | 1 |
| V3b: Treasure only | Value Iteration | 92.94 | 0.31 | 3.83 | 100.0 | 32.0 | 0.03 | -60.75 | -39.5 | 2 |
| V3b: Treasure only | Q-Learning | 93.10 | 0.38 | 4.32 | 100.0 | 27.5 | 0.05 | -50.62 | -35.2 | 1 |
| V3b: Treasure only | REINFORCE | 91.16 | 0.71 | 7.59 | 100.0 | 20.9 | 0.03 | -28.58 | -23.9 | 3 |

## Retention ratios (variant mean / original mean)

| Condition | Value Iteration | Q-Learning | REINFORCE |
|---|---|---|---|
| Original | 1.000 | 1.000 | 1.000 |
| V1: Start state | 1.111 | -0.914 | 0.263 |
| V2: Dynamics | 0.926 | 0.921 | 0.913 |
| V3: Reward | 0.427 | 0.482 | 0.608 |
| V3b: Treasure only | 0.605 | 0.648 | 0.761 |

## Failure-case loop statistics

| Condition | Method | Cases | Median distinct cells | Max share of one cell | Example start | Example cell | Visits |
|---|---|---|---|---|---|---|---|
| V1: Start state | Q-Learning | 10 | 7.0 | 0.715 | [8, 0] | [7, 1] | 98 |
| V1: Start state | REINFORCE | 10 | 4.0 | 0.925 | [9, 1] | [9, 0] | 147 |
| V2: Dynamics | Q-Learning | 1 | 44.0 | 0.225 | [0, 0] | [8, 1] | 45 |

## Reward arithmetic

- `shortest_path_steps`: 18
- `shortest_path_return_original`: 83.0
- `shortest_path_return_variant3`: 66.0
- `explanation`: The goal transition pays +100 instead of the step cost, so a path with n steps, T treasures and no traps returns 100 + T*R_treasure + (n-1-T)*R_step.
- `detour_extra_steps`: 10.0
- `detour_extra_treasures`: 2.0
- `detour_marginal_original`: 30.0
- `detour_marginal_variant3`: -10.0
- `detour_note`: The frozen VI route walks about ten further steps than the REINFORCE route to collect two more treasures. Under the training schedule that detour is worth about +30; under variant 3 it is worth about -10, so the very same policy is no longer reward-optimal.

## Deterministic counterfactual (SLIP_PROB = 0)

| Condition | Method | Return | Steps | Treasures |
|---|---|---|---|---|
| Original | Value Iteration | 157.0 | 28.0 | 4.00 |
| Original | Q-Learning | 148.0 | 24.4 | 3.40 |
| Original | REINFORCE | 125.0 | 18.0 | 2.00 |
| V1: Start state | Value Iteration | 176.0 | 30.0 | 5.00 |
| V1: Start state | Q-Learning | -179.0 | 200.0 | 1.00 |
| V1: Start state | REINFORCE | -200.0 | 200.0 | 0.00 |
| V2: Dynamics | Value Iteration | 157.0 | 28.0 | 4.00 |
| V2: Dynamics | Q-Learning | 148.0 | 24.4 | 3.40 |
| V2: Dynamics | REINFORCE | 125.0 | 18.0 | 2.00 |
| V3: Reward | Value Iteration | 74.0 | 28.0 | 4.00 |
| V3: Reward | Q-Learning | 77.0 | 24.4 | 3.40 |
| V3: Reward | REINFORCE | 80.0 | 18.0 | 2.00 |
| V3b: Treasure only | Value Iteration | 97.0 | 28.0 | 4.00 |
| V3b: Treasure only | Q-Learning | 97.0 | 24.4 | 3.40 |
| V3b: Treasure only | REINFORCE | 95.0 | 18.0 | 2.00 |

## Rank orders

- Original: Value Iteration > Q-Learning > REINFORCE
- V1: Start state: Value Iteration > REINFORCE > Q-Learning
- V2: Dynamics: Value Iteration > Q-Learning > REINFORCE
- V3: Reward: REINFORCE > Q-Learning > Value Iteration
- V3b: Treasure only: Q-Learning > Value Iteration > REINFORCE
