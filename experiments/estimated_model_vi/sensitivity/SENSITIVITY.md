# EM-VI — methodological review (diagnostics only)

This folder is separate from `results/`.  The primary EM-VI results were not
changed and no transitions were collected again.

## Coverage denominators

Every coverage number is reproduced from the saved `.npz` datasets:
**True** (largest absolute deviation 0.00e+00,
over 30 runs).

| Quantity | Numerator | Denominator |
|---|---|---|
| State coverage | states seen in any role | 3200 declared states |
| (s, a) coverage (dataset) | distinct (source state, action) | states seen in any role x 4 |
| (s, a) coverage (model) | distinct (source state, action) | states seen as a source x 4 |
| Unobserved (s, a) | observed states x 4 - observed pairs | - |

## Fallback audit

| N | Prior pairs (mean) | Share of model cells | Greedy prior actions (mean) | Share of visited states | Decisions that flip if the prior is removed | Mean prior reward | Modal reward |
|---|---|---|---|---|---|---|---|
| 500 | 148 | 38.6% | 8 | 7.8% | 8 | -1.039 | -1.00 |
| 1000 | 232 | 36.2% | 17 | 10.2% | 15 | -0.928 | -1.00 |
| 2500 | 355 | 33.1% | 34 | 14.1% | 34 | -0.940 | -1.00 |
| 5000 | 555 | 33.0% | 57 | 12.8% | 57 | -0.916 | -1.00 |
| 10000 | 720 | 29.8% | 68 | 11.5% | 68 | -0.939 | -1.00 |
| 20000 | 909 | 27.9% | 90 | 11.3% | 90 | -0.934 | -1.00 |

Total prior-filled pairs: 14601.  Every per-run count matches
the recorded `prior_pairs_filled`: **True**.
Total frozen decisions taken from a prior pair: 1385.

## Sensitivity analysis

Same saved datasets, same 500 episodes per frozen policy.  The primary numbers
are reproduced exactly (max deviation 0.0e+00),
and the diagnostic planner reproduces `plan()`: **True**.

| N | Primary | Success | Modal prior | Delta | Absorbing unknown | Delta | Restricted policy | Delta |
|---|---|---|---|---|---|---|---|---|
| 500 | -224.90 | 8.4% | -240.83 | -15.93 | -156.37 | +68.54 | -156.43 | +68.48 |
| 1000 | -102.90 | 35.0% | -65.12 | +37.78 | -90.80 | +12.10 | -91.46 | +11.45 |
| 2500 | 9.32 | 75.5% | 12.36 | +3.04 | 15.47 | +6.15 | 15.36 | +6.03 |
| 5000 | 62.37 | 83.9% | 55.89 | -6.48 | 63.37 | +1.00 | 62.48 | +0.11 |
| 10000 | 111.79 | 97.6% | 94.51 | -17.28 | 123.18 | +11.39 | 121.85 | +10.06 |
| 20000 | 139.72 | 99.0% | 138.53 | -1.19 | 138.20 | -1.52 | 136.26 | -3.46 |

Policy agreement with the primary policy, on the observed states
(mean over seeds):

| N | Modal prior | Absorbing unknown | Restricted policy |
|---|---|---|---|
| 500 | 82.2% | 90.6% | 87.4% |
| 1000 | 78.9% | 91.4% | 83.8% |
| 2500 | 80.4% | 87.0% | 77.5% |
| 5000 | 80.1% | 82.4% | 76.7% |
| 10000 | 84.2% | 88.6% | 83.3% |
| 20000 | 86.8% | 85.8% | 81.7% |
