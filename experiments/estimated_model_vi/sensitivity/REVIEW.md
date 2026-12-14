# EM-VI — methodological review of the unobserved-pair prior

Diagnostics only.  No primary result, checkpoint or official file was changed,
and no transition was collected again.  Numbers in
`coverage_audit.json`, `fallback_audit.json` and `sensitivity_results.json`
were produced from the saved datasets by
`python -m estimated_model_vi.sensitivity`.

## 1. Unobserved state-action handling

Rule under review: an unobserved action in an observed state is a self-loop
that pays the mean observed reward; a state never seen as a source has no
outcome and keeps V = 0.

| N | Prior-filled pairs (per seed) | Share of model cells | Prior actions chosen (per seed) | Share of visited states | Prior reward |
|---|---|---|---|---|---|
| 500 | 117 – 175 | 35.7 – 41.7 % | 0 – 41 | 0.0 – 39.0 % (mean 7.8 %) | −1.17 … −0.94 |
| 1000 | 116 – 325 | 28.2 – 42.5 % | 0 – 51 | 0.0 – 26.7 % (mean 10.2 %) | −1.08 … −0.62 |
| 2500 | 162 – 504 | 26.6 – 37.2 % | 0 – 67 | 0.0 – 19.7 % (mean 14.1 %) | −1.02 … −0.82 |
| 5000 | 353 – 709 | 29.6 – 35.8 % | 2 – 97 | 0.7 – 23.3 % (mean 12.8 %) | −1.00 … −0.86 |
| 10000 | 536 – 891 | 28.2 – 30.8 % | 0 – 113 | 0.0 – 17.9 % (mean 11.5 %) | −1.02 … −0.85 |
| 20000 | 661 – 997 | 26.0 – 29.1 % | 61 – 145 | 7.4 – 17.5 % (mean 11.3 %) | −0.99 … −0.85 |

Total prior-filled pairs over all 30 runs: 14 601.  Every per-run count equals
the recorded `prior_pairs_filled`.

**Artificial incentive — yes, and it is exact.**  The self-loop option has
value `r̄ + γV(s)`, so it is greedy exactly when `V(s) < r̄ / (1 − γ)`.  The
measurement confirms this: the largest value at which the prior is greedy is
−62.0 with r̄ = −0.62 (threshold −62) and −100.0 with r̄ = −1.00 (threshold
−100).  The mean observed reward includes the +20 and +100 events, so it stays
above the −1 step cost, and the model therefore prices "stand still" below the
cost of any real move.  The consequence is visible: in distant states the
frozen policy chooses the artificial wait action.

**How many decisions:** 7.4 – 17.5 % of visited states choose a prior action
(mean 7.8 % at N = 500, 11.3 % at N = 20000), and these are exactly the
decisions that change when the prior choice is removed (the two counts are
equal in every run).

**Terminal handling — consistent for the goal, inconsistent elsewhere.**  The
goal is found from the data (a `done` transition that pays the maximum
observed reward, never a source state), carries no outcome, and keeps V = 0.
That matches the environment: reaching the goal pays +100 and ends the
episode, so bootstrapping must stop.  Verified for all 30 runs.

The inconsistency is the other side of the same rule: every *unknown* state
also keeps V = 0, although only the goal is terminal.  8.8 – 27.4 % of the
estimated probability mass points into unknown non-goal states, so the model
credits those successors with 0 instead of about −85.  That is an optimistic
bias by construction.  It comes from `plan()` as well: the planner updates only
states that carry an estimate, so a change to the value of an unknown state has
no effect by design.

## 2. Coverage denominators

| Quantity | Numerator | Denominator |
|---|---|---|
| State coverage | states seen in any role (source or next) | 3200 declared states |
| (s, a) coverage, dataset | distinct (source state, action) | states seen in any role × 4 |
| (s, a) coverage, model | distinct (source state, action) | states seen as a source × 4 |
| Unobserved (s, a) | observed states × 4 − observed pairs | – |

State coverage per run is 2.4 – 28.8 % (mean 3.0 % at N = 500, 26.5 % at
N = 20000).  The model (s, a) coverage of 72.1 % at N = 20000 is **conditional
on the visited states**: it divides by (visited states × 4), not by
(3200 × 4).  The same pairs measured against the full state space are 18.3 %
(2337 mean pairs / 12800).  The dataset-level (s, a) number uses states in any
role and is slightly lower (70.2 %).

All 30 rows reproduce exactly from the saved `.npz` files: the largest absolute
deviation is 0.0.

## 3. Sensitivity analysis

Same saved datasets, same 500 episodes per frozen policy.  The primary numbers
are reproduced exactly, and the diagnostic planner reproduces `plan()`.

| N | Primary | Modal prior | Δ | Absorbing unknown | Δ | Restricted policy | Δ |
|---|---|---|---|---|---|---|---|
| 500 | −224.90 | −240.83 | −15.93 | −156.37 | +68.54 | −156.43 | +68.48 |
| 1000 | −102.90 | −65.12 | +37.78 | −90.80 | +12.10 | −91.46 | +11.45 |
| 2500 | 9.32 | 12.36 | +3.04 | 15.47 | +6.15 | 15.36 | +6.03 |
| 5000 | 62.37 | 55.89 | −6.48 | 63.37 | +1.00 | 62.48 | +0.11 |
| 10000 | 111.79 | 94.51 | −17.28 | 123.18 | +11.39 | 121.85 | +10.06 |
| 20000 | 139.72 | 138.53 | −1.19 | 138.20 | −1.52 | 136.26 | −3.46 |

Single-run swings are much larger: seed 1024 at N = 500 goes from −551.71 to
−235.35 (modal prior) and −173.26 (absorbing unknown); seed 789 at N = 10000
goes from +83.58 to −10.24 (modal prior) and +133.06 (absorbing unknown).

Reading: the growth of return with N survives all three rules, but the value of
the low-data points is a property of the rule, not of EM-VI alone.  Above
N = 2500 the seed-mean differences are small.

## 4. Visual review

* `em_vi_success_vs_samples.png`: log x-axis labelled "Collected random
  transitions N" with ticks 500 … 20000, y-axis "Success rate (%)" 0 – 105,
  95 % CI over 5 seeds, official VI at 100 % as a dashed reference.  Values
  match the statistics file (8.4, 35.0, 75.5, 83.9, 97.6, 99.0 %).  The error
  bars at N = 1000, 2500 and 5000 are clipped by the axis limits
  (75.5 ± 35.1 pp, for example), so the picture hides the lower bound.  The
  numbers are all in the JSON.
* `em_vi_per_seed.png`: five seed lines plus the dashed seed mean, log x-axis,
  legend in three columns, no error bars by design.  Every point matches
  `em_vi_statistics.json`.

## 5. Verdict

The primary EM-VI results are suitable for reporting **as "EM-VI with the
documented self-loop prior"**, with these statements attached:

1. At N ≤ 1000 the numbers depend on the prior rule; another documented rule
   shifts the mean by up to 69 points.
2. The prior is a waiting option that is cheaper than a real step, and the
   frozen policy takes it in 8 – 17 % of visited states.
3. Unknown non-goal states keep V = 0 (optimistic) while the goal legitimately
   keeps V = 0 (terminal).  The two cases are not distinguished.
4. 74.6 % (N = 20000) to 97.0 % (N = 500) of the 3200-entry policy table is
   arbitrary: only visited states were planned.
5. The 200-step limit is not part of the estimated MDP (γ^200 ≈ 0.13).
