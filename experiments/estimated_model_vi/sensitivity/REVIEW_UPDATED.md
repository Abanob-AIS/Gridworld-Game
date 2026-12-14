# EM-VI — updated methodological review (step-reward prior)

This document supersedes `REVIEW.md` for the fallback question.  It adds the
step-reward variant.  No primary result was replaced and no transition was
collected again.  Evidence files:

* `step_reward_prior/step_reward_prior_results.json` — new variant, 30 runs.
* `step_reward_prior/STEP_REWARD_PRIOR.md` — tables and model checks.
* `fallback_audit.json`, `sensitivity_results.json`, `SENSITIVITY.md` —
  first-pass diagnostics, unchanged.

## 1. Is the step-reward prior justified?

**Yes, on two independent grounds.**

*Design.*  The reward schedule is a published constant, not something the agent
estimates: `config.REWARD_GOAL` +100, `REWARD_TREASURE` +20, `REWARD_TRAP` −15,
`REWARD_STEP` −1.  `config.py` is the single source; `TreasureHunterEnv` reads
the same numbers (`get_rewards()` agrees, `consistent = True`).  The ordinary
move reward is paid on every non-event move, including a blocked move into a
wall or a map edge.  A test checks this on the real environment.

*Data.*  −1 is also the **most frequent reward in all 30 saved datasets**
(`design_equals_modal_reward = True`).  A variant that *estimates* the step
reward from the data (the modal prior) gives exactly the same policy and the
same return in all 30 runs.

**Known design vs estimated information.**  Known: the four reward constants,
`γ`, the planner settings.  Estimated: every transition probability, every
`(s, a, s')` reward, the state-action coverage.  The constant is used **only**
for unobserved pairs; observed cells keep their empirical reward
(`observed_rewards_unchanged = True`, `observed_probabilities_unchanged = True`,
`counts_unchanged = True`).

Assumption that remains an assumption: an unobserved action leaves the state
unchanged and pays one step cost.  The self-loop is not data.

## 2. What the variant changes

| N | Return | SD (seeds) | Success | Primary return | Δ | Δ success | Policy agreement |
|---|---|---|---|---|---|---|---|
| 500 | −240.83 | 111.04 | 6.2 % | −224.90 | −15.93 | −2.2 pp | 82.2 % |
| 1000 | −65.12 | 118.41 | 37.8 % | −102.90 | +37.78 | +2.8 pp | 78.9 % |
| 2500 | 12.36 | 90.36 | 76.9 % | 9.32 | +3.04 | +1.4 pp | 80.4 % |
| 5000 | 55.89 | 94.19 | 83.0 % | 62.37 | −6.48 | −0.9 pp | 80.1 % |
| 10000 | 94.51 | 62.94 | 91.0 % | 111.79 | −17.28 | −6.6 pp | 84.2 % |
| 20000 | 138.53 | 2.18 | 98.9 % | 139.72 | −1.19 | −0.1 pp | 86.8 % |

The step prior is **not systematically better**: the changes are mixed and the
sign flips between budgets, so it was not chosen for its returns.  Single runs
move much more than the means (Δ SD 2 – 218).

## 3. Is the artificial waiting reduced?

**Yes — the incentive is gone.**  The self-loop is worth `r̄ + γV(s)`.  With
`r̄ = −1` it can never beat a real action whose value is above −100, and the
measured "largest value where the prior is greedy" is exactly **−100.0 in every
run that has one**.  The count of visited states where the prior is *strictly*
better than every observed action drops from **1 385 total** (7.4 – 17.5 % of
visited states) under the mean reward to **20 total** over all 30 runs
(2 – 5 per budget, at most 0.15 % of visited states).

Residual detail: with `r̄ = −1` the prior action frequently **ties** at the
value floor of −100, and the seeded tie-break then picks it (49 – 241 states
per budget).  A tie is not an incentive, but it means the frozen policy can
still execute an arbitrary action in those states.

Behaviour in the real environment is mixed: timeout share 93.8 % vs 91.6 %
(N = 500), 62.2 % vs 65.0 %, 23.1 % vs 24.5 %, 17.0 % vs 16.1 %, 9.0 % vs
2.4 %, 1.1 % vs 1.0 %.  The worst case improves a lot (seed 1024 at N = 500:
−551.71 → −235.35) and the best case gets worse (seed 789 at N = 10 000:
+83.58 → −10.24).  No claim of better behaviour is made.

## 4. Unknown-state optimism

**Not resolved.**  Unknown non-goal states still keep V = 0, which is the
correct value only for the terminal goal, and the planner updates only states
that carry an estimate.  8.8 – 27.4 % of the estimated probability mass points
into those states.  The step prior changes the reward of the *self-loop*, not
the value of an unknown successor.  The earlier `absorbing_unknown` variant
addresses this and is unaffected by this work.

## 5. Sample-efficiency conclusion

The conclusion holds under every rule tested: success rises from 8.4 % to 99.0 %
(primary), 6.2 % to 98.9 % (step prior), and the absorbing/restricted variants
behave the same way.  Low budgets stay noisy: the between-seed SD is 62 – 118
up to N = 2500 and 2.18 at N = 20000.

## 6. Figure status

* `figures/em_vi_success_vs_samples.png` and `.pdf` regenerated from the saved
  statistics.  The y-limits now follow the data (−25 % to 125 %) so all 95 %
  intervals are visible: [−1.4, 18.1], [−22.0, 92.0], [40.4, 110.6],
  [48.3, 119.5], [94.6, 100.6], [97.5, 100.5].  Data, error bars, labels,
  legend and units are unchanged.
* All other figures were not touched.

## 7. Recommendation

**Report both as sensitivity alternatives, keep the primary results, and name
the step-reward prior as the more defensible rule in the text.**

* The primary numbers (−224.90 … 139.72) stay as the reported EM-VI result.
  They are unchanged, and the step prior is not better on average, so swapping
  them would not be honest "improvement".
* The step-reward prior removes a known artefact (the wait incentive) and rests
  on documented design plus the modal observed reward.  It is the rule to
  defend in the method section, as a labelled sensitivity variant.
* Do not present either rule as "the" method.  The report should say that the
  fallback rule sets the low-data numbers and that both rules agree above
  N = 2500 within seed noise.

## 8. Remaining limitations

1. The self-loop for an unobserved action is an assumption, not data.
2. Unknown non-goal states keep V = 0 (optimistic); the planner never updates
   them.  74.6 – 97.0 % of the 3200-entry policy table is therefore arbitrary.
3. The step reward is a design constant: if the reward schedule changes, the
   constant must change with it, and the variant must be recomputed.
4. Low-budget results depend on the prior rule; five seeds give wide intervals.
5. The 200-step limit is not part of the estimated MDP (γ^200 ≈ 0.13).
6. The behaviour policy is uniform random, so coverage, not optimality, limits
   the estimate.
