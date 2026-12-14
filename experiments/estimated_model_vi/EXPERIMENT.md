# Estimated-Model Value Iteration (EM-VI)

A separate research extension of the AIE322 Advanced Machine Learning project.
It is **not** the official Value Iteration baseline and it does not replace it.
The official known-model VI, the official Q-Learning / REINFORCE checkpoints and
every official result file are unchanged.

**Status: frozen on 2026-12-12.** This document is the consolidated EM-VI
record. The freeze is documentation-only: no model, dataset, policy or result
was changed, and no diagnostic was rerun for this consolidation. The primary
results in `results/` remain the primary reported experiment.

| Item | EM-VI |
|---|---|
| Model knowledge | an MDP estimated from random transitions |
| Data | 500 – 20,000 random transitions per seed, 5 seeds |
| Planning | Value Iteration on the estimated MDP only |
| Evaluation | 500 episodes per frozen policy on the original environment |

Code: `estimated_model_vi/` · Data: `experiments/estimated_model_vi/data/` ·
Results: `experiments/estimated_model_vi/results/` ·
Diagnostics: `experiments/estimated_model_vi/sensitivity/` ·
Figures: `experiments/estimated_model_vi/figures/` ·
Tests: `tests/test_estimated_model_vi.py` (69 EM-VI tests; 160 in the full
suite).

---

## 1. Motivation

The DP baseline assumes that the transition and reward functions are known.
The learned baselines assume that they are unknown and interact with the
environment instead. EM-VI sits between these two settings and answers a
practical question: **how much randomly collected environment data is needed
before planning on an estimated model becomes useful?**

## 2. Known-model VI versus EM-VI

| | Official VI | EM-VI |
|---|---|---|
| Input | `TreasureHunterEnv.get_transition_model()` | estimated `P̂`, `R̂` from sampled transitions |
| Information cost | the model is given | N environment steps of collection |
| Planning | `agents/value_iteration.py`, unchanged | `estimated_model_vi/plan.py` |
| Policy use | frozen, evaluated on the environment | frozen, evaluated on the environment |

Both use `gamma = 0.99`, `theta = 1e-6` and the same 4-action interface. EM-VI is
a different estimator-plus-planner pipeline, not a faster VI.

## 3. Random data collection

* Behaviour policy: **uniform random over the four legal actions**. The
  environment raises on an illegal index, so a legal action is always sampled.
* One dataset per seed. Two RNG streams are derived from
  `np.random.SeedSequence(seed).spawn(2)`: child 0 seeds the environment
  (slip and start sampling), child 1 generates the actions. The streams are
  independent, so the actions are not tied to the slip noise.
* Episode handling: the environment is reset when the goal is reached (true
  terminal) or after 200 steps (truncation). A `reset` is not a transition and
  is never counted.
* **Nested design**: one stream of 20,000 transitions per seed; the budget-N
  dataset is the prefix of that stream, so a larger budget extends a smaller
  one with newer transitions only.
* The collector never calls `get_transition_model`, so the data are the only
  information given to the estimator. Start states are deterministic
  (`(0, 0)`); the environment's own start sampling is used unchanged.

Coverage is limited. A uniform random walk reaches only a part of the 3,200
declared states in 20,000 steps (see §8); this limitation is reported, not
patched.

## 4. Transition and reward estimation

For observed pairs, maximum likelihood without smoothing:

```
P̂(s'|s,a) = N(s,a,s') / N(s,a)
```

The reward is transition-conditioned because the environment pays according to
the destination cell and the treasure mask (goal +100, treasure +20, trap −15,
step −1):

```
R̂(s,a,s') = mean observed reward for (s,a,s')
```

The estimate is verified on the data: the largest within-cell reward standard
deviation is 0 for every budget, so the transition-conditioned mean is exact
for this environment.

## 5. Fallback treatments for unobserved pairs

All variants use the same 30 saved datasets and every observed transition and
reward estimate is kept exactly. Only the assumed outcome of an unobserved
cell differs. None of these variants reads the true transition model.

| Variant | Unobserved `(s,a)` in an observed state | State never seen as a source, non-goal | Planner updates |
|---|---|---|---|
| **Primary** — dataset-mean self-loop prior | self-loop at the dataset-mean observed one-step reward (about −1) | no outcome, V = 0 | observed states only |
| **Step-reward prior** | self-loop at `cfg.REWARD_STEP` = −1.0 | no outcome, V = 0 | observed states only |
| **Absorbing unknown** | self-loop at the dataset-mean reward | self-loop at the dataset-mean reward | every non-terminal state |
| **Combined** — step reward + absorbing unknown | self-loop at −1.0 | self-loop at −1.0 | every non-terminal state |

Rules that all four variants keep:

* A terminal goal state has no outgoing estimate, so its value stays 0. The
  four fallback variants identify it from the data; setting B additionally
  uses the documented map cell.
* An observed transition keeps its estimated probability and reward exactly.
* No invented successor: a fallback self-loop stays in the same state, and an
  absorbing unknown state never moves to another state.
* The step-reward constant is used only for unobserved pairs and only by the
  step-prior and combined variants.

### 5.1 What each treatment does and why it exists

**Primary (dataset-mean self-loop prior).** The fallback is a self-loop that pays
the mean observed one-step reward of the whole dataset. This mean includes the
+20 treasure and +100 goal events, so it stays above −1. The self-loop is then
worth `r̄ + γV(s)` and can be cheaper than a real move, so the frozen policy can
prefer to wait. This is a known artefact of the primary rule; it is measured in
`sensitivity/SENSITIVITY.md` and is not hidden. The primary results in §8 are
the results of this rule.

**Step-reward prior.** The fallback pays `config.REWARD_STEP` = −1.0, the
documented ordinary move reward. The reward schedule is a published design
constant, not an estimated quantity, and −1 is also the most frequent reward in
all 30 saved datasets. This removes the waiting advantage: with `r̄ = −1`, the
self-loop can only tie at the value floor `−1 / (1 − 0.99)` = −100, and the
seeded tie-break may still choose it. Observed cells are unchanged.

**Absorbing unknown.** A state that was never observed as a source keeps no
outcome in the primary rule, so its value stays 0 and the planner can walk into
it as if it were free. This variant gives such a non-goal state a self-loop at
the dataset-mean reward and lets the planner update every non-terminal state.
It removes the free-entry optimism, but it replaces an unknown value with an
endless loop, which is a pessimistic guess.

**Combined.** Both fixes at once: the prior constant is −1 in both places, and
the planner updates every non-terminal state. Its value floor is −100.0. It is
the most defensible fallback under its explicit assumptions because it removes
both the waiting reward and the free unknown state, using only the documented
step cost plus a stated self-loop assumption. It is **not** presented as the
highest-performing method and it does not replace the primary results.

## 6. Known-goal-identity diagnostic

### 6.1 What is known and what is estimated

The goal is a fact of the documented map, not an estimated quantity:

| Fact | Value | Source |
|---|---|---|
| Goal position | (9, 9) | `environment/grid_map.py`, `_RAW_MAP` marks the cell `G`; `MAP_INFO.goal_pos` |
| Goal cell type | `CELL_GOAL` = 5 | `environment/grid_map.py` |
| Goal states | 32 states on that cell, one per treasure mask | `state_id(pos_index, treasure_mask)` |
| Termination | `step()` sets `done` when the agent is on `goal_pos` | `environment/game_env.py` |
| Terminal reward | +100 | `config.REWARD_GOAL`, documented in the report |
| Terminal value | `V = 0`, no bootstrap | `report/report.tex`; `get_transition_model()` skips goal states |

The goal **identity** at (9,9) is available from the documented map
specification. The **transition probabilities remain estimated from sampled
data**. Knowing which cell is the goal says nothing about which move reaches it
and nothing about the reward of an unobserved pair.

Two settings were compared on the same 30 datasets, with the same paired
evaluation seeds:

| Setting | Terminal set | Goal-cell states | Value at the goal cell |
|---|---|---|---|
| **A — data-only** | an episode ends there and the reward is the largest observed | terminal only for the masks the data reached; the other masks absorb at −1 | 0 where identified, −100.0 elsewhere |
| **B — known goal identity** | A plus every state on the documented goal cell | all 32 terminal | 0 |

Setting B uses the combined fallback rules for everything else. It supplies the
goal **identity only**:

* It marks all 32 goal-cell states terminal.
* It does **not** inject +100 into any unobserved state-action pair.
* It does **not** reveal any transition probability.
* It keeps every observed estimate and every unobserved-pair rule unchanged.

### 6.2 Results of the diagnostic

* The goal is discovered from the data in **22 of 30** datasets. The 8 missing
  datasets are N = 500 / seed 42, N = 1000 / 42, N = 500 / 123, N = 500 / 456,
  N = 500 / 789, N = 1000 / 789, N = 500 / 1024 and N = 1000 / 1024.
* The goal identity is known from the specification in **30 of 30** datasets.
* In the 8 missing-goal datasets, setting A makes all 32 goal states absorbing
  with V = −100.00 (to 1e−6 tolerance). This is the exact consequence of the
  data-only rule, not a coding accident.
* Setting B changes the policy in **0 of 30** datasets. The largest absolute
  return change is **0.00** and the success rate changes in **0** datasets.
* The evaluation environment still pays +100. A deterministic shortest-path
  walk reaches the goal in 18 steps, receives 100.0 on the last step, and
  reports `goal_reached = True`, `truncated = False`; a scripted policy that
  never uses an estimated model scores 82.48 with 100.0% success over 500
  episodes.

### 6.3 Why the unchanged results do not prove the goal information is irrelevant

In the 8 datasets where the data never identified the goal, **no estimated
state-action pair had a goal-cell successor**. The value of the goal cell can
enter a Q-value only through such a transition. With none present, changing the
goal value from −100 to 0 cannot change any decision. The binding limit in
those datasets is **unobserved transition coverage**, not the terminal value.
A dataset that does contain a transition into the goal could respond to the
terminal value, so the zero change is a property of these 30 datasets, not a
general result.

### 6.4 Status of the diagnostic

The known-goal-identity comparison is a **legitimate specification-informed
diagnostic**, not a data-driven result. It does not replace the data-only
combined experiment and it does not replace the primary results. Its purpose is
to show what the documented map fact costs and buys: the goal cell keeps V = 0
instead of −100, with no injected reward and no new transition information.

## 7. Planning

`estimated_model_vi/plan.py`:

* accepts an `EstimatedMDP` only — `plan()` raises `TypeError` for an
  environment object;
* synchronous Bellman backups over the states that carry an estimate (the
  absorbing and combined variants plan in every non-terminal state);
* the official discount and threshold, `gamma = 0.99`, `theta = 1e-6`;
* maximum-iteration safeguard of 5,000 and a recorded convergence flag;
* greedy extraction with a seeded tie-break (`np.random.default_rng(seed)`,
  states in ascending order), so a seed fixes the policy;
* the value of a state with no estimate stays 0 in the primary and step-prior
  variants; in the absorbing and combined variants every non-terminal state has
  an estimate.

## 8. Evaluation

The frozen policy is a lookup table. Nothing is planned, trained or updated
during evaluation. The protocol is the project's own:

* 5 evaluation seed blocks × 100 episodes = **500 episodes per policy**;
* environment seed `block * 10000 + episode`;
* 200-step limit, success = goal reached;
* the policy digest is checked before and after, and a change stops the run.

**Horizon mismatch.** The evaluation stops at 200 steps, but the estimated MDP
has no step limit and the planner does not model truncation. The discount over
200 steps is `0.99^200 ≈ 0.13`, so the planner values events beyond the
evaluation horizon that the evaluator never reaches. This mismatch is part of
the method as implemented and is not corrected.

## 9. Primary results (unchanged)

These are the primary EM-VI results. They use the dataset-mean self-loop prior
and remain the primary reported experiment. 30 runs (6 budgets × 5 seeds),
15,000 evaluation episodes. Between-seed columns use the five seeds as the
sample: SD with ddof = 1, 95% CI = t(0.975, 4) · SD / √5.

| N | Mean return | SD across seeds | 95% CI | Success | SD (pp) | Mean length | States observed | (s,a) coverage |
|---|---|---|---|---|---|---|---|---|
| 500 | −224.90 | 184.30 | 228.80 | 8.4% | 7.9 | 192.3 | 96 / 3200 | 61.4% |
| 1,000 | −102.90 | 132.48 | 164.47 | 35.0% | 45.9 | 157.4 | 156 / 3200 | 63.8% |
| 2,500 | 9.32 | 77.96 | 96.79 | 75.5% | 28.3 | 101.9 | 260 / 3200 | 66.9% |
| 5,000 | 62.37 | 94.62 | 117.47 | 83.9% | 28.7 | 71.2 | 417 / 3200 | 67.0% |
| 10,000 | 111.79 | 33.87 | 42.04 | 97.6% | 2.4 | 47.8 | 603 / 3200 | 70.2% |
| 20,000 | 139.72 | 3.88 | 4.82 | 99.0% | 1.2 | 30.6 | 812 / 3200 | 72.1% |

All 30 plans converged (1369 iterations on average; one small-budget model
stopped after 78). The mean within-policy episode SD falls from 113.5 (N = 500)
to 23.9 (N = 20,000).

**What the numbers do and do not show.**

* The mean return and the success rate increase with more data over the range
  that was tested, and the between-seed spread becomes much smaller.
* The increase is **not monotonic for every seed**: seed 123 falls from 53.17
  (N = 1,000) to −110.25 (N = 2,500), and seed 456 falls from 105.42
  (N = 5,000) to 66.96 (N = 10,000). A larger dataset can produce a worse
  policy when the extra transitions change which actions look profitable in
  states the policy reaches.
* At N = 500 the policy is close to useless (8.4% success) and the spread is
  wider than the mean. At N = 20,000 it reaches 139.72 ± 3.88 with 99.0%
  success, close to Q-Learning (143.72) but below known-model VI (153.69).
* These are descriptive results for one environment and one behaviour policy.
  They do not establish a general convergence rate.

### Offline model-error diagnostic

Total variation between `P̂` and the true `P`, over the observed `(s,a)` pairs,
computed **after** planning and evaluation, from the saved transitions:

| N | Mean TV | SD | Pairs exact | Mean abs. reward error |
|---|---|---|---|---|
| 500 | 0.135 | 0.012 | 0.0% | 0.0000 |
| 1,000 | 0.129 | 0.012 | 0.0% | 0.0000 |
| 2,500 | 0.124 | 0.008 | 0.0% | 0.0000 |
| 5,000 | 0.124 | 0.006 | 0.0% | 0.0000 |
| 10,000 | 0.122 | 0.004 | 0.0% | 0.0000 |
| 20,000 | 0.118 | 0.004 | 0.0% | 0.0000 |

The error decreases slowly because each state-action pair has four slip
outcomes and a finite sample rarely contains all four with the right
frequencies: no pair is matched exactly, and only about 11% (N = 500) to 14%
(N = 20,000) of the pairs stay within a total-variation distance of 0.05.
Rewards are estimated exactly, as expected.

## 10. Sensitivity analyses (not primary)

All alternatives use the same 30 saved datasets, the same 500 evaluation
episodes per frozen policy and the same planner settings. The primary numbers
are reproduced exactly. The numbers below are descriptive sensitivity results,
not candidates to replace the primary table.

### 10.1 Mean return

| N | Primary | Step prior | Absorbing unknown | Combined |
|---|---|---|---|---|
| 500 | −224.90 ± 228.80 | −240.83 ± 137.86 | −156.37 ± 24.84 | −196.06 ± 73.06 |
| 1,000 | −102.90 ± 164.47 | −65.12 ± 147.00 | −90.80 ± 119.52 | −60.34 ± 167.93 |
| 2,500 | 9.32 ± 96.79 | 12.36 ± 112.17 | 15.47 ± 100.07 | 14.82 ± 117.71 |
| 5,000 | 62.37 ± 117.47 | 55.89 ± 116.93 | 63.37 ± 103.08 | 66.16 ± 111.51 |
| 10,000 | 111.79 ± 42.04 | 94.51 ± 78.13 | 123.18 ± 42.51 | 101.16 ± 68.50 |
| 20,000 | 139.72 ± 4.82 | 138.53 ± 2.71 | 138.20 ± 5.85 | 141.85 ± 8.52 |

Mean ± 95% t-interval over the five data seeds.

### 10.2 Goal success rate (%)

| N | Primary | Step prior | Absorbing unknown | Combined |
|---|---|---|---|---|
| 500 | 8.4 ± 9.8 | 6.2 ± 7.7 | 1.8 ± 1.7 | 2.4 ± 3.4 |
| 1,000 | 35.0 ± 57.0 | 37.8 ± 61.6 | 31.7 ± 53.6 | 37.9 ± 62.8 |
| 2,500 | 75.5 ± 35.1 | 76.9 ± 36.7 | 78.9 ± 34.9 | 78.0 ± 39.4 |
| 5,000 | 83.9 ± 35.6 | 83.0 ± 37.5 | 86.2 ± 29.4 | 86.8 ± 32.9 |
| 10,000 | 97.6 ± 3.0 | 91.0 ± 18.0 | 98.4 ± 3.7 | 91.0 ± 17.5 |
| 20,000 | 99.0 ± 1.5 | 98.9 ± 1.8 | 98.8 ± 1.1 | 99.6 ± 0.9 |

### 10.3 Reading the sensitivity results

* The differences are **not consistently favorable across seeds**. The
  better/worse/equal counts for the combined variant are 1/4/0, 5/0/0, 2/3/0,
  2/3/0, 3/2/0 and 3/2/0 from N = 500 to 20,000, and the between-seed interval
  is usually wider than the difference between variants. Combined minus primary
  is +28.84, +42.56, +5.49, +3.79, −10.64 and +2.14 points.
* The step prior removes the waiting advantage but not the free unknown state.
  The absorbing treatment removes the free unknown state but replaces it with
  an endless loop at the prior reward. The combined treatment removes both and
  uses one stated constant.
* A higher return here measures how well one assumption fits this maze, not how
  much the sampled data say: all variants saw exactly the same transitions.
  Variant selection is therefore **not** based on return.
* Only N = 20,000 passes the strict similarity test (worst return difference
  below 5 points and worst success difference below 2 points). At N = 2,500 and
  5,000 the mean differences are small, but the five-seed spread is large.

## 11. Comparison with the existing algorithms

| Method | Model knowledge | Environment samples | Mean return | Success |
|---|---|---|---|---|
| Official VI | known/original MDP | 0 collected | 153.69 | 100.0% |
| EM-VI, N = 500 | estimated MDP | 500 | −224.90 | 8.4% |
| EM-VI, N = 1,000 | estimated MDP | 1,000 | −102.90 | 35.0% |
| EM-VI, N = 2,500 | estimated MDP | 2,500 | 9.32 | 75.5% |
| EM-VI, N = 5,000 | estimated MDP | 5,000 | 62.37 | 83.9% |
| EM-VI, N = 10,000 | estimated MDP | 10,000 | 111.79 | 97.6% |
| EM-VI, N = 20,000 | estimated MDP | 20,000 | 139.72 | 99.0% |
| Q-Learning | none | training only | 143.72 | 100.0% |
| REINFORCE | none | training only | 119.74 | 100.0% |

**This is not a fair equal-data or equal-compute comparison.** Known-model VI
receives the exact model. EM-VI pays a separate collection phase of N
environment steps and then plans on an estimate. Q-Learning and REINFORCE need
no model and learn from interaction, and their sample budgets are not matched to
N. Planning time (0.03 – 0.30 s per plan here, 8.1 s for all 30) and
environment sampling are different resources and are reported separately in
`em_vi_results.json`.

## 12. Scientific limitations

1. **Five seeds only.** All intervals describe variability over five data
   seeds, not uncertainty about the assumptions or the environment.
2. **Random-policy data collection.** Uniform random actions limit coverage;
   the results say what this behaviour policy supports, not what directed
   exploration would support.
3. **Unknown transition probabilities remain unknown.** The estimator stores
   maximum-likelihood frequencies for observed pairs. It does not recover the
   true probabilities, and 26–42% of the model's state-action cells are
   fallbacks across runs (per-budget mean 28–39%).
4. **The −1 fallback is a modeling assumption, not a learned truth.** It is a
   documented design constant, but the self-loop itself is invented. If the
   reward schedule changes, the constant must change with it.
5. **Absorbing unknown states introduce pessimism.** An unvisited non-goal
   cell is valued as an endless loop at −1 (V = −100). The real cell may be a
   treasure, a trap or an ordinary cell, so this is a deliberately pessimistic
   guess, not an estimate.
6. **Known goal identity does not teach the planner how to reach the goal.**
   It marks the goal terminal and gives V = 0 there. It injects no +100 into an
   unobserved pair, so it does not make an unobserved transition into the goal
   look rewarding. Reaching the goal still requires observed transitions into
   it.
7. **Planning and evaluation horizons differ.** The planner has no step limit;
   the evaluator truncates at 200 steps and treats truncation as non-terminal.
   `0.99^200 ≈ 0.13`.
8. **Return differences are not consistently favorable across seeds.** The
   sign of the alternative-minus-primary difference changes with budget and
   seed, and the seed interval is usually wider than the difference.
9. **This is not a fair equal-data / equal-compute comparison** against
   known-model VI, Q-Learning or REINFORCE. They receive different information
   and spend different resources.
10. **Data-only goal detection is not guaranteed.** In these 30 datasets no
    false terminal state appeared, but a truncated episode whose last reward
    equals the largest observed reward could look terminal in another sample.
11. **The policy table is mostly arbitrary.** Only visited states are planned
    in the primary variant; the other entries are tie-broken defaults. This is
    a coverage limit, not a property of the environment.

## 13. Results policy

* The **primary EM-VI results** in §9 are the primary reported experiment.
* The **alternative priors and absorbing treatments** in §10 are sensitivity
  analyses. They do not replace the primary numbers.
* The **combined** treatment is the most defensible fallback **under its
  explicit assumptions**, not the highest-performing method. Do not present it
  as an improvement in score.
* The **known-goal-identity diagnostic** in §6 is a legitimate
  specification-informed diagnostic. It is not a data-driven method and it is
  not evidence that the data-only combined setting is wrong.
* Never replace the primary results merely because another variant has a higher
  mean return. The primary rule is what the saved result file documents, and
  the alternatives differ by assumption, not by information.

### Recommended methodology wording

> EM-VI estimates transition probabilities and transition-conditioned rewards
> from N uniformly random transitions per seed and plans on the estimated MDP
> with Value Iteration. The primary reported variant fills each unobserved
> action in an observed state with a self-loop at the dataset-mean observed
> reward and leaves states never observed as a source at V = 0. Because that
> mean reward includes positive events, it can make waiting cheaper than a real
> move, so three sensitivity treatments are also reported: a self-loop at the
> documented step reward (−1), an absorbing-unknown treatment that gives
> unvisited non-goal states a self-loop and plans in every non-terminal state,
> and the combination of both. The combined treatment is the most defensible
> fallback under its stated assumptions, but it is not presented as a
> higher-performing method and it does not replace the primary results. The
> goal cell (9,9) is known from the documented map; a diagnostic that uses this
> identity marks all 32 goal-cell states terminal without injecting the +100
> terminal reward or any transition probability. On the 30 saved datasets this
> changes no policy, return or success rate, because in the eight datasets where
> the data do not identify the goal, no estimated state-action pair has a
> goal-cell successor. Known goal identity therefore does not remove the need
> for observed transitions into the goal.

## 14. Reproducibility

```bash
# full experiment: collection, estimation, planning, evaluation, statistics,
# tables and figures (~20 s)
python -m estimated_model_vi.run_all

# after changing only the analysis or the plots
python -m estimated_model_vi.analyze
python -m estimated_model_vi.plots

# small check run (1 seed, N = 500, 10 episodes) -> results/smoke/
python -m estimated_model_vi.run_all --smoke

# sensitivity and diagnostic outputs (read the saved datasets; no new data)
python -m estimated_model_vi.sensitivity
python -m estimated_model_vi.step_reward_prior
python -m estimated_model_vi.combined_diagnostic
python -m estimated_model_vi.goal_identity_diagnostic

# tests (69 EM-VI tests; 160 in the full suite)
python -m pytest tests/test_estimated_model_vi.py -q
python -m pytest tests/ -q
```

Every run of `run_all` hashes the official baseline files before and after and
writes `results/integrity_audit.json`. A change to any of them stops the run.
The goal-identity diagnostic additionally hashes 65 protected files before and
after and writes
`sensitivity/goal_identity/protected_hashes_before_after.json`; all 65 were
unchanged at the freeze.

### Outputs

| Path | Content |
|---|---|
| `data/transitions_seed{42,123,456,789,1024}.npz` | every collected transition and its episode index |
| `data/dataset_index.json` | behaviour policy, RNG derivation, coverage per budget |
| `results/em_vi_results.json` | per-run record: seed, N, model summary, planning, evaluation, digests |
| `results/em_vi_statistics.json` | aggregates per budget with between-seed SD and 95% CI |
| `results/em_vi_diagnostics.json` | offline model-error diagnostic |
| `results/em_vi_tables.md` | the tables above, generated from the JSON |
| `results/integrity_audit.json` | official-file hashes before/after, isolation evidence |
| `results/run_log.json` | environment, commands, seed list, completion facts |
| `results/policies/em_vi_policy_seed{S}_n{N}.npz` | the frozen policy and value table of every reported row |
| `results/audit_summary.json` | final audit: grid completeness, aggregates, hashes, policy digests |
| `sensitivity/SENSITIVITY.md`, `sensitivity/REVIEW_UPDATED.md` | first-pass fallback review and step-prior review |
| `sensitivity/step_reward_prior/STEP_REWARD_PRIOR.md` | step-reward variant tables and checks |
| `sensitivity/combined_step_reward_absorbing/COMBINED_DIAGNOSTIC.md` | four-variant comparison |
| `sensitivity/goal_identity/GOAL_IDENTITY.md` | data-only versus known-goal-identity diagnostic |
| `sensitivity/goal_identity/protected_hashes_before_after.json` | 65 protected-file hashes, before and after |
| `figures/*.pdf`, `figures/*.png` | return, success, coverage, per-seed, model error, comparison |

## 15. Freeze

The EM-VI experiment is **frozen as of 2026-12-12**. No further modeling,
estimation, planning or evaluation change is made. The primary results, the
four fallback variants and the goal-identity diagnostic are complete. This
consolidation changed documentation only.

* No official VI, QL, RF or bonus artifact was modified.
* No experiment result, dataset, model, policy or figure was overwritten.
* The main report and the presentation were not modified.
* The 65 protected files were verified unchanged after the documentation edit.
