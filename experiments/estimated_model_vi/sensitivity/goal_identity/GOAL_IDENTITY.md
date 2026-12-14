# EM-VI diagnostic — is the goal known, and does the absorbing fallback eat it?

This is a **diagnostic experiment**, not the primary EM-VI result.  Nothing in
`results/`, in the sensitivity files, in the step-reward files or in the
combined files was changed.  No transition was collected, no agent was trained
and no official experiment was run.  Every output of this experiment is in this
folder.

## The question

The combined diagnostic reports that the goal is identified from the sampled
data in 22 of
30 datasets.  In the other
8 the absorbing-unknown treatment
also covers the goal cell.  The question is whether that turns a real terminal
goal into an unknown absorbing state with value -100, and whether that stops the
planner from reaching the goal.

## 1. How the environment represents and recognises the goal

| Fact | Value | Source |
|---|---|---|
| Goal position | (9, 9) | `environment/grid_map.py`, `_RAW_MAP` marks the cell `G`; `MAP_INFO.goal_pos` |
| Goal cell type | `CELL_GOAL` = 5 | `environment/grid_map.py` |
| Goal states | 32 states on that cell, one per treasure mask | `state_id(pos_index, treasure_mask)` |
| Termination | `step()` sets `done` when the agent is on `goal_pos` | `environment/game_env.py` |
| Terminal reward | +100 | `config.REWARD_GOAL`, documented in the report |
| Terminal value | `V = 0`, no bootstrap | `report/report.tex`, `get_transition_model()` skips goal states |

So the goal identity is a **map fact** of the documented environment
specification.  It is not a transition probability and not a reward
observation: knowing that (9,9) is the goal says nothing about which move
reaches it, nor what any unobserved pair pays.  Under this specification the
goal identity is legitimately known, and the data-only terminal detection in
the current implementation is stricter than the information the experiment
actually has.

## 2. What the estimated model does with the goal

| Setting | Terminal set | Goal-cell states | Value at the goal cell |
|---|---|---|---|
| A — data-only (current) | an episode ends there and the reward is the largest observed | terminal only where the data reached that exact mask state; the other masks absorb at -1 | 0 where identified, -100.0 elsewhere |
| B — known goal identity | A plus every state on the documented goal cell | all 32 terminal | 0 |

B supplies the identity only.  Every transition probability, every reward of an
observed transition and every unobserved-pair fallback is the same as in A.  In
particular B does **not** put +100 into any unobserved pair.

Per-dataset detail (both settings, same dataset, same seed):

| N | Seed | Goal from data | Goal from spec | A: goal terminal / absorbing | A: V(goal) | B: goal terminal / absorbing | B: V(goal) | Observed pairs into goal | Goal reward in model | A return | A success % | B return | B success % | Policy A vs B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 500 | 42 | no | yes | 0 / 32 | -100.00 | 32 / 0 | 0.00 | 0 | no | -156.54 | 1.0 | -156.54 | 1.0 | same |
| 1000 | 42 | no | yes | 0 / 32 | -100.00 | 32 / 0 | 0.00 | 0 | no | -124.92 | 0.6 | -124.92 | 0.6 | same |
| 2500 | 42 | yes | yes | 1 / 31 | -96.87 | 32 / 0 | 0.00 | 1 | yes | 88.65 | 97.4 | 88.65 | 97.4 | same |
| 5000 | 42 | yes | yes | 4 / 28 | -87.50 | 32 / 0 | 0.00 | 5 | yes | 135.43 | 100.0 | 135.43 | 100.0 | same |
| 10000 | 42 | yes | yes | 8 / 24 | -75.00 | 32 / 0 | 0.00 | 11 | yes | 137.34 | 100.0 | 137.34 | 100.0 | same |
| 20000 | 42 | yes | yes | 12 / 20 | -62.50 | 32 / 0 | 0.00 | 16 | yes | 137.92 | 100.0 | 137.92 | 100.0 | same |
| 500 | 123 | no | yes | 0 / 32 | -100.00 | 32 / 0 | 0.00 | 0 | no | -160.61 | 0.2 | -160.61 | 0.2 | same |
| 1000 | 123 | yes | yes | 3 / 29 | -90.62 | 32 / 0 | 0.00 | 3 | yes | 54.30 | 90.6 | 54.30 | 90.6 | same |
| 2500 | 123 | yes | yes | 4 / 28 | -87.50 | 32 / 0 | 0.00 | 4 | yes | -143.98 | 22.6 | -143.98 | 22.6 | same |
| 5000 | 123 | yes | yes | 4 / 28 | -87.50 | 32 / 0 | 0.00 | 4 | yes | -88.62 | 39.4 | -88.62 | 39.4 | same |
| 10000 | 123 | yes | yes | 8 / 24 | -75.00 | 32 / 0 | 0.00 | 9 | yes | 136.43 | 99.6 | 136.43 | 99.6 | same |
| 20000 | 123 | yes | yes | 9 / 23 | -71.87 | 32 / 0 | 0.00 | 10 | yes | 136.20 | 99.6 | 136.20 | 99.6 | same |
| 500 | 456 | no | yes | 0 / 32 | -100.00 | 32 / 0 | 0.00 | 0 | no | -149.66 | 5.8 | -149.66 | 5.8 | same |
| 1000 | 456 | yes | yes | 1 / 31 | -96.87 | 32 / 0 | 0.00 | 1 | yes | 113.91 | 96.0 | 113.91 | 96.0 | same |
| 2500 | 456 | yes | yes | 1 / 31 | -96.87 | 32 / 0 | 0.00 | 1 | yes | 0.09 | 81.0 | 0.09 | 81.0 | same |
| 5000 | 456 | yes | yes | 3 / 29 | -90.62 | 32 / 0 | 0.00 | 3 | yes | 84.84 | 96.6 | 84.84 | 96.6 | same |
| 10000 | 456 | yes | yes | 3 / 29 | -90.62 | 32 / 0 | 0.00 | 3 | yes | 62.13 | 89.0 | 62.13 | 89.0 | same |
| 20000 | 456 | yes | yes | 7 / 25 | -78.12 | 32 / 0 | 0.00 | 7 | yes | 151.11 | 100.0 | 151.11 | 100.0 | same |
| 500 | 789 | no | yes | 0 / 32 | -100.00 | 32 / 0 | 0.00 | 0 | no | -284.29 | 5.0 | -284.29 | 5.0 | same |
| 1000 | 789 | no | yes | 0 / 32 | -100.00 | 32 / 0 | 0.00 | 0 | no | -159.16 | 1.0 | -159.16 | 1.0 | same |
| 2500 | 789 | yes | yes | 2 / 30 | -93.75 | 32 / 0 | 0.00 | 2 | yes | 57.26 | 97.4 | 57.26 | 97.4 | same |
| 5000 | 789 | yes | yes | 2 / 30 | -93.75 | 32 / 0 | 0.00 | 2 | yes | 121.14 | 99.8 | 121.14 | 99.8 | same |
| 10000 | 789 | yes | yes | 4 / 28 | -87.50 | 32 / 0 | 0.00 | 4 | yes | 23.40 | 67.2 | 23.40 | 67.2 | same |
| 20000 | 789 | yes | yes | 6 / 26 | -81.25 | 32 / 0 | 0.00 | 6 | yes | 136.77 | 100.0 | 136.77 | 100.0 | same |
| 500 | 1024 | no | yes | 0 / 32 | -100.00 | 32 / 0 | 0.00 | 0 | no | -229.19 | 0.0 | -229.19 | 0.0 | same |
| 1000 | 1024 | no | yes | 0 / 32 | -100.00 | 32 / 0 | 0.00 | 0 | no | -185.82 | 1.4 | -185.82 | 1.4 | same |
| 2500 | 1024 | yes | yes | 1 / 31 | -96.87 | 32 / 0 | 0.00 | 1 | yes | 72.06 | 91.8 | 72.06 | 91.8 | same |
| 5000 | 1024 | yes | yes | 2 / 30 | -93.75 | 32 / 0 | 0.00 | 3 | yes | 78.01 | 98.2 | 78.01 | 98.2 | same |
| 10000 | 1024 | yes | yes | 4 / 28 | -87.50 | 32 / 0 | 0.00 | 6 | yes | 146.49 | 99.4 | 146.49 | 99.4 | same |
| 20000 | 1024 | yes | yes | 7 / 25 | -78.12 | 32 / 0 | 0.00 | 11 | yes | 147.27 | 98.4 | 147.27 | 98.4 | same |

"Goal terminal / absorbing" counts the 32 goal-cell states.
"Observed pairs into goal" counts the estimated (s, a) pairs that actually have
a goal-cell successor with non-zero probability, i.e. the only route by which
the value of the goal cell can enter a Q-value.

## 3. Answers

**Is the goal discovered from sampled data in all datasets?**
No: 22 of 30.
Missing: N=500, seed=42, N=1000, seed=42, N=500, seed=123, N=500, seed=456, N=500, seed=789, N=1000, seed=789, N=500, seed=1024, N=1000, seed=1024.

**Is it independently known from the specification?**
Yes, in all 30 datasets.  The goal cell is part of the
documented map, not an estimated quantity.  Note that only the *identity* is
known: the reward paid on arrival appears in the estimated model only if a
recorded transition ends there.

**Is the real goal treated as an absorbing unknown state at -100?**
In the current setting A, yes, in the
8
datasets where the data never reaches the goal: every goal-cell state absorbs
at -1 and its planned value is the value floor
-100.00 (to the 1e-06 convergence
tolerance).  In the
other 22 datasets only the goal-cell mask
states that the data reached are terminal; the other mask states of the same
cell are still absorbing at -100, but no observed pair leads into them.

**Does that prevent the planner from intentionally reaching the goal?**
Not by itself.  In the 8 datasets
where the goal is missing, the number of estimated pairs leading into the goal
cell is
0 out of
8 datasets.  A goal that no recorded
transition ever enters has no route into any estimated Q-value, so the -100
cannot act as a penalty on a known route: the missing route is the binding
limit, not the value of the absorbing state.  Setting B confirms this: with the
goal identity supplied, the policy changes in
0 of 30
datasets, the largest absolute return change is
0.00, and the success rate changes in
0 datasets.

**Does the evaluation environment still award +100 when the agent reaches the
goal?**
Yes.  The evaluator runs the real `TreasureHunterEnv` and defines success from
`info['goal_reached']`, i.e. the agent standing on `goal_pos`, so the estimated
model is not consulted.  Two checks:

* A deterministic shortest-path walk through the public interface reaches the
  goal in 18 steps and receives
  100.0 on the last step
  (`goal_reached = True`,
  `truncated = False`).
* A scripted shortest-path policy that uses no estimated model scores
  82.48 with
  100.0% success over
  500 episodes, so the goal reward is paid to policies that
  never saw an estimated model.

## 4. Aggregate results of the two settings

| N | Goal identified | A return | B return | B − A | A success % | B success % | Identical policies | Policy agreement (observed states) | V(goal) A | V(goal) B |
|---|---|---|---|---|---|---|---|---|---|---|
| 500 | 0/5 | -196.06 ± 73.06 | -196.06 ± 73.06 | 0.00 ± 0.00 | 2.4 ± 3.4 | 2.4 ± 3.4 | 5/5 | 100.0% | -100.00 | 0.00 |
| 1000 | 2/5 | -60.34 ± 167.93 | -60.34 ± 167.93 | 0.00 ± 0.00 | 37.9 ± 62.8 | 37.9 ± 62.8 | 5/5 | 100.0% | -97.50 | 0.00 |
| 2500 | 5/5 | 14.82 ± 117.71 | 14.82 ± 117.71 | 0.00 ± 0.00 | 78.0 ± 39.4 | 78.0 ± 39.4 | 5/5 | 100.0% | -94.37 | 0.00 |
| 5000 | 5/5 | 66.16 ± 111.51 | 66.16 ± 111.51 | 0.00 ± 0.00 | 86.8 ± 32.9 | 86.8 ± 32.9 | 5/5 | 100.0% | -90.62 | 0.00 |
| 10000 | 5/5 | 101.16 ± 68.50 | 101.16 ± 68.50 | 0.00 ± 0.00 | 91.0 ± 17.5 | 91.0 ± 17.5 | 5/5 | 100.0% | -83.12 | 0.00 |
| 20000 | 5/5 | 141.85 ± 8.52 | 141.85 ± 8.52 | 0.00 ± 0.00 | 99.6 ± 0.9 | 99.6 ± 0.9 | 5/5 | 100.0% | -74.37 | 0.00 |

Returns are mean ± 95% t-interval over the five data seeds.  The paired
difference B − A uses the same 500 evaluation episodes for both settings.

## 5. Conclusion

* **The combined experiment is methodologically valid as a data-only
  experiment.**  Its stated information assumption is "everything except the
  recorded transitions is unknown", and under that assumption the goal identity
  is genuinely not identifiable when no episode reaches it.  The reported
  22/30 number is correct, and the -100 goal value is the exact consequence of
  the stated rule, not a coding accident.
* **But the data-only treatment is unnecessarily pessimistic for the stated
  problem.**  The goal cell is part of the documented map, so a study of this
  game may legitimately treat the goal identity as known.  Setting B shows what
  that costs and what it buys: the goal cell keeps the terminal value 0 instead
  of -100, with no change to any transition probability, no injected reward and
  no invented observation.  On these 30 datasets B changes no policy and no
  return, because the binding limit is the unobserved transition into the goal,
  not the terminal value.
* **Therefore the -100 goal value does not invalidate the combined results.**
  It is a documented consequence of the data-only terminal set.  The report
  should name it as such, together with the fact that the goal identity is known
  from the specification and that using it (setting B) leaves the measured
  results unchanged.
* **Variant selection is not based on return.**  The returns of A and B are
  identical here; if they had differed, B would still be justified by the
  documented map, not by the score.

## 6. Checks

| Check | Result |
|---|---|
| `all_settings_valid` | pass |
| `A_reproduces_stored_policy` | pass |
| `A_reproduces_stored_return` | pass |
| `goal_absent_datasets_match_stored_report` | pass |
| `all_plans_converged` | pass |
| `goal_states_never_a_source` | pass |
| `B_changes_only_the_goal_cell` | pass |
| `B_keeps_observed_estimates` | pass |
| `environment_probe_pays_goal_reward` | pass |
| `environment_probe_ends_at_goal` | pass |
| `scripted_policy_still_reaches_goal` | pass |
| `reproducible` | pass |

* Protected files hashed before and after the run:
  65 files,
  unchanged: **True**.
  Full hashes: `protected_hashes_before_after.json`.
* Reproducibility: rebuild and replan with the same dataset and seed gives the
  same model, policy, values and iteration count for both settings:
  **True**.
* Setting A reproduces the stored combined policy and return on all 30
  datasets: **True**,
  **True**.

## 7. Limitations

* Setting B uses the goal *identity* only.  The +100 on arrival is not injected
  into unobserved pairs, so B does not teach the planner that entering the goal
  is rewarding.  A setting that also supplied the documented terminal reward
  would be a stronger known-information setting, and it is not tested here.
* The terminal set from data can only mark states that a recorded episode
  actually ended on.  In these 30 datasets no false terminal state appeared
  (count: 0), but the rule is not
  guaranteed to be free of them in general: a truncated episode whose last
  reward equals the largest observed reward would look terminal.
* Five data seeds per budget; the intervals describe seed variability, not the
  uncertainty of the assumptions.
* Nothing here replaces the primary, step-prior, absorbing or combined results,
  and no number in those files was recomputed into them.
