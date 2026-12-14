# EM-VI — step-reward prior variant (sensitivity only)

Separate from `results/` and from the earlier sensitivity files.  No transition
was collected again and no primary number was changed.

## Why the step reward is a defensible prior

The reward schedule is a published design constant, not an estimated quantity:

| Event | Reward | Source |
|---|---|---|
| Goal (terminal) | +100 | `config.REWARD_GOAL` |
| Treasure | +20 | `config.REWARD_TREASURE` |
| Trap | -15 | `config.REWARD_TRAP` |
| Ordinary move | -1 | `config.REWARD_STEP` |

The environment pays the ordinary move reward on every non-event move,
including a blocked move.  `config.py` is the single source: the environment
reads the same numbers (`consistent = True`).
The step reward is also the most frequent reward in the sampled data in every
run (`design_equals_modal = True`),
so the design value and the data agree.  The variant therefore uses known
design information for the *unobserved* pairs only, and keeps every observed
transition and reward estimate unchanged.

## Results (same datasets, seeds, budgets and 500 evaluation episodes)

| N | Mean return | SD (seeds) | Success | Mean length | Timeout | Primary length | Primary | Delta | Policy agreement | Prior strictly better | Prior picked |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 500 | -240.83 | ± 111.04 | 6.2% | 193.5 | 93.8% | 192.3 | -224.90 | -15.93 | 82.2% | 2 | 49 |
| 1000 | -65.12 | ± 118.41 | 37.8% | 150.1 | 62.2% | 157.4 | -102.90 | +37.78 | 78.9% | 2 | 81 |
| 2500 | 12.36 | ± 90.36 | 76.9% | 95.4 | 23.1% | 101.9 | 9.32 | +3.04 | 80.4% | 5 | 113 |
| 5000 | 55.89 | ± 94.19 | 83.0% | 77.0 | 17.0% | 71.2 | 62.37 | -6.48 | 80.1% | 3 | 186 |
| 10000 | 94.51 | ± 62.94 | 91.0% | 55.5 | 9.0% | 47.8 | 111.79 | -17.28 | 84.2% | 4 | 213 |
| 20000 | 138.53 | ± 2.18 | 98.9% | 30.6 | 1.1% | 30.6 | 139.72 | -1.19 | 86.8% | 4 | 241 |

"Prior strictly better" counts visited states where the unobserved-pair prior
has a strictly higher value (outside the tie window) than every observed
action.  "Prior picked" counts visited states where the seeded tie-break chose
an unobserved action; with the step reward these are ties at the value floor,
not an incentive.  "Policy agreement" compares the action with the primary
policy on visited states.

## Comparison with the earlier sensitivity variants

| N | Primary | Step prior | Modal prior | Absorbing unknown | Restricted policy |
|---|---|---|---|---|---|
| 500 | -224.90 | -240.83 | -240.83 | -156.37 | -156.43 |
| 1000 | -102.90 | -65.12 | -65.12 | -90.80 | -91.46 |
| 2500 | 9.32 | 12.36 | 12.36 | 15.47 | 15.36 |
| 5000 | 62.37 | 55.89 | 55.89 | 63.37 | 62.48 |
| 10000 | 111.79 | 94.51 | 94.51 | 123.18 | 121.85 |
| 20000 | 139.72 | 138.53 | 138.53 | 138.20 | 136.26 |

## Validation of the estimated model

| Check | Result |
|---|---|
| `probabilities_finite` | pass |
| `probabilities_non_negative` | pass |
| `rewards_finite` | pass |
| `observed_pairs_sum_to_one` | pass |
| `prior_pairs_sum_to_one` | pass |
| `unknown_states_have_no_outcomes` | pass |
| `terminal_states_have_no_outcomes` | pass |
| `terminal_rewards_zero` | pass |
| `prior_is_a_single_outcome` | pass |
| `prior_self_loops` | pass |
| `prior_reward_is_step_cost` | pass |
| `observed_probabilities_unchanged` | pass |
| `observed_rewards_unchanged` | pass |
| `counts_unchanged` | pass |
| `next_states_unchanged` | pass |

The planner receives an `EstimatedMDP` only; `plan()` raises `TypeError` for
anything else.  No true transition model is read during estimation or
planning.

## Limitations

* Unknown non-goal states still keep V = 0.  The planner only updates states
  that carry an estimate, so this optimism remains.
* The self-loop for an unobserved action is still an assumption, not data.
* The step reward is a design constant; if the reward schedule changes the
  constant must change with it.
