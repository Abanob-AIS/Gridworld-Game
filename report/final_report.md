# Smart Treasure Hunter — Final Report

> **Course:** AIE322 — Advanced Machine Learning  
> **University:** Alamein International University  
> **Faculty:** Computer Science & Engineering  
> **Team (Section B1C, four members):**
> Abanob Yousry Fahmy Abdelmaseh (23101861) — Q-Learning;
> Omar Mohamed Ahmed Abdelal Hussein (23101872) — Value Iteration;
> Peter Moawad Moawad (23101374) — REINFORCE;
> Ahmed Tariq Mohammed Alsaid Youssef (23101354) — Results & Evaluation.
>
> *The names and IDs are those supplied by the team. The official spelling of
> the names of Ahmed Tariq Mohammed Alsaid Youssef and Peter Moawad Moawad is
> pending confirmation against the registration record. The agreed
> responsibility split is in `CONTRIBUTION_LOG.md` and in Section 8 of
> `report/report.pdf`.*
>
> **Primary deliverable:** `report/report.pdf` (LaTeX source: `report/report.tex`).
> This markdown file is the secondary, working version of the report.

---

## 1. Introduction

### 1.1 Problem Statement

This project addresses the design, implementation, and evaluation of reinforcement learning agents in a custom game environment. We implement a 10×10 gridworld called "Smart Treasure Hunter," where an agent must navigate from a start position to a goal while collecting treasures, avoiding traps, and minimizing steps.

### 1.2 Motivation

Reinforcement learning provides a framework for learning optimal sequential decision-making through interaction with an environment. By comparing three fundamentally different RL approaches — Dynamic Programming (Value Iteration), Temporal-Difference learning (Q-Learning), and Policy Gradient (REINFORCE) — we gain insight into their relative strengths, sample efficiency, and practical trade-offs.

### 1.3 Objectives

1. Design and implement a game environment suitable for RL experimentation
2. Implement three RL algorithms from scratch using NumPy only
3. Train and evaluate all agents under comparable conditions
4. Compare performance using rigorous statistical evaluation
5. Discuss limitations, design decisions, and potential improvements

---

## 2. Game Environment Design

### 2.1 Map Layout

The environment is a 10×10 grid with the following elements:

```
    0 1 2 3 4 5 6 7 8 9
  0 A . . W . . . . . .
  1 . W . W . T . W . .
  2 . W . . . . . W . .
  3 . . . W W . . . . T
  4 . T . W . . X . . .
  5 . . . . . W . . W .
  6 W W . . . W . . W .
  7 . . . X . . . . . .
  8 . T . . . W . T . .
  9 . . . . . . . . . G
```

| Element | Symbol | Count | Reward |
|---------|--------|-------|--------|
| Start | A | 1 | — |
| Goal | G | 1 | +100 |
| Wall | W | 16 | — (impassable) |
| Treasure | T | 5 | +20 (one-time) |
| Trap | X | 2 | −15 |
| Empty | . | 75 | −1 (step cost) |

### 2.2 RL Formulation

- **State space:** 100 positions × 32 treasure masks = **3,200 states**
- **Action space:** 4 discrete actions (UP, DOWN, LEFT, RIGHT)
- **Transition model:** Stochastic with SLIP_PROB = 0.1 (intended action executes with P = 0.925)
- **Terminal conditions:** Goal reached (success) or 200 steps (timeout/truncation)
- **Discount factor:** γ = 0.99

### 2.3 Map Validation

Automated validation confirmed: all element counts correct, BFS path exists from start to goal (18 steps), all 5 treasures reachable, and a trap-free path exists.

### 2.4 Algorithm 1: General Agent–Environment Interaction Workflow

All three methods are evaluated by the same `evaluate_policy()` function, so they share one interaction loop. It follows the transition logic of `_deterministic_step()` described in Section 2.2.

```text
INPUT : policy π (VI table, QL table, or REINFORCE network), seeds S, N episodes per seed
OUTPUT: mean and standard deviation of return and length, success rate

FOR each seed k in S DO
    FOR e = 1 TO N DO
        env <- TreasureHunterEnv(slip_prob=0.1, max_steps=200, seed=10000*k+e)
        s <- env.reset()                       # start cell, treasure mask 0
        G <- 0; T <- 0; done <- false
        WHILE not done DO
            a <- π(s)                          # greedy; ties go to lowest action index
            s', r, done, info <- env.step(a)   # slip draw, shared move; done if goal, else if t>=200
            G <- G + r; T <- T + 1; s <- s'
        END WHILE
        store G, T and info[goal_reached] in block k
    END FOR
END FOR
RETURN aggregate statistics of G, T and the success flags
```

The loop is shared, but one statement is method-specific: `a <- π(s)`. VI reads its precomputed policy array, QL takes `argmax_a Q(s,a)` from the frozen Q-table, and REINFORCE encodes the state, runs the network and takes the `argmax` of the softmax output. No Bellman backup, no Q-Learning update, no ε-exploration and no gradient step happens in this loop: training ends before evaluation starts and all policies are frozen.

---

## 3. Algorithm Design

### 3.1 Value Iteration (Dynamic Programming)

**Category:** Model-based, Dynamic Programming

Value Iteration solves the infinite-horizon discounted MDP using the Bellman optimality equation:

$$V(s) = \max_a \sum_{s'} P(s'|s,a) \left[ R(s,a,s') + \gamma V(s') \right]$$

- Requires the full transition model P(s'|s,a)
- Converges to the globally optimal policy
- Goal states are terminal with V = 0 (no bootstrapping)
- **Method-specific assumption:** The 200-step timeout is not modeled in the VI state (infinite-horizon approximation)

**Hyperparameters:** γ = 0.99, θ = 10⁻⁶ (convergence threshold), tie-breaking = lowest action index

### 3.2 Q-Learning (Temporal-Difference)

**Category:** Model-free, off-policy, value-based

$$Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]$$

- **Terminal handling:** No bootstrap on goal (target = r); bootstrap on timeout (truncation is not part of state)
- **Exploration:** ε-greedy with per-episode decay: ε_t = max(ε_min, ε₀ × 0.999^t)
- Reaches ε_min = 0.01 at episode 4,603

**Hyperparameters:** α = 0.1 (selected via tuning), γ = 0.99, ε_decay = 0.999

### 3.3 REINFORCE (Policy Gradient)

**Category:** Model-free, on-policy, policy-based

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta} \left[ \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t|s_t) G_t \right]$$

- **Network:** NumPy MLP — 105 input (one-hot position + treasure bits) → 128 hidden (ReLU) → 4 output (softmax)
- **All implemented manually:** Forward pass, backpropagation, Adam optimizer
- **Variance reduction:** Batch return normalization (10 episodes per batch)
- **Gradient check:** Finite-difference verification passed (max relative error = 6.80×10⁻⁸)
- **Gradient clipping:** Global norm = 1.0 (never triggered in practice — max norm observed: 0.50)

**Hyperparameters:** lr = 0.001, β₁ = 0.9, β₂ = 0.999, entropy_beta = 0.01 (selected via tuning), batch_size = 10

---

## 4. Implementation

### 4.1 Software Architecture

The project follows a modular architecture with separate packages for environment, agents, training, evaluation, and visualization. All parameters are centralized in `config.py`. The environment provides a standard `reset()`/`step()` interface.

**Key design decisions:**
- Single source of truth for transitions: `_deterministic_step()` is shared by `step()` and `get_transition_model()`, preventing divergence
- Separate RNG streams for environment slip and agent randomness (see D5 in `DECISIONS.md` for a minor deviation in REINFORCE)
- `info` dict distinguishes `goal_reached` from `truncated` (design doc D4)

### 4.2 Testing

91 unit tests covering:
- Environment: state encoding, determinism, treasures, traps, goal, truncation, transition model (15 tests)
- Pre-training sanity checks: probability sums, goal terminal, deterministic consistency (4 tests)
- Value Iteration: convergence, valid actions, goal-reaching, save/load, tie-breaking, planner reproducibility, action-value ties (10 tests)
- Q-Learning: update rule, terminal handling, epsilon decay, save/load (6 tests)
- REINFORCE: gradient check (3 tests), softmax stability, returns-to-go, state encoding, smoke training (8 tests)
- Bonus variants: default-path preservation, interface compatibility in all five conditions, start-distribution sampling, invalid-start rejection, reward overrides, transition model, frozen loading (15 tests)
- Evaluation aggregation: mean equals mean of per-policy means, no best-policy contamination, pooled standard deviation, VI block replicates, stored JSON re-validated (9 tests)
- Renderer / demo: rendered episode identical to a plain rollout, headless screenshots + GIF, environment-variant selection, missing-checkpoint message (4 tests)
- Actor-Critic extension: softmax is a distribution, greedy argmax with lowest-index tie-break, sampled actions are valid, one episode updates both tables and logs, save/load round-trip (5 tests)
- Optimistic Q-Learning extension: the baseline still starts at zero, the extension starts optimistic and trains, the initial value survives save/load (3 tests)

---

## 5. Experimental Results

### 5.1 Training Configuration

| Parameter | Value |
|-----------|-------|
| Training episodes | 5,000 |
| Training seeds | [42, 123, 456, 789, 1024] |
| Evaluation seeds | [2000, 3000, 4000, 5000, 6000] |
| Eval episodes per seed | 100 |
| SLIP_PROB | 0.1 |
| γ | 0.99 |

### 5.2 Tuning Results

**Q-Learning:** Best α = 0.1 (val mean = 143.1, next best α = 0.05 at 138.8). **REINFORCE:** Best config C2 with entropy_beta = 0.01 (val mean = 119.624; C1 at 119.611, C3 at 119.582 — differences within 0.042, essentially noise). All tuning on validation seeds [7000, 8000, 9000], disjoint from training and evaluation seeds.

### 5.3 Evaluation Results (Grand Means)

| Metric | Value Iteration | Q-Learning | REINFORCE (greedy) | REINFORCE (sampled) |
|--------|:-:|:-:|:-:|:-:|
| Mean Return | **153.69** | 143.72 ± 7.57 | 119.74 ± 0.48 | 119.83 ± 0.48 |
| Success Rate | 100% | 100% | 100% | 100% |
| Mean Steps | 32.0 | 27.5 | 20.9 | 20.6 |
| Mean Treasures | 4.05 | 3.37 | 1.91 | 1.90 |
| Timeout Fraction | 0% | 0% | 0% | 0% |
| Std across policies | 0.30† | **7.57** | 0.48 | 0.48 |
| Pooled per-episode std | 4.16 | 8.45 | 10.22 | 7.99 |
| Training time | 0.81s | 2.1–2.9s (×5) | 11.8–16.8s (×5) | — |
| Total eval episodes | 500 | 2,500 | 2,500 | 2,500 |

*Table 1: Grand mean evaluation metrics (greedy policy, SLIP_PROB=0.1). QL and RF ± values are the sample standard deviation (n = 5) across the 5 trained policies. †VI std is across 5 eval seeds only (env stochasticity, not policy quality variance). The training times are one measurement per unit from the original run; the repeated benchmark and its machine context are in §5.16.*

**What each number is.** `mean_return` is the unweighted mean of the per-policy
means and therefore equals `mean(per_policy_means)`; `std_across_policies` is the
spread across policies and `pooled_std_return` the per-episode spread over all
2,500 episodes. Best-policy values are kept separately under `best_policy` and
are not reported as results. An earlier version of the pipeline overwrote
`mean_return` with the best policy's mean while keeping all five
`per_policy_means`, so that file mixed two populations (QL: 152.02 next to a
five-policy mean of 143.72, REINFORCE: 120.41 next to 119.74). The aggregation
was rebuilt, `evaluation_results.json` was regenerated through the pipeline, and
`evaluation.comparison.validate_aggregation` plus `tests/test_evaluation.py` now
reject any mixed record.

**Value Iteration is a planner.** VI solves the MDP once from the full
transition model, so it has one deterministic policy, not five training runs. Its
solution is reproducible bit-for-bit (tested). The five evaluation seed blocks
are independent replicates of the *evaluation*; the ±0.30 across them measures
environment stochasticity, not policy-quality variance. Ties matter only for the
tie-break rule: at σ = 0.10 no state has two actions within 10⁻⁹ of the maximum,
while the deterministic reconstruction (σ = 0) has 1,024 tied states out of 2,656,
so the lowest-index rule is documented and tested.

### 5.4 Per-Policy Breakdown

| Method | Seed | Mean Return | Std Return | Mean Steps | Mean Tr. |
|--------|------|:-:|:-:|:-:|:-:|
| VI | all | 153.69 | 4.16 | 32.0 | 4.05 |
| QL | 42 | 152.00 | 5.41 | 31.5 | 3.95 |
| QL | 123 | 138.44 | 4.27 | 24.9 | 3.00 |
| QL | 456 | 138.13 | 4.79 | 24.8 | 2.98 |
| QL | 789 | 138.00 | 5.16 | 24.9 | 3.00 |
| QL | 1024 | 152.02 | 5.55 | 31.4 | 3.95 |
| RF (greedy) | 42 | 119.63 | 9.97 | 20.8 | 1.90 |
| RF (greedy) | 123 | 120.41 | 7.19 | 20.1 | 1.90 |
| RF (greedy) | 456 | 119.99 | 9.06 | 20.7 | 1.91 |
| RF (greedy) | 789 | 119.13 | 13.61 | 21.8 | 1.92 |
| RF (greedy) | 1024 | 119.54 | 10.14 | 21.0 | 1.90 |

*Table 2: Per-policy evaluation (500 episodes each). QL seeds show bimodal behaviour.*

### 5.5 Statistical Comparison

**QL vs VI:** Bootstrap 95% CI of QL mean = [138.14, 149.30]. VI mean (153.69) is outside this CI. One-sample t-test: t = −2.95, p = 0.042 — significant at α = 0.05. **Caveat:** n = 5 policies, bimodal distribution violates normality assumption. The significance is driven by 3/5 QL seeds converging to a suboptimal strategy.

**RF one-hot vs VI:** One-sample t-test: t = −157.6, p ≈ 0. REINFORCE is significantly below VI.

**RF one-hot vs compact:** Welch t-test: t = 3.20, p = 0.033. The one-hot encoding significantly outperforms compact.

### 5.6 Training Curves

[See Figure: `experiments/figures/training_curves.png`]

*Figure 1: Training return curves (100-episode rolling mean) for Q-Learning and REINFORCE across 5 seeds.*

### 5.7 Convergence

**Value Iteration:** Converged in 44 iterations (0.81s) with final delta = 9.71×10⁻⁷.

[See Figure: `experiments/figures/vi_convergence.png`]

*Figure 2: VI convergence — max |ΔV| per iteration (log scale).*

### 5.8 Sample Efficiency

Reference: 90% of VI stochastic mean = 138.32. Q-Learning reaches this between episodes 1,610 (seed 1024) and 4,092 (seed 789), median ~3,458 episodes (~169,000 env steps). REINFORCE never reaches this threshold — its MA(100) plateaus at ~120.

[See Figure: `experiments/figures/sample_efficiency.png`]

*Figure 3: MA(100) training return vs episode for QL and RF. Dashed line: 90% of VI reference (138.3). Triangles: first crossing per QL seed.*

### 5.9 Evaluation Return Distributions

[See Figure: `experiments/figures/boxplot_returns.png`]

*Figure 4: Box plot of per-episode evaluation returns. QL seeds split into two groups: 42/1024 at ~152, 123/456/789 at ~138.*

### 5.10 Bonus — Robustness under unseen environments

The trained policies are frozen and evaluated on five held-out conditions (no
training, fine-tuning or re-planning). Three are the official single-factor
variants and one is the exploratory three-value reward schedule:
**V1** start distribution (uniform over 8 south-west cells), **V2** transition
dynamics (SLIP_PROB 0.10 → 0.30), **V3** reward schedule (treasure +20 → +5,
trap −15 → −30, step −1 → −2), and the strict single-component control
**V3b** (treasure +20 → +5 only; goal +100, trap −15, step −1 unchanged).
Protocol: 5 evaluation seed blocks × 100 episodes per frozen policy →
27,500 episodes in total (5 conditions × 11 policies × 500).

**Value Iteration in this exploratory study.** VI contributes one deterministic
policy, computed once from the original transition model. Its 500 episodes are
five stochastic evaluation blocks, which are replicates of the *evaluation*, not
training runs. Section 5.10b reports a separate official run with five seeded
Value Iteration planning runs.

| Condition | VI | QL | RF | Ranking |
|-----------|----|----|----|---------|
| Original | 153.69 | 143.72 | 119.74 | VI > QL > RF |
| V1: start | **170.70** | −131.33 (success 22.1%) | 31.46 (88.9%) | VI > RF > QL |
| V2: dynamics | 142.38 | 132.32 | 109.33 | VI > QL > RF |
| V3: reward schedule (exploratory) | 65.63 | 69.32 | **72.79** | RF > QL > VI |
| V3b: treasure only (official) | 92.94 | **93.10** | 91.16 | QL ≈ VI > RF |

*Table 3: Exploratory bonus results (mean undiscounted return; five conditions,
including the three-value reward schedule V3). Full table with 95% CIs, success,
steps, treasures and deltas: `experiments/results/bonus/analysis_tables.md`.*

V3 changes three reward values at once, so it tests the reward schedule as one
design factor but cannot attribute an effect to one component. V3b is the strict
single-factor control: only the treasure reward moves (+20 → +5), while goal
(+100), trap (−15), step (−1), start, map and terminals stay at the baseline
values from `config.py`. The original V3 implementation and its results are kept
unchanged.

**Findings.** (i) The new start distribution is the hardest shift: Q-Learning
collapses because its greedy policy loops — some south-west start states were
never visited during training and keep an all-zero Q-row (the lowest-index
tie-break then sends `UP`), and routes learned from the original start form
closed cycles when entered from the south-west (10 logged failures, median 7
distinct cells, up to 71.5% of steps in one cell). REINFORCE loops even more
tightly (median 4 distinct cells, up to 92.5% in one cell). VI improves by
11.1% because its policy is defined for all 3,200 states. (ii) Raising the slip
probability costs every method 7.4–8.7% and keeps 100% success: the ranking is
unchanged. (iii) The reward change reverses the ranking: the frozen VI policy
keeps buying two extra treasures for ten extra steps (+30 under the old
schedule, −10 under V3), while REINFORCE's short two-treasure route is closer to
the new optimum. (iv) Changing **only** the treasure reward (V3b) does not
reproduce the inversion: returns are 92.94 (VI), 93.10 (QL) and 91.16 (RF), the
VI−QL gap of 0.16 is far inside both 95% CIs (±0.31, ±0.38), and REINFORCE is
again last. Retention is 0.61 / 0.65 / 0.76. The V3 inversion is therefore
driven by the trap penalty and step cost, the components V3b leaves at their
training values, not by the treasure reward alone. VI is the most robust method
overall (100% success everywhere; best worst-case retention 0.61 over the three
official variants, 0.43 if the exploratory V3 condition is also counted) yet has
the lowest return under V3.

**Q-Learning under V1 — measured cause, not a bug.**
`python -m bonus.ql_variant1_diagnosis` (read-only; full output in
`experiments/results/bonus/ql_variant1_diagnosis.json`) reports, per frozen
Q-table, that only 1,360–1,574 of the 3,200 states were ever updated during
training from (0,0). Start states that were never reached keep an all-zero
Q-row: every action ties, the lowest-index tie-break picks UP, and the agent
walks into a dead end until the 200-step limit. Other start cells have learned
actions that form a closed loop when entered from the south-west (median 7
distinct cells, up to 71.5% of steps in one cell). Success from the eight starts
is 0.1% / 12.5% / 3.4% / 78.0% / 6.8% for seeds 42/123/456/789/1024 — the
within-method spread is large, which is why the aggregate is 22.1%. This is
distribution shift, not an implementation or evaluation bug, and VI cannot fail
this way because its policy is defined for all states.

*Figures: `report/figures/bonus_returns.pdf`, `bonus_delta.pdf`,
`bonus_success.pdf`, `bonus_retention.pdf`, `bonus_per_policy.pdf`,
`bonus_return_dist.pdf`.*

---

### 5.10b Official compliance run

The rubric asks for at least five independent runs per algorithm and exactly
three single-factor variants. A second, stricter experiment was run and stored
separately in `experiments/official_bonus/`; it changes no number above.

The official set is the original environment plus **V1** (start distribution),
**V2** (dynamics) and **V3b** (treasure reward only). V3 is excluded. Each variant
is verified twice: the changed configuration fields must equal the allowed set,
and the flattened MDP (next states, probabilities, transition rewards) must be
identical in every other entry. For V1 the entire transition model and reward
table are bit-identical; for V2 only the probabilities move (0.775 intended,
0.075 per slip); for V3b only 1,216 transition rewards change, 20 → 5.

**Five seeded planning runs.** VI has no training seed, so five *planning* runs
were done: random initial value table in [−1, 1), terminal values fixed at 0,
original model only, γ = 0.99, θ = 1e-6, and tie-breaking among actions within
the convergence tolerance controlled by the run's seed. All five converge in 44
iterations with a residual below 1e-6 in about 0.96 s. Their policies are
**identical** to each other and to the canonical planner (0 differing entries),
because no state has tied optimal actions. The VI between-run SD is therefore
exactly 0. This is reported as found: independent runs, same unique policy.

**Freezing and volume.** Every policy is hashed (SHA-256 of each array and of the
checkpoint file) before evaluation and after every condition; a mismatch stops
the run. A counter proves that no VI planning call happens during evaluation.
The matrix is 4 conditions × 3 algorithms × 5 seeds × 500 episodes = **30,000
episodes**. Of these, 2,226 are timed-out episodes (1,947 for QL and 278 for
REINFORCE under V1, and one for QL under V2); 21 representative trajectories
are stored.

| Condition | Method | Mean (between-run SD) | Success | Δ% |
|---|---|---|---|---|
| Original | VI | 153.69 (0.00) | 100.0% | — |
| Original | QL | 143.72 (7.57) | 100.0% | — |
| Original | RF | 119.74 (0.48) | 100.0% | — |
| V1: start | VI | 170.70 (0.00) | 100.0% | +11.1% |
| V1: start | QL | −131.33 (90.05) | 22.1% | −191.4% |
| V1: start | RF | 31.46 (35.15) | 88.9% | −73.7% |
| V2: dynamics | VI | 142.38 (0.00) | 100.0% | −7.4% |
| V2: dynamics | QL | 132.32 (5.23) | 100.0% | −7.9% |
| V2: dynamics | RF | 109.33 (0.56) | 100.0% | −8.7% |
| V3b: treasure | VI | 92.94 (0.00) | 100.0% | −39.5% |
| V3b: treasure | QL | 93.10 (0.31) | 100.0% | −35.2% |
| V3b: treasure | RF | 91.16 (0.57) | 100.0% | −23.9% |

*Table 3b: Official compliance run. SD is the standard deviation across the five
runs; 500 episodes per policy per condition. Figures:
`report/figures/official_bonus_{returns,success,degradation,per_seed}.pdf`.
Full data: `experiments/official_bonus/results/`.*

### 5.11 Hyperparameter sensitivity

One hyperparameter was varied at a time on the validation seeds
`[7000, 8000, 9000]` (3 training seeds × 3 × 50 episodes). Every point is an
observed run; nothing is interpolated.

| Method | Parameter | Validation mean ± std |
|--------|-----------|-----------------------|
| QL | α = 0.05 | 138.76 ± 0.12 |
| QL | α = 0.10 | 143.06 ± 7.38 |
| QL | α = 0.20 | 138.83 ± 0.35 |
| QL | ε-decay 0.99 | 138.56 ± 0.40 |
| QL | ε-decay 0.999 | 143.06 ± 7.38 |
| QL | ε-decay 0.9999 | 138.76 ± 0.21 |
| REINFORCE | lr 5e-4 | 118.17 ± 2.87 |
| REINFORCE | lr 1e-3 | 119.63 ± 0.30 |
| REINFORCE | lr 2e-3 | 119.95 ± 0.19 |

![Sensitivity](figures/sensitivity.png)

The curves are flat at about 138.7 except for one configuration where a single
seed discovers the northern route (151.6). The apparent preference for
α = 0.1 and decay 0.999 is therefore route discovery, not a smooth dependence
on the step size. The middle Q-Learning point is the same run as the selected
configuration and reproduces 143.06 exactly. REINFORCE is much less sensitive:
less than two points across a four-fold learning-rate change.

### 5.12 State visitation and failure analysis

Greedy frozen policies were replayed for 100 episodes per policy; visits to
every cell were counted and full-state coverage was measured against the 2,656
non-terminal, non-wall states.

| Condition | Method | Success | Full-state coverage | Unvisited cells | Mean steps |
|-----------|--------|---------|---------------------|-----------------|------------|
| Original | VI | 100% | 4.7% | 18 | 32.2 |
| Original | QL | 100% | 4.1% | 14 | 27.9 |
| Original | RF | 100% | 2.8% | 41 | 20.4 |
| V1 start | VI | 100% | 3.5% | 19 | 34.7 |
| V1 start | QL | 21.6% | 8.0% | 4 | 172.9 |
| V1 start | RF | 89.2% | 2.1% | 56 | 67.4 |

![Visitation, original](figures/visitation_original.png)

![Visitation, V1](figures/visitation_variant1.png)

Under V1, Q-Learning visits more distinct states than either other method and
enters all but four valid cells, yet it fails in 78.4% of episodes. The heatmap
shows a south-west loop rather than progress to the goal. The failure is a
policy failure (looping and all-zero Q-rows at never-trained starts), not a
simple lack of exploration. REINFORCE has the lowest coverage but succeeds
89.2% of the time. Coverage is a diagnostic, not a performance target.

### 5.13 Improved Q-Learning: a rejected candidate

The candidate extension initialised every Q-table entry at 165 (above the
largest optimal value, 134.42) and changed nothing else. It failed:

| Condition | Method | Mean return | Success |
|-----------|--------|-------------|---------|
| Original | Baseline QL | 143.72 | 100% |
| Original | Optimistic QL | −149.24 | 4.7% |
| V1 start | Baseline QL | −131.33 | 22.1% |
| V1 start | Optimistic QL | −176.99 | 0.4% |

![Optimistic Q-Learning](figures/ql_optimistic_comparison.png)

With α = 0.1 and 5,000 episodes the optimistic values are reduced too slowly,
so many actions stay tied and the agent keeps exploring. The extension also
cannot repair unseen start states by construction. The baseline is kept; the
negative result is reported rather than hidden.

### 5.14 Actor-Critic (extension)

A tabular one-step Actor-Critic (softmax actor, state-value critic, TD error as
the advantage) was trained with the same seeds, budget and evaluation protocol
as REINFORCE.

**Tuning effort was not equal, and this must be stated with the number.**
Q-Learning's learning rate and REINFORCE's configuration were selected on the
validation seeds (Section 5.2), and the sensitivity analysis explored three
settings of each. The Actor-Critic was not tuned: its learning rates were fixed
once and never compared with an alternative. The evaluation conditions were
controlled (same reward, episode budget, seeds and greedy protocol), but the
selection effort was not, and the asymmetry works against the extension.
134.88 is therefore a lower bound for this tabular Actor-Critic, not its
maximum achievable performance.

| Method | Mean return | Std across policies | Success | Steps / treasures |
|--------|-------------|---------------------|---------|-------------------|
| REINFORCE | 119.74 | 0.48 | 100% | 20.9 / 1.91 |
| Actor-Critic | 134.88 | 0.09 | 100% | 29.1 / 3.00 |

![Actor-Critic](figures/actor_critic_comparison.png)

Bootstrapping with a learned critic reduces the variance: the five policies
are almost identical (spread 0.09) and the return is about 15 points above
REINFORCE. The comparison is not architecture-controlled (REINFORCE uses a
neural network, the extension a full state table), and only the baselines were
tuned, so the margin describes these fixed settings, not best achievable
performance. It supports the bias–variance explanation, not a general claim
that Actor-Critic is better. The same holds for the gap to Q-Learning
(143.72): it compares a tuned baseline with an untuned extension.

### 5.15 Greedy Demonstrations (Pygame)

Every agent can be watched in the real environment:

```bash
python main.py demo --method vi            # window, live playback
python main.py demo --method ql --seed 1024 --fps 5
python main.py demo --method vi --variant variant1_start   # any held-out variant
python main.py demo --method all --headless --record results/demo --fps 0
```

The actions come from `select_action(..., greedy=True)` on the loaded frozen
checkpoint; the renderer only reads the state, so it cannot change a decision.
`tests/test_demo.py` checks that the rendered episode is identical to a plain
rollout, that `--variant` selects the requested environment, and that a missing
checkpoint prints a clear message (exit code 1) instead of a traceback.
`results/demo/` contains a start and a final screenshot plus a full animated GIF
for each agent, together with `demo_summary.json` and the labelled side-by-side
`comparison_vi_ql_rf.gif`.

| Agent | Return | Steps | Treasures | Outcome |
|-------|:-:|:-:|:-:|:-:|
| Value Iteration | 154.0 | 31 | 4/5 | goal reached |
| Q-Learning (seed 42) | 155.0 | 30 | 4/5 | goal reached |
| REINFORCE (seed 42) | 124.0 | 19 | 2/5 | goal reached |

*Table 4: Outcomes of the recorded greedy episodes (environment seed 42, σ = 0.10).*

![Value Iteration final frame](figures/demo_vi.png)
![Q-Learning final frame](figures/demo_ql.png)
![REINFORCE final frame](figures/demo_rf.png)

*Figure 8: Final frames of the recorded episodes (`report/figures/demo_*.png`).*

**Animated assets.** The GIFs are real greedy episodes and are not embedded in
the PDF. Exact paths:

| File | What it shows |
|------|---------------|
| `results/demo/demo_vi.gif` | VI from (0,0): 4/5 treasures, goal in 31 steps, return 154.0 |
| `results/demo/demo_ql_seed42.gif` | QL seed 42: northern route, 4/5 treasures, goal in 30 steps, return 155.0 |
| `results/demo/demo_rf_seed42.gif` | REINFORCE seed 42: 2/5 treasures, goal in 19 steps, return 124.0 |
| `results/demo/comparison_vi_ql_rf.gif` | the three recordings side by side, labelled |

All use environment seed 42 and σ = 0.10. No video file is stored; an optional
MP4 conversion is in `README.md`.

### 5.15b Screen recordings (Google Drive)

Three short screen recordings show the frozen policy of each core algorithm in
the real environment. They are in one shared folder:

<https://drive.google.com/drive/folders/1N-WP4PoVC8hTRgvfOf5HSbCCGhZsoOW4?usp=sharing>

| Algorithm | File in the folder | Link |
|-----------|--------------------|------|
| Value Iteration | `Value-Itration.mp4` | <https://drive.google.com/file/d/19NFm6qBzirm9OnRElWoxOCpNqvn1Jp31/view> |
| Q-Learning | `Q-Learning.mp4` | <https://drive.google.com/file/d/18JcKeanSRAfKw9BTnEpChFwylF19gIyo/view> |
| REINFORCE | `Reinforce.mp4` | <https://drive.google.com/file/d/16JJw9jwWjngb7qpOkQcdxNTUHF3uOZ0K/view> |

Each video shows one greedy episode of the named algorithm. The mapping follows
the file names in the shared folder. The Value Iteration file keeps the spelling
`Value-Itration.mp4` from that folder. The videos were not re-recorded for this
report.

---

### 5.16 Timing context

The training times in Table 1 were recorded once during the original run, without
CPU or library metadata. `analysis_scripts/timing_benchmark.py` re-measures the
same units with one warm-up and three repetitions and writes
`experiments/results/timing_benchmark.json`. Machine: AMD Ryzen 7 6800H (8 cores,
16 logical processors), Windows 11 Home Single Language (version 10.0.26300,
build 26300, 26H2), Python 3.10.11, NumPy 1.26.4,
SciPy 1.15.3, with `OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 1`.
No GPU is used.

| Unit | Work | Mean ± SD | Median (range) | n |
|------|------|-----------|----------------|---|
| VI transition-model build | 2,656 states × 4 actions | 0.06 ± 0.01 s | 0.05 s (0.05–0.07) | 3 |
| VI planning (`solve`) | 44 sweeps | 0.97 ± 0.03 s | 0.97 s (0.94–1.00) | 3 |
| Q-Learning training | 5,000 episodes, 1 seed | 2.60 ± 0.05 s | 2.60 s (2.55–2.64) | 3 |
| REINFORCE training | 5,000 episodes, 1 seed | 12.41 ± 0.19 s | 12.47 s (12.20–12.56) | 3 |
| Evaluation, VI | 500 greedy episodes | 0.059 ± 0.001 s | 0.059 s (0.057–0.060) | 3 |
| Evaluation, Q-Learning | 500 greedy episodes | 0.150 ± 0.002 s | 0.149 s (0.148–0.152) | 3 |
| Evaluation, REINFORCE | 500 greedy episodes | 0.428 ± 0.008 s | 0.425 s (0.421–0.437) | 3 |

*Table 2: Repeated timing measurements on the project machine.*

**Timer boundaries.** The training timers wrap the episode loop only: they
exclude environment and agent construction, checkpoint saving, plotting and
evaluation. The VI timer starts inside `solve()`, so the 0.06 ± 0.01 s model
build is separate from the 0.81 s / 0.97 s planning time; together they are about
1.03 s to produce one VI policy from the model. Every ± value in the table is one
standard deviation over three runs, not a confidence interval. Environment construction costs
under 0.1 ms and a checkpoint load 1–2 ms. The stored single measurements and the
repeated benchmark agree in range (QL 2.1–2.9 s vs 2.60 s; REINFORCE 11.8–16.8 s
vs 12.41 s; VI 0.81 s vs 0.97 s).

**Not a complexity claim.** The units of work differ: 44 sweeps over 2,656 states
for VI, 2.08–2.44×10⁵ environment interactions for Q-Learning, and 500 batched
gradient updates for REINFORCE. VI's time is planning with a known model; QL/RF
times are episode-based learning without one. The numbers describe this
implementation on this machine and would change on other hardware or with a
vectorised implementation. Obtaining all five policies costs about 13 s (QL) and
62 s (REINFORCE) here, against about 1 s for the single VI solution.

## 6. Discussion

### 6.1 Algorithm Comparison

**Value Iteration** achieves the highest return (153.69) because it computes the exact optimal policy using the full transition model. It is also the fastest to compute (0.81s), but requires model knowledge.

**Q-Learning** approaches VI for its best seeds (152.0 for seeds 42/1024), but its grand mean (143.72) is significantly lower (p = 0.042) due to bimodal convergence: 3/5 seeds converge to a suboptimal 3-treasure strategy (~138). The bimodality is a real exploration-exploitation phenomenon (see §6.3).

**REINFORCE** achieves 100% success rate but collects fewer treasures (~1.9 vs ~4.0), reaching the goal faster (20 steps) but with lower total return (119.74). Its policy is remarkably consistent across seeds (sample SD 0.48) but converges to a strategy that prioritizes reaching the goal over treasure collection.

### 6.2 Reward Optimality: Discounted vs Undiscounted

The VI-deterministic path achieves 157.0 undiscounted return (4 treasures, 28 steps). However, the globally optimal undiscounted return is **168** (all 5 treasures, T2→T3→T0→T1→T4, 38 steps). VI does not find this because it optimizes the **discounted** (γ=0.99) return, where the best solution from the start (125.64) collects only 4 treasures — the extra 10 steps to collect T3 cost more in discount than the +20 reward (marginal discounted value = −0.65; marginal undiscounted value = +11).

This is a legitimate consequence of discounting, not a bug. The evaluation reports undiscounted return by convention, creating an 11-point gap (157 vs 168) between the VI solution and the theoretical undiscounted optimum. The stochastic evaluation mean (153.69) is lower than the deterministic 157 because slips add steps and can miss rewards; the two are not expected to be equal.

**Distance matrix between key locations (BFS shortest path):**

| From \ To | Start | T0 | T1 | T2 | T3 | T4 | Goal |
|-----------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Start | 0 | 8 | 12 | 5 | 11 | 15 | 18 |
| T2 | 5 | 7 | 11 | 0 | 6 | 10 | 13 |
| T3 | 11 | 11 | 13 | 6 | 0 | 8 | 9 |
| T4 | 15 | 9 | 7 | 10 | 8 | 0 | 3 |
| Goal | 18 | 12 | 6 | 13 | 9 | 3 | 0 |

### 6.3 Q-Learning Bimodality (MEASURED)

Two distinct strategies emerge across the 5 QL training seeds:

| Property | Northern loop (seeds 42, 1024) | Southern loop (seeds 123, 456, 789) |
|----------|:---:|:---:|
| Treasure set | {T0, T1, T2, T4} | {T2, T3, T4} |
| Deterministic path steps | 28 | 22 |
| Deterministic return | 157.0 | 142.0 |
| Stochastic eval mean | ~152.0 | ~138.2 |
| V(start, mask=0) | 117.5–118.2 | 112.5–113.2 |

The split occurs during early training: seeds that discover the northern loop (T0→T1) during high-ε exploration (ε > 0.3 before episode ~1000) continue to refine it. Seeds that lock into the shorter southern route (T2→T3) early never recover, because by the time ε drops to 0.01 (episode 4,603), exploration is insufficient to discover the alternative. The fraction of training episodes collecting ≥4 treasures reaches 85–94% for the high seeds but drops to 0% by episode 2,500 for the low seeds.

HYPOTHESIS (not tested): the divergence depends on the specific random trajectory during the first ~1000 episodes.

### 6.4 REINFORCE Learning Dynamics (MEASURED)

| Property | Value |
|----------|-------|
| Policy updates | 500 (5000 episodes ÷ 10 per batch) |
| Entropy: start → end | 1.386 → 0.20–0.27 nats (max ln(4) = 1.386) |
| Gradient clips | 0 / 500 (0%) across all seeds |
| NaN events | 0 |
| Max gradient norm | 0.50 (threshold: 1.0) |
| Plateau confirmed | Diffs (last500 − prev500) all within ±0.63 |

Entropy drops substantially but does not collapse to zero. The policy becomes selective (favoring the fastest path to goal via T2→T4) but retains some stochasticity. No gradient instability was observed.

### 6.5 Why REINFORCE Underperforms

REINFORCE's lower return (119.74 vs 153.69) is expected:
1. **Function approximation vs tabular:** The MLP cannot represent the optimal policy as precisely as a lookup table in a 3,200-state MDP.
2. **High variance:** Monte-Carlo returns have high variance despite batch normalization.
3. **On-policy limitation:** Cannot reuse experience from earlier policies.
4. **Limited updates:** Only 500 gradient updates (10 episodes/batch × 5000 episodes), compared to QL's 200,000+ per-step Q-updates.

### 6.6 State Representation Ablation

The compact encoding (7-dim: row, col, 5 treasure bits) catastrophically fails with the same MLP architecture:

| Encoding | Grand mean return | Std across policies | Success rate |
|----------|:-:|:-:|:-:|
| **One-hot (105-dim)** | **119.74 ± 0.48** | 0.48 | 100% |
| Compact (7-dim) | 23.13 ± 60.42 | 60.42 | 85% |

Welch t-test: t = 3.20, p = 0.033 (significant at α = 0.05). Two of the five compact seeds produce negative mean returns (−74.85 and −19.70), indicating the policy often fails to reach the goal. The one-hot encoding provides a unique input vector per grid cell, which the single-hidden-layer MLP can learn to map to position-specific actions. The 7-dim compact input requires the network to generalize from continuous coordinates, which a 128-unit single-layer MLP cannot accomplish for this 100-cell grid.

[See Figure: `experiments/figures/ablation_comparison.png`]

*Figure 5: Compact vs one-hot REINFORCE — training curves (left) and final evaluation returns (right).*

### 6.7 Tuning Observations

The REINFORCE tuning grid shows all three configs within 0.042 of each other (119.58–119.62). The selection of C2 (entropy_beta=0.01) over C1 (entropy_beta=0.0) is not evidence that entropy bonus helps — the margin of 0.013 is well within noise for n=3 validation seeds.

### 6.8 Limitations

1. **Small sample of training seeds (n=5):** QL bimodality means the grand mean depends heavily on the seed split. More seeds would better characterize the bimodal distribution.
2. **QL bimodality makes aggregate statistics misleading:** The grand mean (143.72) is not representative of either strategy group. Per-group analysis is more informative.
3. **Stochastic evaluation (SLIP_PROB=0.1):** All eval episodes include environment stochasticity. Deterministic rollouts (SLIP_PROB=0) would isolate policy quality.
4. **REINFORCE architecture limited:** Single hidden layer, 128 units, 500 updates. A deeper network, more training, or a learned baseline could potentially improve performance.
5. **Value Iteration has no training seed:** the official run supplies five seeded planning runs, but all converge to the same unique policy. The five-seed requirement is met by five stored, seeded planning runs with their iteration counts and residuals; the zero variance is a property of the MDP, not an estimate of policy variance, and these are planning runs, not training runs. The estimated-model extension (EM-VI) provides genuine seed-dependent variability instead, because each seed draws its own dataset and plans its own policy.
6. **VI optimizes discounted return (γ=0.99):** The evaluation reports undiscounted return. This creates an 11-point gap between VI's path (157) and the undiscounted optimum (168). See §6.2.
7. **RNG deviation (D5):** REINFORCE uses the same seed for weight-init and action-sampling RNGs (separate generators). See `DECISIONS.md`.
8. **Training return not directly comparable across methods:** QL trains with ε-greedy (exploration overhead), REINFORCE trains with stochastic policy. Evaluation returns (greedy) are the fair comparison.
9. **Fixed map:** Results may not generalize to different grid layouts.
10. **Unequal tuning effort:** Q-Learning and REINFORCE were tuned on validation seeds, the Actor-Critic was not. Evaluation conditions were controlled, but the Actor-Critic result (134.88) is a lower bound, not its maximum achievable performance, and no ranking is claimed from it.

---

## 7. Conclusion

We successfully designed, implemented, and evaluated three reinforcement learning agents on a custom gridworld environment. All algorithms were implemented from scratch using NumPy, demonstrating deep understanding of RL fundamentals.

Key findings:
- **Value Iteration** provides the theoretical optimal as a benchmark (mean return 153.69), optimizing the discounted return
- **Q-Learning** grand mean is 143.72 ± 7.57, with bimodal convergence: 2/5 seeds find the VI-equivalent 4-treasure strategy (~152), while 3/5 seeds converge to a 3-treasure strategy (~138)
- **REINFORCE** achieves reliable goal-reaching (100% success, mean return 119.74 ± 0.48) with a consistent 2-treasure strategy, but cannot match tabular methods in this 3,200-state MDP
- **State representation matters:** One-hot encoding (105-dim) dramatically outperforms compact (7-dim) for the same MLP architecture (p = 0.033)

The project demonstrates the fundamental trade-offs between model-based vs. model-free, tabular vs. function approximation, and value-based vs. policy-based methods in reinforcement learning.

---

## Appendix A: Method-Specific Differences

| Aspect | Value Iteration | Q-Learning | REINFORCE |
|--------|----------------|------------|-----------|
| Uses transition model | Yes | No | No |
| State representation | Integer index | Integer index | 105-dim one-hot vector |
| Goal terminal handling | V(goal) = 0 | target = r (no bootstrap) | Full MC return |
| Timeout handling | Not modeled | Bootstrap from Q(s') | Full MC return |
| Training episodes | N/A (solved) | 5,000 | 5,000 |
| Stochasticity | Exact expectations | ε-greedy sampling | Stochastic policy |

## Appendix B: Tuning Grid Results

### Q-Learning

| α | Val Seed 7000 | Val Seed 8000 | Val Seed 9000 | Mean |
|---|:---:|:---:|:---:|:---:|
| 0.05 | 138.9 | 138.6 | 138.8 | 138.8 |
| **0.1** | **151.6** | **138.9** | **138.7** | **143.1** |
| 0.2 | 138.4 | 139.0 | 139.1 | 138.8 |

### REINFORCE

| Config | β | batch | Val Seed 7000 | Val Seed 8000 | Val Seed 9000 | Mean |
|--------|---|-------|:---:|:---:|:---:|:---:|
| C1 | 0.0 | 10 | 119.5 | 119.4 | 119.9 | 119.611 |
| **C2** | **0.01** | **10** | **119.7** | **119.8** | **119.4** | **119.624** |
| C3 | 0.0 | 5 | 120.3 | 119.1 | 119.4 | 119.582 |

*All three RF configs within 0.042 of each other — selection essentially arbitrary.*

## Appendix C: Entropy & Gradient Dynamics

[See Figure: `experiments/figures/entropy_and_gradnorm.png`]

*Figure 6: REINFORCE policy entropy (left) and gradient norm (right) per update across 5 seeds. Entropy drops from ln(4)≈1.386 to 0.20–0.27 nats. No gradient clips triggered (max norm = 0.50 vs threshold 1.0).*

## Appendix D: Per-Treasure Frequency

[See Figure: `experiments/figures/per_treasure_freq.png`]

*Figure 7: Collection frequency of each treasure T0–T4 by method. QL shows two distinct strategy groups.*

---

> **Status:** the implementation, experiments, bonus study, diagrams, demos,
> presentation and LaTeX report are complete. The team data is in this header,
> in `CONTRIBUTION_LOG.md` and on the title page of `report/report.tex`.
> Prepare the oral discussion around Section 6 of `report/report.pdf` (robustness
> and failure modes) and Section 6.2 (discounted vs. undiscounted optimality).
