# Smart Treasure Hunter — Advanced ML Project (AIE322)

> **Course:** AIE322 — Advanced Machine Learning
> **University:** Alamein International University
> **Faculty:** Computer Science & Engineering
> **Section:** B1C
> **Team (four members):**
> Abanob Yousry Fahmy Abdelmaseh (23101861) — Q-Learning;
> Omar Mohamed Ahmed Abdelal Hussein (23101872) — Value Iteration;
> Peter Moawad Moawad (23101374) — REINFORCE;
> Ahmed Tariq Mohammed Alsaid Youssef (23101354) — Results & Evaluation.
> The full official spelling of the names of Ahmed Tariq and Peter must be
> checked against the registration record; see `CONTRIBUTION_LOG.md`.

A 10×10 gridworld RL environment where three agents learn to navigate from start
(0,0) to goal (9,9), collecting treasures and avoiding traps. All algorithms are
implemented **from scratch using NumPy only** — no PyTorch, TensorFlow, or RL
libraries.

The project also contains the **full optional bonus**: the trained policies are
frozen and evaluated on three held-out environment variants (start distribution,
transition dynamics, reward schedule) plus one strict single-component reward
control (V3b: treasure reward only) to measure robustness under distribution
shift.

Greedy demonstrations of all three agents are recorded in `results/demo/`
(screenshots + animated GIFs of real episodes).

## Project Demo Videos

Three screen recordings of the frozen policies are in one shared Google Drive
folder:

<https://drive.google.com/drive/folders/1N-WP4PoVC8hTRgvfOf5HSbCCGhZsoOW4?usp=sharing>

| Algorithm | File in the folder | Link |
|-----------|--------------------|------|
| Value Iteration | `Value-Itration.mp4` | <https://drive.google.com/file/d/19NFm6qBzirm9OnRElWoxOCpNqvn1Jp31/view> |
| Q-Learning | `Q-Learning.mp4` | <https://drive.google.com/file/d/18JcKeanSRAfKw9BTnEpChFwylF19gIyo/view> |
| REINFORCE | `Reinforce.mp4` | <https://drive.google.com/file/d/16JJw9jwWjngb7qpOkQcdxNTUHF3uOZ0K/view> |

Each video shows one greedy episode of the named algorithm in the real
environment. The mapping follows the file names in the shared folder. The Value
Iteration file keeps the spelling `Value-Itration.mp4` from that folder. The
videos were not re-recorded for this project.

### Algorithms

| Algorithm | Type | Implementation |
|-----------|------|----------------|
| **Value Iteration** | DP, model-based | Bellman optimality equation, full transition model |
| **Q-Learning** | TD, model-free, off-policy | Tabular, ε-greedy with per-episode decay |
| **REINFORCE** | Policy gradient, model-free | NumPy MLP (manual backprop + Adam) |

### Extensions (reported separately, not part of the baseline)

| Extension | Purpose | Result |
|-----------|---------|--------|
| **Tabular Actor-Critic** | Bias--variance comparison with REINFORCE | 134.88 ± 0.09, 100% success (hyperparameters fixed once, not tuned; see report §5.15) |
| **Optimistic-initialisation Q-Learning** | Test whether optimistic values fix the coverage failure | Failed (return −149.24); kept as a negative result |
| **Estimated-Model VI (EM-VI)** | Plan on an MDP estimated from random transitions | Separate extension: mean return −224.9 (N=500) rising to 139.7 (N=20,000); not comparable to known-model VI (report §5.16) |

All three extensions use the same environment, seeds and evaluation protocol, and each relies on its own result files. The official known-model VI remains the official dynamic-programming baseline. Q-Learning and
REINFORCE were tuned on validation seeds; the Actor-Critic was not, so its score
is a lower bound, not its maximum achievable performance. The baseline
checkpoints, JSON files and report tables are unchanged.

### EM-VI: planning on an estimated model (additional experiment)

EM-VI collects random transitions, estimates `P̂` and `R̂` from them, plans with
Value Iteration on the estimate and evaluates the frozen policy on the original
environment. The official known-model VI is untouched and the two are never
mixed in one result file.

The extension documents four fallback treatments on the same 30 datasets: the
primary dataset-mean self-loop prior, a step-reward (−1) self-loop prior, an
absorbing-unknown treatment, and the combined step-reward + absorbing treatment.
The primary results stay primary; the other treatments are sensitivity analyses.
A separate diagnostic compares data-only goal detection with known goal identity
from the documented map at (9,9). The known-identity setting marks the 32
goal-cell states terminal but injects no +100 reward and no transition
probability; it changes no policy, return or success rate in the 30 datasets.
The experiment is frozen; see `experiments/estimated_model_vi/EXPERIMENT.md`.

```bash
python -m estimated_model_vi.run_all      # 6 sample sizes x 5 seeds, ~20 s
python -m estimated_model_vi.run_all --smoke   # tiny check run
pytest tests/test_estimated_model_vi.py -q     # 69 tests
```

Results, statistics, the experiment report, the sensitivity diagnostics and the
figures are in `experiments/estimated_model_vi/`. It owns 69 of the 160 tests.

---

## Quick Start

### Setup

```bash
pip install -r requirements.txt
```

Requires Python ≥ 3.10 with `numpy`, `matplotlib`, `pygame`, `pytest` (and
`scipy` for `analysis_scripts/task4_statistics.py`; Pillow arrives with matplotlib and is used
for the demo GIFs). The project has been run on Python 3.10 and 3.14.

### Main commands

```bash
python main.py validate-map      # map validation (BFS, element counts)
python main.py test              # full test suite (160 tests)
python main.py sanity            # VI reward sanity check
python main.py tune              # 3 configs per learned method (validation seeds)
python main.py train             # VI + 5 QL seeds + 5 REINFORCE seeds
python main.py eval              # evaluation (5 seed blocks × 100 episodes)
python main.py plots             # training / evaluation / policy figures
python main.py bonus             # bonus: evaluate frozen policies on 3 variants
python main.py all               # everything except demo and bonus

# Pygame demo (opens a window)
python main.py demo --method vi
python main.py demo --method ql --fps 3 --pause-key
python main.py demo --method rf --seed 1024 --fps 5
python main.py demo --method vi --variant variant1_start   # any held-out variant

# All three agents, no window, evidence files written
python main.py demo --method all --headless --record results/demo --fps 0

# Analysis and extensions (run from the project root)
python analysis_scripts/sensitivity.py            # alpha / epsilon / lr sweeps
python analysis_scripts/visitation.py             # visitation heatmaps
python analysis_scripts/improved_qlearning.py     # optimistic QL (negative result)
python analysis_scripts/actor_critic_experiment.py
python analysis_scripts/make_comparison_gif.py    # labelled comparison GIF
```

Demo options: `--fps <float>` (steps per second; `0` = as fast as possible),
`--pause-key` (SPACE pauses), `--seed <int>` (checkpoint seed for QL/REINFORCE),
`--headless` (draw off-screen), `--record DIR` (save screenshots + GIF),
`--checkpoints DIR` (checkpoint location). A missing checkpoint prints a short
message and exits with code 1 (no traceback).

### Demonstrations and recording

| What | How |
|------|-----|
| Watch an agent live | `python main.py demo --method vi` (needs a display) |
| Record all three agents | `python main.py demo --method all --headless --record results/demo --fps 0` |
| Faster / slower playback | `--fps 5` / `--fps 1` |
| Another QL or REINFORCE seed | `--seed 1024` |
| Convert a GIF to MP4 (optional) | `ffmpeg -i results/demo/demo_vi.gif -pix_fmt yuv420p demo_vi.mp4` |

The renderer only reads the environment state; the actions come from the frozen
`select_action(..., greedy=True)` calls, so the recording cannot change the
agent. `tests/test_demo.py` checks that the rendered episode is identical to a
plain rollout.

Recorded files in `results/demo/`:

| File | Content |
|------|---------|
| `demo_vi_start.png`, `demo_vi_final.png` | first/last frame of the VI episode |
| `demo_ql_seed42_*.png`, `demo_rf_seed42_*.png` | same for QL and REINFORCE |
| `demo_vi.gif`, `demo_ql_seed42.gif`, `demo_rf_seed42.gif` | full frame sequences |
| `demo_summary.json` | return, steps, treasures, outcome and file paths |
| `comparison_vi_ql_rf.gif` | labelled side-by-side comparison of the three agents (composed from the recorded frames) |
| `comparison_summary.json` | sources and frame count of the comparison GIF |

The episode summaries below come from the recorded rollouts (environment seed
42, σ = 0.10):

| Agent | Return | Steps | Treasures | Outcome |
|-------|--------|-------|-----------|---------|
| Value Iteration | 154.0 | 31 | 4/5 | goal reached |
| Q-Learning (seed 42) | 155.0 | 30 | 4/5 | goal reached |
| REINFORCE (seed 42) | 124.0 | 19 | 2/5 | goal reached |

### Demonstration assets (GIFs)

The animated GIFs are real greedy episodes recorded with the Pygame renderer.
They are not embedded in the PDF (a static document should stay readable), so
they are listed here and referenced by path in the report
(Section "Greedy demonstrations").

| File | Exact path | What it shows |
|------|-----------|---------------|
| Value Iteration episode | `results/demo/demo_vi.gif` | VI walks from (0,0), collects 4/5 treasures, reaches the goal in 31 steps (return 154.0) |
| Q-Learning episode | `results/demo/demo_ql_seed42.gif` | QL seed 42 takes the northern route, 4/5 treasures, goal in 30 steps (return 155.0) |
| REINFORCE episode | `results/demo/demo_rf_seed42.gif` | REINFORCE takes the short two-treasure route, goal in 19 steps (return 124.0) |
| Side-by-side comparison | `results/demo/comparison_vi_ql_rf.gif` | The three recorded episodes composed into one labelled animation |

Screenshots: `results/demo/demo_vi_start.png`, `demo_vi_final.png`,
`demo_ql_seed42_*.png`, `demo_rf_seed42_*.png`; the same final frames are copied
to `report/figures/demo_{vi,ql,rf}.png` for the PDF. All episodes use environment
seed 42 and σ = 0.10; `demo_summary.json` stores the exact outcomes.

To make an MP4 from a GIF (optional, needs ffmpeg):
`ffmpeg -i results/demo/demo_vi.gif -pix_fmt yuv420p demo_vi.mp4`.
No MP4 or video file is stored in the repository.

### Presentation

`presentation/AIE322_Final_Presentation.pptx` is the final deck, built only from
the report, the stored JSON results and the existing figures.
`presentation/SPEAKER_NOTES.md` explains every slide and gives the evidence
behind each number. The deck follows the agreed speaking order: Abanob
(overview, environment, pipeline, Q-Learning), Omar (Value Iteration), Peter
(REINFORCE), Ahmed Tariq (results and evaluation). Every member should be able
to explain the whole project.

### Expected runtime

| Phase | Time |
|-------|------|
| Map validation | < 1 s |
| Test suite (160 tests) | ~27 s |
| Tuning | ~2 min |
| Training (all methods, 5 seeds) | ~1.5 min |
| Evaluation | ~30 s |
| Figures | ~20 s |
| Bonus, exploratory (27,500 episodes + analysis + plots) | ~2 min |
| Bonus, official (`official_bonus.run_all`, 30,000 episodes) | ~80 s |
| Demos + recording (headless) | ~10 s |
| Extensions (sensitivity, visitation, Actor-Critic, QL) | ~5 min |
| **Total** | **~12 min** |

Measured on one machine: AMD Ryzen 7 6800H (8 cores, 16 logical processors),
Windows 11 Home Single Language (build 26300, 26H2), Python 3.10.11,
NumPy 1.26.4, with `OMP_NUM_THREADS=1` and no GPU.
A repeatable check is `python analysis_scripts/timing_benchmark.py`, which
separates training from evaluation and writes
`experiments/results/timing_benchmark.json`. It reports 0.97 s for VI planning,
2.60 s per Q-Learning seed, 12.41 s per REINFORCE seed, and 0.06 / 0.15 / 0.43 s
for 500 greedy evaluation episodes (VI / QL / RF). Timings on other hardware
will differ, and these values do not imply equal computational complexity.

---

## Bonus: robustness under unseen environments

This section describes the exploratory study (five conditions, including the
three-value reward schedule V3). The official compliance run — three single-factor
variants, 30,000 episodes, five seeded Value Iteration planning runs — is the
next section and is audited against the stored policy hashes and per-seed tables
in `experiments/official_bonus/results/`.

### What is evaluated

| Condition | Factor changed | Original | Variant |
|-----------|----------------|----------|---------|
| `original` | — | start (0,0), σ=0.10, training rewards | — |
| `variant1_start` | starting-state distribution | start (0,0) | uniform over 8 south-west cells |
| `variant2_transition` | transition dynamics | σ=0.10 (intended 0.925) | σ=0.30 (intended 0.775) |
| `variant3_reward` | whole reward schedule | +20 treasure, −15 trap, −1 step | +5 treasure, −30 trap, −2 step |
| `variant3b_treasure_only` | one reward component | treasure +20 | treasure +5 (goal, trap, step unchanged) |

`variant3_reward` changes three reward values, so it tests the reward schedule as
one *design* factor but cannot attribute an effect to a single component.
`variant3b_treasure_only` is the strict single-factor control: only the treasure
reward changes. The original V3 condition and its results are kept unchanged.

* The observation/action interfaces, the 200-step episode limit and the success
  definition (goal reached) are identical in every condition.
* **No training, fine-tuning, re-planning or hyper-parameter selection is done on
  any variant.** Only the frozen checkpoints from `experiments/checkpoints/` are
  loaded.
* Protocol: 5 evaluation seed blocks × 100 episodes per frozen policy
  (VI: 1 deterministic policy, QL: 5, REINFORCE: 5) → **27,500 episodes
  (5 conditions × 11 policies × 500)**.
* VI has **one** policy in this exploratory study, computed once from the original
  model. Its 500 episodes are five stochastic evaluation blocks, not training
  seeds. The official run below supplies five seeded planning runs instead.

### Commands

```bash
# 0. Explain the Q-Learning variant-1 collapse (read-only diagnosis, ~5 s)
python -m bonus.ql_variant1_diagnosis

# 1. Run the complete condition × method × seed matrix (~90 s)
python -m bonus.evaluate_robustness

# 2. Regenerate tables, rankings, failure statistics and reward arithmetic
python -m bonus.analysis

# 3. Regenerate the robustness figures (PDF + PNG)
python -m bonus.plots

# or all three at once:
python main.py bonus
```

Optional flags for the evaluation: `--episodes N` (default 100 per seed block),
`--eval-seeds 2000 3000 ...`, `--no-failure-cases`.

### Outputs

| Output | Path |
|--------|------|
| Variant definitions, seeds, protocol | `experiments/results/bonus/variant_config.json` |
| Per-condition/per-method/per-policy summaries | `experiments/results/bonus/robustness_results.json` |
| Flat table | `experiments/results/bonus/robustness_summary.csv` |
| Every per-episode return + success + start | `experiments/results/bonus/robustness_raw.npz` |
| Timed-out episodes with full trajectories | `experiments/results/bonus/failure_cases.json` |
| Rankings, retention, reward arithmetic | `experiments/results/bonus/analysis.json` |
| Generated markdown tables | `experiments/results/bonus/analysis_tables.md` |
| Robustness figures | `report/figures/bonus_*.pdf` (+ PNG) |

### Headline results

| Condition | VI | QL | RF | Ranking |
|-----------|----|----|----|---------|
| Original | 153.69 | 143.72 | 119.74 | VI > QL > RF |
| V1: start | **170.70** | −131.33 (22.1% success) | 31.46 (88.9%) | VI > RF > QL |
| V2: dynamics | 142.38 | 132.32 | 109.33 | VI > QL > RF |
| V3: reward schedule | 65.63 | 69.32 | **72.79** | RF > QL > VI |
| V3b: treasure only | 92.94 | **93.10** | 91.16 | QL ≈ VI > RF |

VI is the most robust method overall (100% success in every condition; best
worst-case retention, 0.61 over the three official variants and 0.43 when the
exploratory V3 condition is also counted), yet it has the lowest return under V3
because its frozen policy still optimises the training reward. Under V3b — where only the
treasure reward changes — the three methods stay within 1.9 points of each
other and the V3 ranking inversion does **not** appear: the VI−QL gap (0.16) is
far inside both 95% CIs. The full analysis, including concrete failure cases and
the reward arithmetic, is in `report/report.pdf` (Section 6).

Why does Q-Learning fail under V1? `python -m bonus.ql_variant1_diagnosis`
measures it from the frozen Q-tables: start states that were never reached during
training keep an all-zero Q-row, every action ties, and the lowest-index
tie-break (UP) walks the agent into a dead end. Other start cells have learned
actions that form a closed loop when entered from the south-west. This is
distribution shift, not a bug; Value Iteration cannot fail this way because its
policy is defined for all 3,200 states.

---

## Official bonus: three single-factor variants, 30,000 episodes

The official set is the original environment plus **V1** (start distribution),
**V2** (transition dynamics) and **V3b** (treasure reward only). V3 is

exploratory and is not part of it. Each variant is verified programmatically:
the changed configuration fields must equal the allowed set, and the flattened
MDP (next states, probabilities, transition rewards) must be identical in every
other entry.

* **Five Value Iteration runs.** VI has no training seed, so five *planning* runs
  were executed with independent random initial value tables and seed-controlled
  tie-breaking, on the original model only (γ = 0.99, θ = 1e-6, 44 iterations,
  about 0.96 s each). All five converge to the **same** policy, so the VI
  between-run SD is exactly 0. This is reported as found.
* **Q-Learning and REINFORCE** reuse the five baseline training runs unchanged.
* **30,000 episodes**: 4 conditions × 3 algorithms × 5 seeds × 500 episodes.
* **Frozen policies:** SHA-256 of every policy array and checkpoint file is taken
  before evaluation and after every condition; a mismatch stops the run. No VI
  planning call occurs during evaluation.
* 2,226 timed-out episodes in total; 21 representative cases are stored with
  start cell, path, action sequence and loop statistics.

### Commands

```bash
# Five seeded VI planning runs (~5 s)
python -m official_bonus.plan_vi

# Everything: variants -> planning -> inventory -> evaluation -> stats -> figures (~80 s)
python -m official_bonus.run_all

# Steps separately
python -m official_bonus.evaluate    # 30,000 frozen-policy episodes
python -m official_bonus.analyze     # tables and statistics
python -m official_bonus.plots       # four figures
```

Outputs: `experiments/official_bonus/checkpoints/` (5 VI checkpoints) and
`experiments/official_bonus/results/` (inventory, planning runs, variant config,
raw episodes, statistics, tables, run log). Baseline files in `experiments/`
are not touched. Figures: `official_bonus_{returns,success,degradation,per_seed}`
in `report/figures/` and `experiments/figures/`.

---

## Project structure

```
advanced_ml_project/
├── main.py                      # CLI entry point
├── config.py                    # all hyperparameters
├── run_experiments.py           # tuning / training / evaluation pipeline
├── validate_map.py              # map validation (BFS, counts)
├── vi_sanity_check.py           # VI reward sanity check
├── numbers_sources.csv          # provenance of every number in the report
├── CONTRIBUTION_LOG.md          # agreed responsibilities of the four members
├── presentation/
│   ├── AIE322_Final_Presentation.pptx  # 15-slide academic deck
│   └── SPEAKER_NOTES.md         # one section of notes per slide
├── project_overview.html        # single-file HTML showcase (offline, images embedded)
│
├── analysis_scripts/            # analysis, audits and extensions (not runtime)
│   ├── task1_compact_ablation.py    # REINFORCE state-encoding ablation
│   ├── task2_figures.py             # box plot, sample efficiency, ablations
│   ├── task3_optimality.py          # exhaustive optimality check (32 subsets)
│   ├── task4_statistics.py          # bootstrap CIs and t-tests
│   ├── task5_instrumented_rf.py     # REINFORCE entropy / gradient norms
│   ├── task6_ql_bimodality.py       # QL bimodality analysis
│   ├── audit_compute.py             # read-only audit computations
│   ├── check_grad_error.py          # finite-difference gradient check
│   ├── sensitivity.py               # alpha / epsilon / learning-rate sweeps
│   ├── visitation.py                # state-visitation heatmaps
│   ├── improved_qlearning.py        # optimistic-initialisation extension
│   ├── actor_critic_experiment.py   # tabular Actor-Critic extension
│   └── make_comparison_gif.py       # side-by-side comparison GIF
│
├── environment/
│   ├── game_env.py              # environment (+ optional start/reward overrides)
│   ├── grid_map.py              # map, cell types, state encoding
│   └── renderer.py              # Pygame renderer and policy replay
│
├── agents/
│   ├── base_agent.py            # common agent interface
│   ├── value_iteration.py       # VI
│   ├── q_learning.py            # Q-Learning (baseline)
│   ├── q_learning_extensions.py # optimistic-initialisation extension
│   ├── reinforce_agent.py       # REINFORCE
│   ├── actor_critic.py          # tabular Actor-Critic extension
│   └── policy_network.py        # NumPy MLP + manual backprop + Adam
│
├── training/                    # trainer.py, utils.py
├── evaluation/                  # evaluator.py, metrics.py, comparison.py
├── visualization/
│   ├── plots.py                 # training curves, convergence, eval bar
│   ├── policy_viz.py            # policy arrows and value heatmaps
│   ├── diagrams.py              # map/state/MDP/algorithm/pipeline diagrams
│   ├── figure_utils.py          # shared PDF + 300-dpi PNG export
│   └── game_viz.py              # Pygame demo entry point
│
├── bonus/
│   ├── variants.py              # variant specs, frozen-policy evaluation
│   ├── evaluate_robustness.py   # full evaluation matrix + raw data
│   ├── analysis.py              # rankings, retention, failure statistics
│   ├── ql_variant1_diagnosis.py # why QL collapses under the V1 start shift
│   └── plots.py                 # robustness figures
│
├── results/demo/                # recorded demo screenshots + GIFs
│
├── tests/                       # 160 tests
│   ├── test_environment.py      # 15 environment tests
│   ├── test_sanity.py           # 4 pre-training sanity checks
│   ├── test_value_iteration.py  # 10 VI tests (incl. reproducibility, ties)
│   ├── test_q_learning.py       # 6 QL tests
│   ├── test_gradient_check.py   # 3 finite-difference checks
│   ├── test_reinforce.py        # 8 REINFORCE tests
│   ├── test_variants.py         # 15 bonus-variant tests
│   ├── test_evaluation.py       # 9 aggregation + reproducibility tests
│   ├── test_demo.py             # 4 renderer / demo tests (headless)
│   ├── test_actor_critic.py     # 5 Actor-Critic interface/update tests
│   └── test_extensions.py       # 3 optimistic QL tests
│
├── experiments/
│   ├── checkpoints/             # trained models (.npz)
│   ├── results/                 # JSON / CSV / NPZ results
│   │   ├── final/               # ablation, optimality, statistics, extensions
│   │   └── bonus/               # variant config, raw data, summaries
│   └── figures/                 # working copies of all figures
│
└── report/
    ├── report.tex               # LaTeX source (primary deliverable)
    ├── report.pdf               # compiled report (LaTeX deliverable)
    ├── final_report.md          # markdown report (secondary)
    └── figures/                 # all figures (PDF vector + PNG)
```

---

## Output locations

| Output | Location |
|--------|----------|
| Map validation | `experiments/results/validate_map.json` |
| VI sanity check | `experiments/results/vi_sanity.json` |
| Tuning | `experiments/results/tuning_results.json` |
| Training summaries | `experiments/results/training_summaries.json` |
| Evaluation | `experiments/results/evaluation_results.json` |
| Demo evidence | `results/demo/` (screenshots, GIFs, summary) |
| Optimality check | `experiments/results/final/optimality_check.json` |
| Statistics | `experiments/results/final/statistics.json` |
| Encoding ablation | `experiments/results/final/ablation_compact.json` |
| QL bimodality | `experiments/results/final/ql_bimodality.json` |
| RF instrumentation | `experiments/results/final/rf_instrumented/` |
| Sensitivity analysis | `experiments/results/final/sensitivity.json` |
| State-visitation statistics | `experiments/results/final/visitation.json` |
| Improved Q-Learning | `experiments/results/final/improved_qlearning.json` |
| Actor-Critic comparison | `experiments/results/final/actor_critic.json` |
| Comparison GIF | `results/demo/comparison_vi_ql_rf.gif` |
| Bonus | `experiments/results/bonus/` |
| Figures | `report/figures/` and `experiments/figures/` |
| Report | `report/report.pdf` |

Regenerate every figure with:

```bash
python main.py plots
python analysis_scripts/task2_figures.py
python -m visualization.diagrams
python -m bonus.plots
python analysis_scripts/sensitivity.py          # sensitivity curves
python analysis_scripts/visitation.py          # visitation heatmaps
python analysis_scripts/improved_qlearning.py  # QL extension
python analysis_scripts/actor_critic_experiment.py
python analysis_scripts/make_comparison_gif.py
```

Build the PDF (from `report/`): `pdflatex report.tex` twice.

---

## Reproducibility

* All random streams are seeded and isolated (environment slip, start sampling,
  agent exploration, weight initialisation).
* `OMP_NUM_THREADS=1` is set for timing runs.
* Training seeds: `[42, 123, 456, 789, 1024]`
* Evaluation seeds: `[2000, 3000, 4000, 5000, 6000]` (disjoint from training)
* Validation seeds: `[7000, 8000, 9000]` (disjoint from both)
* `evaluation_results.json` states its population explicitly. `mean_return` is
  the mean over the evaluated policies and equals `mean(per_policy_means)`;
  best-policy numbers live under `best_policy` and are never aggregated.
  `std_across_policies` is the spread over policies, `pooled_std_return` is the
  per-episode spread. `evaluation.comparison.validate_aggregation` enforces this
  and `tests/test_evaluation.py` re-checks the stored file.
* REINFORCE reproducibility verified: 5/5 seeds reproduce exactly
  (max difference 0.0).
* The bonus writes its full configuration before running and stores every
  per-episode outcome, so the tables can be regenerated or diffed.
* The optional environment overrides are disabled by default; the original
  condition reproduces the benchmark numbers exactly (153.69 / 143.72 / 119.74).

### Known caveats

* Value Iteration is deterministic and has no training seed. It is solved once;
  the five evaluation seed blocks are replicates of the *evaluation*, not of the
  training, and they are not training seeds. The bonus rubric asks for five
  independent training seeds per method; for the planner the requirement is met
  by five stored, seeded planning runs, with seeds, iteration counts and
  residuals recorded, and the report and presentation state plainly that these
  are planning runs, not training runs. The estimated-model extension (EM-VI)
  supplies genuine seed-dependent variability instead: there each seed draws its
  own dataset and plans its own policy. Its reported ± is environment stochasticity (0.30 across blocks),
  not policy-quality variance. At σ=0.10 the Bellman action values contain no
  ties; in the deterministic reconstruction (σ=0) 1,024 of 2,656 states have
  tied actions, which is why the lowest-index tie-break rule is documented.
* Five training seeds characterise the bimodal Q-Learning distribution poorly;
  the aggregate mean is not representative of a single policy.
* Under the reward variants the reward magnitude changes, so absolute returns
  are not comparable across conditions; success, steps, treasures and retention
  are.
* `variant3_reward` changes three reward components at once. It is kept as the
  original experiment; `variant3b_treasure_only` isolates the treasure reward.
