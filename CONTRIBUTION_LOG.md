# Contribution Log — Smart Treasure Hunter (AIE322)

> **Course:** AIE322 — Advanced Machine Learning
> **Section:** B1C
> **Team (four members):**
>
> | Member | Student ID | Core algorithm | Bonus task | Presentation |
> |--------|-----------|----------------|------------|--------------|
> | Abanob Yousry Fahmy Abdelmaseh | 23101861 | Q-Learning | Variant 1 (new start distribution) | Overview, environment, pipeline, Q-Learning |
> | Omar Mohamed Ahmed Abdelal Hussein | 23101872 | Value Iteration | Variant 3 and Actor-Critic | Value Iteration |
> | Peter Moawad Moawad | 23101374 | REINFORCE | Variant 2 and Optimistic Q-Learning | REINFORCE |
> | Ahmed Tariq Mohammed Alsaid Youssef | 23101354 | Results and evaluation | Estimated-Model VI and consolidated bonus results | Results and evaluation |
>
> The names and IDs are those supplied by the team. The official spelling of
> the names of Ahmed Tariq Mohammed Alsaid Youssef and Peter Moawad Moawad is
> pending confirmation against the registration record.

## What this document is, and what it is not

This log records the **agreed responsibility distribution** of the four members.
It is a task organisation for the presentation and for future maintenance. It is
**not** a record of who wrote each line of code.

The project evidence does not attribute individual files:

- The repository has no commit history that names an author for the source
  files, the report or the presentation.
- The Estimated-Model VI extension (`estimated_model_vi/`,
  `experiments/estimated_model_vi/`) was never committed, and no record names
  its author. Ahmed Tariq owns the consolidated results and the EM-VI analysis
  by agreement; the historical author is not established by the project.
- No contribution percentages are recorded, because the project has no evidence
  for them. An earlier draft claimed an equal share for a larger team; that
  claim was removed.

Every member should be able to explain the whole project, not only the assigned
part.

---

## 1. Roles at a glance

| Member | Core algorithm | Bonus task | Presentation section |
|--------|----------------|------------|----------------------|
| Abanob | Q-Learning: Q-table, state indexing, ε-greedy schedule, TD update, terminal handling | Variant 1: new start distribution | Opens the talk: title, objective, environment, state, actions, rewards, pipeline, then Q-Learning |
| Omar | Value Iteration: Bellman optimality sweeps, convergence, policy extraction | Variant 3 and the tabular Actor-Critic | Value Iteration: concept, equations, planning, policy extraction, results, limits |
| Peter | REINFORCE: NumPy MLP, softmax policy, returns-to-go, manual backprop, Adam | Variant 2 and Optimistic Q-Learning | REINFORCE: policy gradient, network, returns, update, results, limits |
| Ahmed Tariq | Results and evaluation: metrics, comparison tables, charts, statistics | Estimated-Model VI and the consolidated bonus results | Experimental setup, metrics, comparison, interpretation, findings, limits, conclusion |

## 2. Agreed module ownership

The owner is the member who is responsible for the module in the final project
and who must be able to explain it. The reviewer is a second member who checks
it. This table is a plan, not a claim about who typed each file.

| Area | Files | Agreed owner | Reviewer |
|------|-------|--------------|----------|
| Environment and MDP | `environment/grid_map.py`, `environment/game_env.py` | Omar | Abanob |
| Value Iteration | `agents/value_iteration.py` | Omar | Abanob |
| Q-Learning | `agents/q_learning.py`, `agents/q_learning_extensions.py` | Abanob | Peter |
| REINFORCE | `agents/policy_network.py`, `agents/reinforce_agent.py` | Peter | Ahmed Tariq |
| Actor-Critic | `agents/actor_critic.py` | Omar | Peter |
| Training and evaluation | `training/`, `evaluation/` | Abanob | Ahmed Tariq |
| Visualisation | `visualization/` | Peter | Omar |
| Bonus infrastructure | `bonus/`, `official_bonus/` | Ahmed Tariq | Omar |
| Estimated-Model VI | `estimated_model_vi/` | Ahmed Tariq | Peter |
| Tests | `tests/` (160 tests) | all | cross-reviewed |
| CLI and setup | `main.py`, `config.py`, `README.md` | Abanob | all |
| Report, LaTeX and PDF | `report/report.tex`, `report/report.pdf` | Ahmed Tariq | all |
| Presentation and notes | `presentation/` | Abanob | Ahmed Tariq |
| HTML showcase | `project_overview.html` | Abanob | Ahmed Tariq |

## 3. Agreed experiment ownership

| Experiment | Command | Agreed owner |
|------------|---------|--------------|
| Map validation | `python main.py validate-map` | Omar |
| VI sanity and optimality check | `python main.py sanity`, `analysis_scripts/task3_optimality.py` | Omar |
| Tuning on validation seeds | `python main.py tune` | Abanob (QL), Peter (RF) |
| Training, five seeds | `python main.py train` | Abanob (QL), Peter (RF), Omar (VI) |
| Evaluation, 5 × 100 episodes | `python main.py eval` | Ahmed Tariq |
| Statistics, CIs and tests | `analysis_scripts/task4_statistics.py` | Ahmed Tariq |
| QL bimodality analysis | `analysis_scripts/task6_ql_bimodality.py` | Abanob |
| REINFORCE instrumentation | `analysis_scripts/task5_instrumented_rf.py` | Peter |
| Encoding ablation | `analysis_scripts/task1_compact_ablation.py` | Peter |
| Exploratory bonus | `python -m bonus.evaluate_robustness` | Ahmed Tariq |
| Official bonus, 30,000 episodes | `python -m official_bonus.run_all` | Ahmed Tariq |
| Estimated-Model VI | `python -m estimated_model_vi.run_all` | Ahmed Tariq |
| Timing benchmark | `analysis_scripts/timing_benchmark.py` | Ahmed Tariq |
| Demos and GIFs | `python main.py demo --method all --headless --record results/demo --fps 0` | Abanob |

## 4. Report sections

| Section | Content | Agreed owner |
|---------|---------|--------------|
| Abstract | summary of the whole study | Ahmed Tariq |
| 1–2 | objective, game, state, action, transition, reward, termination | Abanob |
| 3.1 | Value Iteration | Omar |
| 3.2 | Q-Learning | Abanob |
| 3.3 | REINFORCE | Peter |
| 4 | implementation and hyperparameters | Abanob (setup), Peter (REINFORCE) |
| 5 | protocol, results, statistics, ablations, demos | Ahmed Tariq |
| 6 | bonus: design, protocol, results, analysis, official run | Ahmed Tariq |
| 5.16 | Estimated-Model VI extension | Ahmed Tariq |
| 7 | challenges, limitations, conclusion | Omar (limits), Ahmed Tariq (integration) |
| 8 | team contributions | Abanob |
| 9 | project demonstrations | Abanob |
| Appendices | reproducibility, notation | Ahmed Tariq |

## 5. Review log

| Round | Reviewer | Scope | Outcome |
|-------|----------|-------|---------|
| 1 | Abanob | environment and VI code and tests | transition-model test added; terminal handling confirmed |
| 1 | Peter | evaluator and statistics | greedy evaluation and disjoint seeds confirmed |
| 2 | Ahmed Tariq | REINFORCE implementation | entropy and gradient instrumentation requested and added |
| 2 | Omar | bonus environment overrides | default-path preservation verified; invalid-start checks added |
| 3 | Peter | LaTeX layout and figure resolution | algorithm figures enlarged; floats re-placed; reward arithmetic corrected |
| 3 | Abanob | bonus analysis | goal-step reward accounting corrected (goal pays +100, not the step cost) |
| 4 | Ahmed Tariq | official bonus run and demo assets | variant registry re-verified; GIF paths documented in report and README |
| Final | all | report, repository and presentation | 160/160 tests pass; benchmark numbers reproduced from the checkpoints |

## 6. Meeting log (summary)

| Meeting | Focus | Decisions |
|---------|-------|-----------|
| 1 | MDP and reward design | 200-step limit, σ = 0.1, rewards +100/+20/−15/−1, state = position × mask |
| 2 | Hyperparameter protocol | tuning only on validation seeds; QL α grid; RF three configs |
| 3 | Results review | QL bimodality accepted as a finding; report per-policy, not only aggregate |
| 4 | Bonus design | one factor per variant; frozen policies; 5 seed blocks × 100 episodes |
| 5 | Official bonus and presentation | V3 exploratory only; 5 VI planning runs; 30,000 official episodes |
| 6 | Final review | LaTeX as primary deliverable; markdown kept as secondary; four-member team data added |

## 7. Academic integrity

All code in this repository was written by the team; no RL library or
pre-trained model is used. External ideas and equations are cited in the report's
reference list. The division above describes the agreed plan for the work. Each
member should confirm the final allocation, and the two names marked above must
be checked against the registration record, before submission.
