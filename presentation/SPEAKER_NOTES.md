# Speaker notes — AIE322 Final Presentation

Team: Abanob Yousry Fahmy Abdelmaseh (23101861), Omar Mohamed Ahmed Abdelal Hussein (23101872),
Peter Moawad Moawad (23101374), Ahmed Tariq Mohammed Alsaid Youssef (23101354). Section B1C.

Speaking order: Abanob (slides 1–4, 7) → Omar (slides 5, 13) → Peter (slide 6) → Ahmed Tariq (slides 8–12, 14).
Slide 15 holds the demo links. The notes below are the notes stored in the .pptx file.

## Slide 1 — All numbers in this deck come from report/report.pdf, experiments/*.json and the stored checkpoints. No new data was generated.

PURPOSE: Introduce the project in 30 seconds.
- Three reinforcement-learning algorithms implemented from scratch in NumPy on one custom 10x10 gridworld.
- Mandatory comparison plus the optional bonus: frozen policies evaluated on held-out variants.
- Headline: Value Iteration is best on the training distribution, but the ranking is NOT robust.
KEY MESSAGE FOR THE AUDIENCE: this is a study of generalization, not only of average return.
TEAM: four members, Section B1C. The deck follows the agreed speaking order: Abanob (overview, environment, pipeline, Q-Learning), Omar (Value Iteration), Peter (REINFORCE), Ahmed Tariq (results and evaluation). Every member should be able to explain every slide.

## Slide 2 — Source: config.py, environment/grid_map.py, report §2 (map, state, reward, termination).

TALKING POINTS
- The map is fixed and fully known to the planner, unknown to the learned agents.
- The mask makes the state Markov: two visits to the same cell differ if the treasures collected differ.
- Reward design: goal 100, treasure 20 one-shot, trap -15, step -1, 200-step limit.
- These exact values are in config.py and verified by the map-validation script.
LIKELY QUESTION: why a mask in the state? Answer: without it, the same cell would have two different optimal actions (before/after collecting a treasure), which breaks the Markov property.

## Slide 3 — ▪  config.py holds every shared setting: map, rewards, seeds, hyperparameters.

PURPOSE: show how the parts connect before any algorithm detail.
- The environment is the only source of experience; every agent uses the same reset/step interface.
- Training writes checkpoints; evaluation only reads them, so no training happens inside evaluation.
- The bonus reuses the same frozen checkpoints and changes one environment factor.
TRANSITION: with the pipeline clear, start with Q-Learning, the first learned agent.

## Slide 4 — Source: agents/q_learning.py, config.py, report §3.2 and §5.

TALKING POINTS
- The table is exact for this small MDP: 3,200 × 4 entries.
- The target uses the greedy next action (max), but the behaviour policy is ε-greedy: off-policy control.
- The five seeds split into two groups: 42 and 1024 reach about 152, the other three stop near 138.
- The all-zero row is the mechanism behind the Variant 1 failure: every action ties, the lowest index wins.
LIKELY QUESTION: why not optimistic initialisation? It was tried and failed (return −149.24).
TRANSITION: Q-Learning learns from samples; Omar now shows the planner that uses the model.

## Slide 5 — ▪  Needs the full model P(s′|s,a) and R(s,a,s′); it takes no samples.

TRANSITION FROM Q-LEARNING: the table learns from experience; Value Iteration reads the model directly.
TALKING POINTS
- This is planning, not training: no episodes, no learning rate, no exploration.
- The sweep is the Bellman optimality operator; convergence is monotone from any start.
- The policy is extracted once from the final value table, then frozen.
- It is the reference optimum for the discounted MDP, and it defines a policy in all 3,200 states.
LIKELY QUESTION: why is the SD zero? The optimal policy of this MDP is unique; the seed changes only the planning path.
TRANSITION: Peter now presents the policy-gradient method, which learns the policy directly.

## Slide 6 — Source: agents/policy_network.py, agents/reinforce_agent.py, report §3.3.

TRANSITION FROM VALUE ITERATION: the planner needs a model; REINFORCE needs only sampled episodes.
TALKING POINTS
- The network is written in NumPy: forward pass, manual backprop, Adam, gradient clipping.
- Returns-to-go are normalised per batch; entropy β = 0.01 was chosen on validation seeds.
- It converges to a short route with about two treasures: 119.74, still 100% success.
- The policy is stochastic in training and greedy in evaluation.
LIKELY QUESTION: why not more treasures? The discounted value of a distant treasure is small, so the short route wins.
TRANSITION: Ahmed Tariq now compares the three methods on one protocol.

## Slide 7 — ▪  Shared interface: every agent exposes select_action(state, greedy=True) — evaluation is identical.

TALKING POINTS
- Value Iteration applies the Bellman optimality operator to the whole MDP. It is a planning algorithm, not a trainable agent.
- Q-Learning updates one table entry per interaction; it is off-policy and bootstraps.
- REINFORCE samples whole episodes and multiplies log-probabilities by returns-to-go; the network is written by hand in NumPy.
- All three are evaluated by the same greedy rollout function.
LIKELY QUESTION: why compare methods with such different needs? Answer: that is the point of the assignment — to show the trade-off between model knowledge, sample efficiency and policy representation.

## Slide 8 — Source: config.py, official_bonus/evaluate.py, experiments/official_bonus/results/ (protocol, freeze).

TALKING POINTS
- The three seed sets are disjoint: tuning cannot leak into evaluation.
- Evaluation is a function of the frozen checkpoint only; the official run hashes every policy before and after each condition.
- The official run has 4 conditions x 3 algorithms x 5 runs x 500 episodes = 30,000 episodes.
- Why greedy? It removes policy-sampling noise, so differences come from the learned behaviour, not from exploration dice.
LIKELY QUESTION: is 500 episodes enough? Answer: per-episode SD is 4-15 points, so we report confidence intervals, not single points.

## Slide 9 — Source: experiments/results/evaluation_results.json (validated = mean of per-policy means); report Table 1–2.

TALKING POINTS
- VI: 153.69 with 100 % success, one deterministic policy.
- Q-Learning: mean 143.72, sample SD across policies 7.57; seeds 42 and 1024 reach ~152, seeds 123/456/789 stop at ~138.
- REINFORCE: 119.74 with sample SD 0.48; all seeds behave almost identically.
- The QL standard deviation is the spread across policies, NOT the per-episode spread (8.45).
LIKELY QUESTION: why is VI's standard deviation zero? Answer: one deterministic planner; the 153.69 value is the mean over five evaluation blocks of the same policy.

## Slide 10 — ▪  Each official variant is verified twice: allowed config fields, and a bit-identical MDP everywhere else.

TALKING POINTS
- V1: the agent starts uniformly in one of eight empty south-west cells instead of (0,0). Map, dynamics and rewards unchanged; the whole transition model is bit-identical.
- V2: slip probability 0.10 -> 0.30. Only the probabilities change.
- V3b: treasure reward +20 -> +5; goal, trap and step unchanged. 1,216 transition rewards change.
- V3 changes three reward values, so it cannot isolate a component. It is kept as a historical, exploratory experiment and is NOT one of the three official variants.
LIKELY QUESTION: why keep V3 at all? Answer: preserve the original evidence; it shows that the ranking can invert, and V3b shows which component causes it.

## Slide 11 — Source: official_bonus_tables.md / official_bonus_statistics.json (30,000 episodes, between-run SD, 95 % CIs).

TALKING POINTS
- All 30,000 episodes use frozen policies and the original training environment model.
- Original row matches the baseline exactly, which shows the variant machinery does not perturb the default path.
- V1: VI 170.70 (it finds more treasures from the southern start), QL -131.33 with 22.1 % success, REINFORCE 31.46 with 88.9 %.
- V2: mild uniform degradation, no ranking change.
- V3b: 92.94 / 93.10 / 91.16; the VI-QL gap is far inside both 95 % CIs.
LIKELY QUESTION: are returns comparable across conditions? Answer: no for reward variants, because the reward scale changed; compare success, steps, treasures and retention instead.

## Slide 12 — Source: official_bonus failure cases (21 stored trajectories), bonus/ql_variant1_diagnosis.json, report §6.

TALKING POINTS
- Preserve the number: Q-Learning drops from 143.72 to -131.33 with 22.1 % success (0.2212 over 2,500 episodes).
- The spread is huge: seed 789 still gets 79.8 %, seed 42 gets 0.8 %.
- Evidence: 10 stored QL timeouts under V1; median 7 distinct cells; up to 71.5 % of steps in one cell; 98 of 200 visits to one cell in the official case.
- Mechanism, stated cautiously: training always started at (0,0), so south-west start states with mask 0 were rarely or never updated. An all-zero row ties everywhere, and the deterministic tie-break picks UP. Routes learned from (0,0) can also form a cycle when entered from the south-west.
- Do NOT claim causality: no controlled experiment isolated the two mechanisms. Say "likely cause" and "not causally isolated".
LIKELY QUESTION: is this an implementation error? Answer: no — the policy is frozen and evaluated exactly, VI on the same states gets 100 %; the difference is coverage, not code.

## Slide 13 — Why zero SD is expected: the optimal policy for this MDP is unique. The seed changes only the planning path (initial values, tie-breaks), not the answer. No variability was injected.

TALKING POINTS
- The rubric asks for five independent runs per algorithm. VI has no training seed, so we ran five planning runs: different random initial value tables, seed-controlled tie-breaking, original model only.
- All five converge to the same unique optimal policy; pairwise policy differences are zero in every state. Zero between-run SD is therefore expected, not manufactured.
- We deliberately did NOT inject variability: that would be fabricating a result.
- Terminology matters: these are planning runs. Calling them training seeds would misdescribe the algorithm.
- Remaining rubric issue: the five-seed clause is satisfied by five stored planning runs with seeds, iteration counts and residuals, and the report and README state plainly that these are planning runs, not training runs.
LIKELY QUESTION: why not just train five different planners? Answer: VI is deterministic given the model; the only seedable choices are initialization and tie-breaking, and neither changes the optimum here.

## Slide 14 — Source: report §1–§7, experiments/official_bonus/results/, results/demo/demo_summary.json. Placeholders: five member names/IDs.

TALKING POINTS
- Recap the three original results, then the two robustness findings: V1 collapse for QL, and the reward-sensitivity of the frozen VI policy.
- The practical lesson: coverage and objective alignment are deployment risks.
- Demonstration: open the side-by-side GIF or run `python main.py demo --method all --headless --record results/demo --fps 0`.
- State clearly that the GIFs are real recordings and that no video file exists in the repository.
CLOSING: every member should be able to answer questions on any slide; the whole project is one argument, not five separate tasks.
OUTSTANDING: confirm the official spelling of two names.

## Slide 15 — Links checked 13 December 2026. The mapping follows the file names in the shared folder.

PURPOSE: show that the policies run in the real environment, not only in tables.
- Open the folder link, then the file for the algorithm under discussion.
- The GIF versions of the same kind of episode are in results/demo/.
- The videos were not re-recorded for this deck; the mapping follows the file names.
