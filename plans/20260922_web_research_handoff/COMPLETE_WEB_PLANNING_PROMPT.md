# Complete Research Handoff and Planning Request

You are acting as a critical research advisor and experimental-design reviewer. I am a beginner in robotics research. I use local execution AI agents to implement code and run experiments, while a planning agent helps interpret evidence and decide what to do next.

You cannot access my computer. This prompt is a self-contained handoff, not an invitation to pretend that you inspected my files. Local paths are provenance labels only. Use the evidence below, identify missing information, and produce a rigorous next-stage research plan that a different execution agent can follow.

Please write the research plan, scientific claims, proposed paper titles, figures and execution specifications in professional English. A short explanation for me in Chinese is welcome before the English plan. Do not require another round of questions before providing a useful first plan: distinguish blocking unknowns from nonblocking assumptions and proceed with conditional decisions where appropriate.

## 1. What I need you to decide

I do not merely want a larger experiment list. I need help deciding:
- What is this project actually studying now?
- What can its existing results support, and what must be withdrawn or qualified?
- What defensible contribution could make it publishable, and what is currently only routine engineering or a narrow empirical observation?
- Should I execute the proposed N9 spatial-response matrix, shrink it, postpone it, or replace it with a more informative experiment?
- How can I distinguish failure to learn the nominal task from failure to generalize spatially?
- What is the smallest credible next study that could improve understanding or produce a useful method?
- When should I stop and write, rather than keep adding experiments?

Actively challenge the current plan. Previous investment, implemented code and my enthusiasm are not scientific justification. You may recommend stopping a branch. Do not claim that novelty or publication suitability is established without evidence.

## 2. Information status and access rules

Handoff cutoff: approximately 2026-09-22 12:42, Asia/Shanghai.

The local planning agent inspected the current N9 operator guide and prelaunch readiness report at this cutoff. Detailed earlier results below are carried forward from project review records; they have not all been independently recomputed during preparation of this prompt.

Use three evidence levels:
1. Reported local empirical evidence: experiment counts and artifacts described below.
2. Design or implementation evidence: planned/implemented capabilities, not research outcomes.
3. Proposed inference: your interpretation or future hypothesis, which must be labelled.

Do not invent missing hyperparameters, hardware, dataset sizes, expert algorithms, train/validation splits, observation modality, camera count, source provenance, significance levels or experimental receipts. Where omitted, mark unknown and specify how a local executor would verify it.

If you browse, use primary papers, official project pages, repositories and authoritative benchmark documentation. Verify title, authors, year, venue/status and links. Distinguish peer-reviewed papers from preprints. Do not invent references or interpret inaccessible abstracts as complete papers. State your real search date; do not use the handoff timestamp as proof of access to future literature.

Do not assume this local simulator is interchangeable with a canonical published Push-T benchmark. Protocol comparability is itself an audit item.

## 3. Original motivation and how it changed

Initially, I compared ACT and Diffusion and considered routing, distillation and other policies. Early A2 probes seemed to indicate that ACT was both faster and more accurate. I worried that if ACT simply dominated, my original routing/distillation research plan had lost its purpose.

I then noticed that both the simulated Push-T task and earlier SO-ARM100 physical trials seemed to work only around a fixed placement. That motivated a longer-term question: can imitation-learning policies handle changes in object/target location, and what are their limits?

This is an observation and motivation, not proof that all such policies have the same spatial limitation. The physical trials were informal context, not controlled real-robot evidence in the current study.

Subsequent evidence complicated the original ACT-superiority story:
- In some shifted conditions, an original Diffusion checkpoint outperformed ACT A2.
- Later newly trained low-data students had weak home performance.
- Additional controls showed that training recipe and optimizer seed matter substantially.
- We have not established architecture-wide superiority, a universal spatial boundary, or a new spatial-generalization method.

The working scope now prioritizes ACT and Diffusion. Small VLA and other families may motivate eventual external validity, but no general claim about them is supported here.

## 4. Practical constraints and agent roles

Workspace:
- Writable project: C:/Users/28389/Desktop/doastraforgpt.
- Do not access or change C:/Users/28389/Desktop/doastra; it is a separate parallel project.
- The designated LeRobot environment/checkpoints under C:/Users/28389/Desktop/lerobot/so101-workspace are read-only dependencies.
- Preserve historical data, frozen manifests, original result packages and manuscripts.
- No human teleoperation is available. New demonstrations, if needed, must come from a simulation expert or another explicitly validated automatic source. Never invent demonstrations or treat successful synthetic generation as proof of student learning.
- Existing GPU workload is serial. Actual hardware details are not provided here; estimate costs from observed timings, not a guessed GPU model.
- Existing TUI supports monitoring and pause/resume. One operator owns runtime control.
- Development, rehearsal, freeze and formal launch are distinct states. A plan or a test PASS does not authorize a new GPU campaign.
- I want execution-ready specifications, but you are planning, not claiming to execute local changes.
- The local project permits pipeline-ops as its third-party workflow skill. Do not make your plan depend on installation of other skills or orchestration frameworks.

There is no need for routine ceremonial approval during already-authorized implementation. New experimental scope and formal launch still need an applicable explicit instruction.

## 5. Environment and measurement contract

The project uses a custom MuJoCo/LeRobot adapter that imports a local env_gym_ee.PushT environment and an XML scene. The actual end-effector body used by the adapter is Fixed_Jaw. Do not silently substitute assumptions from standard planar Push-T datasets or benchmark implementations.

Inspected rollout contract:
- Two-component action output; exact physical action scaling should be audited locally.
- Maximum 1,000 steps per episode.
- Trace time increments are 0.1 seconds.
- Success: object-to-target xy distance <= 0.015 m AND yaw error <= 5 degrees.
- The rollout checks this predicate against simulator termination.
- Episodes already satisfying success at reset are excluded from valid success-rate denominators and must remain explicitly accounted for.
- Coverage is a separate diagnostic, not the binary success predicate.
- Recorded traces include block/target positions and yaw, end-effector position, joint state and actions. Complete velocity-level simulator state is not established by existing pairing checks.
- A shared reset seed enables intended matching, but does not by itself prove identity of all initial simulator components or policy-noise streams.

Execution modes:
- ACT A0: six action steps per chunk execution, no temporal ensembling in the inspected variant definition.
- ACT A2: one action step, temporal ensemble coefficient 0.01.
- A2 is an execution mode, not a separate architecture.
- Diffusion is slower in the existing evaluator, but the current N9 is not a controlled architecture-speed benchmark.
- Diffusion B10 uses a fixed batch of ten environments. Completed slots stay in the batch to preserve policy internal shape.
- A shared batch RNG is seeded from the batch's inference-seed rule. It is not an independently verified per-episode generator.
- Per-episode wall_s can duplicate whole-batch wall time. Summing it over records overcounts cost.

Known spatial transformation code:
- target: set target position to sign_home_xy + delta.
- object: add delta to initial object xy qpos.
- joint: apply both changes.
- Robot and camera remain fixed.
- Call mj_forward after placement.
- Joint translation preserves object-to-target relative geometry, but changes geometry relative to robot/camera. It is not translation of the entire world.
- A numerical placement envelope is not proof of robot reachability.
- Reset restoration of persistent model.body_pos must be tested.

## 6. Historical evidence: original checkpoints and nine students

Keep these separate from later d24/N8 models.

### Original checkpoint local confirmation

Reported valid comparison counts on selected 100-reset conditions:
- Home: ACT A0 79/100, ACT A2 74/100, Diffusion 83/100.
- Target +20 mm in x: A0 22/100, A2 29/100, Diffusion 70/100.
- Joint +20 mm in x: A0 13/100, A2 35/100, Diffusion 63/100.

Three planned paired comparisons in that local confirmation passed its Holm correction. This did not control training recipes or data across model families. An earlier seven-condition confirmation had no corrected significance; that was not equivalence.

These high-success original checkpoints are NOT the low-data student checkpoints selected for N9. Why original and retrained models differ so much is a potentially valuable question, but comparability must be established before drawing a causal conclusion.

### Full nine-student campaign

Run: runs/student_campaign_20260910_095428_89133ce2.
Nine ACT students: three data-selection groups x optimizer seeds 101, 202, 303.
Each trained for 5,000 updates, with checkpoint selection.
Two execution modes A0/A2.
Thirteen target-position conditions, 100 resets per condition/model/mode.

Total: 23,400 attempted records, 23,112 valid, 288 initial-success exclusions.
A0 had higher thirteen-condition macro success for seven of nine trained models; random-303 and balanced-303 favored A2.
Aggregate descriptive valid successes: A0 2,133/11,556; A2 1,591/11,556.
These totals are not independent-model replication counts.

Historical category-level mean rates, percentages:

| Mode/group | Home | Interpolation | Training-position category | Extrapolation |
|---|---:|---:|---:|---:|
| A0 / CS | 33.33 | 28.89 | 19.35 | 7.94 |
| A0 / random | 28.91 | 23.60 | 19.69 | 10.96 |
| A0 / balanced | 26.19 | 21.54 | 15.67 | 10.71 |
| A2 / CS | 23.81 | 20.77 | 14.41 | 6.70 |
| A2 / random | 22.79 | 17.78 | 13.83 | 8.78 |
| A2 / balanced | 16.67 | 15.21 | 12.65 | 8.61 |

CS is an existing group label; do not infer its algorithm from the name. These are historical category summaries, not fresh recomputations. Exact category membership and support definitions must be checked before reuse in a paper.

Balanced allocation was not consistently better than random. Some apparent extrapolation benefits traded off home performance. Selected checkpoints were not final checkpoints: five at 3,000 updates, two at 4,000, two at 2,000. This led to contract, learning and selection checks.

The simulation-expert implementation exists and supplied subsequent study data, but a full account of its planning algorithm, quality distribution and selection bias is not included here. Treat that as missing methodology, not evidence of an optimal expert.

## 7. N1–N7: diagnostic progression

These stages are not independent studies that can be pooled without accounting for adaptive decisions.

- N1: ACT input/output contract audit found no defect in the checked original contract. It did not prove the entire simulator or all later Diffusion code correct.
- N2: selected versus final checkpoint comparisons for nine models, five conditions, twenty resets; 1,800 attempted, 1,782 valid. Final checkpoints improved six models and worsened three. Across 45 cell tests, minimum raw p=0.03125; all Holm-adjusted p values were 1. This was retrospective.
- N3: learnability calibration with two home demonstrations, seeds 1101/1102, 1,000 updates. Final success 5/39 and 3/39 versus zero initially. Low training L1 alongside higher validation L1 did not establish a reliable policy or diagnose a unique mechanism.
- N4: three disjoint two-demo subsets of one pool x seeds 2101/2102. Final successes: (1/40,2/40), (2/40,0/40), (2/40,0/40). Disjoint subsets of one pool are not independently generated data cohorts.
- N5: nested home doses 2/4/8/24 demonstrations x ACT seeds 3101/3102, 1,000 updates. Final successes per 37 valid resets: d2=(2,3), d4=(3,3), d8=(6,8), d24=(6,4). 640 attempted records across the original stage, 592 valid. Do not claim monotonic dose benefit.
- N6A: ACT coverage/data arms tgt5s (20 demos), tgt5f (40), cov13 (52), two seeds. Final seven-condition aggregate successes: (20/83,13/83), (11/83,14/83), (18/83,20/83). Coverage, count and home density were confounded; some apparent shifts were in training support.
- N6C: batched-evaluator development and fixes. Some earlier d8/d24 results straddle a batch-shape bug fix; they are not a clean scientific comparison. Later B10 runs are the relevant verified path.
- N6D: Diffusion 1,000-update reference, home resets 86000–86149, 148 valid per cell: d8 seed4201=8, seed4202=7; d24 seed4201=4, seed4202=4.
- N6E: ACT comparison on DIFFERENT resets 87000–87149, 149 valid: d8=(19,17), d24=(37,38). Cannot call these paired with N6D.
- N6F: Diffusion d24 seeds4201/4202, 4,000 updates and stretched cosine schedule, same 86000 window: 6/148 and 18/148. Against N6D: gains/losses 5/3 and 15/1; exact p=.7265625 and .0005188. Only the second passed that two-member correction.
- N7: reevaluated existing N5 ACT checkpoints on the SAME 86000 window. ACT A0 d8=(22/148,19/148), d24=(35/148,39/148). Frozen fixed-checkpoint comparisons favored ACT with declared family corrections. There were equal-update ACT1000/DP1000 families AND unequal-update ACT1000/DP4000 comparisons. Normalization, history/horizon and recipe differences still prevent architecture-only attribution. Cross-pairing checkpoints does not create additional independent training replicates.

Reset window 86000–86149 is now a reused development window, not an untouched confirmatory test set.

## 8. N8: strongest recent result and its limits

### N8A schedule control on OLD seeds

All d24, same reset window, 148 valid per checkpoint:
- D: 1,000 updates, cosine denominator 1,000; seeds4201/4202: 4,4 successes.
- S: 1,000 updates, cosine denominator 4,000; successes 9,5.
- F: 4,000 updates, cosine denominator 4,000; successes 6,18.

S-D differences: +3.38 and +0.68 percentage points.
F-S differences: -2.03 and +8.78 points.
F-D differences: +1.35 and +9.46 points.

On a common valid set, F-D=(S-D)+(F-S) is arithmetic, not causal mediation. Two old seeds are insufficient to establish a universal schedule mechanism. A held denominator does not prove identical intermediate training trajectories.

### N8B replication on FOUR NEW optimizer seeds

Same fixed 24-demo pool; both recipes evaluated on home, resets 86000–86149.
1000 recipe: updates1000/schedule1000.
4000 recipe: updates4000/schedule4000.
Each model attempted150 resets, with148 jointly valid.

| Seed | Success1000 | Success4000 | Gain/loss pairs | Difference pp | Exact p | Holm p, family4 |
|---|---:|---:|---:|---:|---:|---:|
| 4301 | 6/148 | 13/148 | 10/3 | +4.7297 | .09228515625 | .09228515625 |
| 4302 | 4/148 | 21/148 | 19/2 | +11.4865 | .0002212524414 | .000663757324 |
| 4303 | 4/148 | 18/148 | 16/2 | +9.4595 | .0013122558594 | .002624511719 |
| 4304 | 5/148 | 27/148 | 24/2 | +14.8649 | .0000104904175 | .00004196167 |

Mean success: 3.2095% -> 13.3446%; +10.1351 percentage points.
All four point estimates improve; three corrected fixed-model tests reject at .05.
Four training-seed pairs are not 592 independent training replications.
The comparison changes optimization length AND schedule; call it a recipe effect.
13.34% is low absolute performance, even though the ratio is approximately4.16.

A sixteen-comparison supplementary matrix crossed new seeds against old reference seeds at the SAME recipe length, with two frozen families of eight. It is a heterogeneity analysis, not sixteen replications. It was frozen before N8B outcomes and must not be silently expanded.

N8B4000 completed on September21 at17:35 China time, using7.89 active hours for four train/eval pairs. All N8 experiments are complete.

## 9. Statistical and audit history

The project previously found and corrected:
- Paired standard-error scaling.
- Inappropriate independent-binomial power in a paired design, replaced by a trinomial matched-pair calculation.
- Mislabelled joint coverage from marginal confidence intervals.
- A call that accidentally passed observed loss rate as target_power while reporting80% power.
- Output collisions between different PF2 contrasts.
- Metadata/index/provenance inconsistencies.

Current accepted N8 results preserve the original outcomes and explicitly correct methods. Do not assume every old report is equally valid.

Current paired reporting uses exact two-sided McNemar p values, declared Holm families, a sample-variance paired SE, a Wald interval plus a conservative Clopper-Pearson/union-bound interval. These are conditional on the experimental assumptions; do not call them universally exact model-population inference.

N8 pairing checks sampled12 of148 recorded initial poses per cell, with all sampled pairs identical. Trace-integrity verification is broader but is not full simulator replay. Velocity identity and inference-noise replay remain unverified.

Absence of corrected significance is not equivalence. Do not call same-recipe checkpoints "indistinguishable." Saved intermediate checkpoints exist in the4000 branch (e.g.step002000); their existence is not proof of evaluated intermediate performance.

## 10. Artifacts and current implementation status

Latest accepted N8 evidence:
reports/post_n8_closure_v2_20260921
Includes ACCEPTANCE.json, INTEGRITY_RECEIPT.json, exclusion and membership ledgers, corrected narrative, provenance and linked numerical results.

New English paper:
papers/20260922_n8_recipe_sensitivity/manuscript_en.md
Title: Training-Recipe Sensitivity of Low Home Success in a Diffusion Policy on a Fixed 24-Demonstration Push-T Pool.
Four data-derived figures; local verifier checks59 reported values.
A numerical verifier does not establish novelty or validate all scientific claims.
No N9 scientific outcome is in this paper.

N9 code exists:
configs/n9_spatial_response.json
scripts/n9_spatial_eval.py
scripts/n9_spatial_report.py
tests/test_n9_spatial_contract.py
tests/test_n9_spatial_resume.py
docs/N9_OPERATOR_GUIDE.md

Latest local readiness report:
reports/n9_prelaunch_readiness_20260922/PRELAUNCH_READINESS.md

It reports:
- N8/rehearsal acceptance evidence enforcement implemented.
- N9 runtime source hashing covering12 project files, report code tracked separately.
- 94 N9 tests and402 repository tests, no failures; no N9 skips.
- The earlier40-episode real rehearsal passed.
- Simulated/control-fixture STOP/resume tests passed.
- A pause of a real unfinished rollout has NOT yet been observed.
- Formal matrix not frozen, not authorized, not executed.
- Verdict NOT READY FOR FORMAL LAUNCH pending real recovery verification.

These readiness claims come from local reports inspected at the handoff cutoff; the web advisor cannot independently run them.

The prior instruction "fix missing acceptance gates and source fingerprints" is now stale: those implementations have been reported complete. Do not tell the executor to rebuild them from scratch.

## 11. Existing N9 proposal — critically assess before recommending launch

Six frozen checkpoints:
- ACT A0, N5 d24 seeds3101/3102, step001000.
- Diffusion, N8B4000 d24 seeds4301–4304, step004000.
No best-seed selection and no new training.

Thirteen conditions:
- home.
- joint translation x=-20,-10,+10,+20mm and y=-20,-10,+10,+20mm: eight conditions.
- target-only x=-20,+20mm and y=-20,+20mm: four conditions.
No object-only, diagonal, rotation or40mm conditions in this proposal.

100 resets per cell;78 cells;7,800 episodes.
Candidate formal window91000–91099; the final freeze must bind its seed audit rather than assume freshness.
Fresh home anchor per model; per-condition initial-success exclusions remain visible.
Primary paired estimand is shifted-minus-home on jointly valid resets.
Joint should preserve initial eligibility; target-only can change it and therefore change the eligible population.

Primary outputs:
- Per-checkpoint absolute success profiles.
- Per-checkpoint paired risk differences.
- Equal-weight means over four signed directions at10mm and20mm.
- All trained-model points, descriptive family means/ranges.
- No pooling of episodes into independent-model uncertainty.
- No confirmatory p-value family in this mapping design.
- Marginal/paired intervals with explicit assumptions; batch-block bootstrap sensitivity with ten frozen reset blocks and10,000 draws.
- No operational threshold justified; do not inherit old tau=.8.
- No interpolation or universal boundary claim from the sparse grid.

Estimated cost:
Diffusion completed evaluations took5193.515,5121.672,5029.469,4803.578sec for150 episodes each.
ACT d24 evaluations took922.406 and970.766sec for150 each.
Rates:33.58039sec/Diffusion episode,6.31057sec/ACT episode.
N9:5200 Diffusion+2600 ACT episodes, approximately53.06 active hours.
Conservative anchors give60.09h; proposed cap72h,2h/cell.
Real shifted workloads can differ. This is a significant commitment: critically evaluate information gained per hour.

Your review should specifically ask:
- Is mapping spatial response meaningful when some policies barely solve home?
- Are original high-performing checkpoints a better calibration anchor, and what controlled audit would make such a comparison interpretable?
- Does keeping two ACT and four Diffusion seeds make sense for the target claim?
- Are these transformation types sufficient to distinguish position sensitivity, changed task difficulty and demonstration support?
- Is a cheaper diagnostic, independent data-cohort experiment, representation intervention or expert-quality audit more informative?
- If you propose a staged design or outcome-based continuation, define its inferential consequences rather than silently treating adaptive data as confirmatory.

## 12. Rehearsal and immediate operational boundary

Forty-episode development rehearsal: two models (ACT3101, Diffusion4301), home and joint_x_p020, ten resets90900–90909 each.
Success counts: ACT3/10 and3/10; Diffusion2/10 and1/10. All40 valid, four integrity gates PASS.
These counts are ONLY engineering evidence and excluded from formal research inference.

The rehearsal found coordinator defects, including double-counted active time; fixes were added with tests. Historical time evidence is preserved, not overwritten.
Completed-cell re-entry was idempotent; it is not incomplete-run pause/resume.

A separate80-episode development recovery configuration/protocol is prepared with20 resets per cell so Diffusion has more than one batch. Estimated about27min, cap2h. It has not run and requires a scoped instruction. This need not commit me to the53h N9 study.

Do not confuse finishing this engineering check with establishing the scientific value of the full N9 matrix.

## 13. Missing information you must handle explicitly

Not supplied in full:
- Exact expert algorithm, generation success distribution, filtering/rejection rates and quality diversity.
- Dataset support and train/validation separation at trajectory/cohort level.
- Complete model configs, observation/normalization differences, action horizon details for all checkpoints.
- Hardware, exact software/environment versions and full geometry/reachability limits.
- Original pretrained checkpoint training provenance.
- Independent literature mapping and novelty assessment.
- Target journal, deadline and explicit future compute budget beyond the proposed N9 cap.

Do not block everything on this list. Classify:
A. Must resolve before an inference or expensive experiment.
B. Can be documented as a limitation for the current paper.
C. Only needed for a later extension.
Give local-agent retrieval instructions for A, with bounded scope and required evidence.

## 14. Required response structure and deliverables

Please produce one coherent response I can save as NEXT_RESEARCH_PLAN_WEB_REVIEW.md:

1. Project diagnosis: state the scientific question the evidence currently answers and the desired longer-term question; distinguish them.
2. Claim audit table: supported, conditionally supported, unresolved and unsupported claims, citing the evidence in this prompt.
3. Literature/novelty review, if browsing is available: relevant primary work on spatial/translation generalization, data support, imitation-learning calibration, policy recipe sensitivity, synthetic expert bias and evaluation design. Prioritize direct relevance rather than a long bibliography. For each source, explain what we can reuse and what remains different. If browsing is unavailable, clearly label an unverified search plan instead of inventing citations.
4. Decision on the existing N9: choose run unchanged, revise, defer or replace; justify scientific information gain, cost and identifiability. Provide one recommended route and at most two meaningful alternatives.
5. A minimum credible next study: hypothesis, intervention, controls, unit of replication, splits, model selection, geometry, primary estimands, multiplicity/uncertainty, power or precision assumptions, resource budget, stopping rules and interpretation for positive/negative/mixed results.
6. Publication strategy: strongest honest current paper versus additional evidence required for a stronger contribution. Give possible English titles as proposals, not claims of novelty or acceptance. Separate reproducible infrastructure from scientific novelty.
7. A bounded roadmap: immediate1–3days, next1–2weeks and conditional later work. Use explicit compute caps and checkpoints; do not produce an unlimited sweep.
8. Execution-agent work packages: task ID, owner role, inputs, exact planned file/artifact names, implementation requirement, tests, acceptance evidence, dependencies, failure handling and launch-authorization boundary.
9. A short Chinese explanation for a beginner of why this route is worth doing and what it can establish.
10. A compact decision summary I can paste back to the local planning agent: chosen direction, changes to N9, nonnegotiable validity requirements, unresolved blockers and the next concrete deliverable.

Important:
- Do not infer universal architecture superiority from fixed-checkpoint comparisons.
- Do not mistake home performance for spatial generalization.
- Do not equate low success with unreachability or a narrow generalization boundary.
- Do not equate many evaluation episodes with many independently trained policies/data cohorts.
- Do not use retrospective significance/power to certify a null.
- Do not assume simulation expert demonstrations are unbiased, optimal or representative.
- Do not claim a new algorithm if the study only changes data allocation or training length.
- Do not present implemented engineering checks as already executed real experiments.
- Do not recommend more compute merely because code is already written.
- Keep advice actionable for a beginner working through execution AI agents, while retaining scientific rigor.

Begin the review now using this handoff. Make the important decisions rather than only listing questions.

