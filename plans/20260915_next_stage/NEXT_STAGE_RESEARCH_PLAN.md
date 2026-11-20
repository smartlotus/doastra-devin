# Next-Stage Research Plan: Separating Coverage Effects from Training and Checkpoint Variability

**Version:** 1.0, 2026-09-15  
**Project:** C:/Users/28389/Desktop/doastraforgpt  
**Status:** Planning artifact; no new experiment is authorized or launched by this document.  
**Evidence:** The companion evidence_snapshot.json and region_counts.csv.  
**Research objective:** Determine whether spatial demonstration coverage improves ACT generalization after accounting for training randomness, demonstration realization, and checkpoint selection.

## 1. Decision and current evidence

The next stage must prioritize measurement and learning stability before adaptive data acquisition. The current results do not establish that balanced coverage is reliably superior. They also do not justify abandoning the spatial-generalization question.

At the planning snapshot, the current campaign is still running: eight of nine matrix students have completed 5000 updates, seven of nine full evaluations have passed their stage gate, random/303 is partially evaluated, and balanced/303 has not completed training. There is no campaign terminal result. The two complete three-group blocks are seeds 101 and 202. Do not treat the partially completed seed-303 block as a complete replication.

### 1.1 The main new observation is a change in group ordering

| Training seed | Data group | A0 home | A0 interpolation ±10 mm | A0 candidate-training locations ±20 mm | A0 extrapolation ±30 mm |
|---|---|---:|---:|---:|---:|
| 101 | Home-only | 33/98 | 108/390 | 65/398 | 33/398 |
| 101 | Random | 22/98 | 88/390 | 56/398 | 36/398 |
| 101 | Balanced | 40/98 | 125/390 | 95/398 | 63/398 |
| 202 | Home-only | 31/98 | 109/390 | 77/398 | 22/398 |
| 202 | Random | 36/98 | 115/390 | 110/398 | 69/398 |
| 202 | Balanced | 18/98 | 68/390 | 57/398 | 33/398 |

These are pooled successes/valid episodes, not independent trained-model counts. The same reset seeds recur across positions.

Balanced minus random at ±30 mm changes from approximately +6.78 percentage points in seed 101 to −9.05 points in seed 202. Balanced minus home-only remains positive at this region in both blocks, but its home effect changes from positive to negative. Neither observation resolves the missing replication or identifies a causal mechanism.

For A0, pooling the two complete blocks yields 96/796 extrapolation successes for balanced and 105/796 for random. This is a descriptive check against the original seed-101 narrative; it is not a justified population-level test across training runs.

### 1.2 Evaluated checkpoints differ from the final training step

| Group | Seed 101 selected step | Seed 202 selected step |
|---|---:|---:|
| Home-only | 3000 | 3000 |
| Random | 3000 | 3000 |
| Balanced | 3000 | 2000 |

All six models completed 5000 updates. Their final checkpoints were not the ones used in the reported evaluations. Sparse offline validation, genuine overfitting, initialization effects, and demonstration differences are competing explanations. None is established by these counts.

The balanced/202 validation L1 (approximately 0.3672) is lower than random/202 (approximately 0.3941), despite much lower rollout success. Two models do not establish a statistical correlation, but they motivate a targeted check of validation selection.

### 1.3 What remains supported

The completed local confirmation supports differences between specific historical checkpoints: at goal x +20 mm, A0/A2/Diffusion achieved 22/29/70 successes out of 100; at joint x +20 mm, they achieved 13/35/63. Three locally planned paired comparisons survived Holm correction. This is not an architecture-only comparison.

The simulation expert produced 243 accepted demonstrations from 248 attempts, and the local diagnostic set accepted 57/60. Expert feasibility, visual learnability, and robust student deployment remain separate claims.

## 2. Research questions and hypotheses

**RQ1 — Measurement:** Are observations, actions, normalization, padding, execution modes, and checkpoint identities aligned between expert data, training, and evaluation?

**RQ2 — Selection:** Does sparse offline action validation select checkpoints that differ materially from final-checkpoint closed-loop performance on fresh development initial states?

**RQ3 — Learning:** Can a fixed data pool produce adequate reference-task competence under a reproducible training recipe before interpreting failures as spatial generalization failures?

**RQ4 — Coverage:** Under a frozen recipe and matched demonstration count, does balanced positional coverage improve held-out spatial performance across independently generated data cohorts and optimizer seeds?

Hypotheses must remain falsifiable:

- H1: Balanced coverage improves extrapolation over random selection. Current evidence is mixed.
- H2: Checkpoint selection contributes to the observed ordering changes. This is untested.
- H3: Optimizer randomness and demonstration realization both contribute to variance. Existing paired changes in selection and training seeds do not separate them.
- H4: Low home competence limits the interpretation of spatial failures. Current low home success motivates this hypothesis but does not identify its cause.

Do not add routing, distillation, a new policy architecture, or a claim of a continuous certified boundary to the core next-stage scope.

## 3. Experimental boundaries

1. Only write inside doastraforgpt. Never access doastra. Use the explicitly configured lerobot models and environment as read-only resources.
2. Do not edit src, scripts, or configs while the current campaign uses them. Planning and isolated offline analysis may proceed.
3. Do not stop the existing run, change its thresholds, enlarge its budgets, or replace its checkpoints to obtain a preferred outcome.
4. The current 80000–80099 test seeds have now informed interpretation and planning. Preserve their historical role, but do not reuse them as the independent final test for new interventions.
5. Simulation provides all new demonstrations; no teleoperation or physical-robot operation is planned.
6. A0 is the primary mode for this new protocol. Retain existing A2 results in the historical report. Additional A2 testing requires a separately frozen secondary budget.
7. Shared normalization must be an explicit condition of the experiment, not hidden information leakage.
8. Never label a failed, missing, or skipped stage as scientifically passed. Gate thresholds below are engineering decisions, not significance tests.
9. Once the user authorizes a defined new pipeline scope, execute its registered stages automatically within the specified gates and budgets. This planning request itself does not authorize execution.

## 4. Stage P0 — Close and freeze the current campaign

**Dependencies:** Current matrix finishes naturally, or reaches an explicit failed/paused state requiring separate recovery.

**Required actions**

- Verify all planned jobs, episode identities, valid denominators, checkpoint hashes, training terminals, and the campaign terminal.
- Recompute per-condition A0 and A2 results for all three data groups and all three training seeds.
- Produce both pooled counts and equal-condition macro-averages. Keep modes separate.
- Report group differences for each training seed. Never infer three-model uncertainty by treating thousands of rollouts as independent models.
- Report model selection step and validation score beside each model's rollout result.
- Report selected demonstration IDs by group and seed. Identify which IDs are shared, which changed, and which non-home balanced subsets are necessarily identical.
- Preserve exclusions, failures, restart records, and declared selection rules.
- Produce an amended evidence summary. Preserve the September 13 manuscript snapshot as historical; any manuscript update must be a new English version.

**Deliverables**

- reports/next_stage_v1/current_campaign_final_audit.json
- reports/next_stage_v1/current_matrix_by_condition.csv
- reports/next_stage_v1/current_matrix_by_seed.csv
- reports/next_stage_v1/checkpoint_selection.csv
- reports/next_stage_v1/demonstration_overlap.csv
- reports/next_stage_v1/evidence_update.md

**Acceptance gate:** Every required stage is complete and consistent, or a specific integrity failure is recorded and dependent scientific interpretation stops. Missing seed-303 cells cannot be estimated or filled from partial results.

## 5. Stage P1 — Audit the expert-to-student contract

**Purpose:** Exclude an implementation explanation before spending on new learning experiments.

### 5.1 Temporal and action contract

For a deterministic sample of 12 accepted trajectories (cover all five allowed training locations), inspect:

- State/image frame t must be paired with the action issued from frame t, with frame t+1 representing its physical consequence.
- Both cameras and joint state must refer to the same simulator state.
- Actions must retain the intended absolute planar coordinates, units, control interval, bounds, and order.
- Padding must mask only unavailable future actions, with no off-by-one loss or observation duplication.
- Float32 conversion and saved preprocessing/postprocessing must agree at training and evaluation.
- Compare each model's loaded checkpoint and processor hashes with the declared evaluation manifest.
- Confirm reset clears policy action queues and temporal ensembling state between episodes.

Use raw recordings and code inspection first. If an existing trajectory lacks an observable needed to prove a relationship, record that limit instead of inferring it from a plausible loss curve.

### 5.2 Inference and provenance checks

- Check A0 execution cadence, chunk length, action queue length, and termination semantics.
- Confirm image/statistics keys and feature dimensions match.
- Distinguish policy first-hit success from expert ten-step stable-hold acceptance.
- Verify no object/goal truth enters the student's input path.
- Verify training-set-only normalization and validation/test exclusion.

**Outputs:** audit_contract.json, timing_examples.csv, one English annotated trace figure, and an actionable issue list.

**Gate:** Any confirmed contract defect blocks P2–P5 until repaired and verified in a new version. Do not patch old results or resume an old run with changed identity. If no defect is demonstrated, retain the existing pipeline and proceed; do not invent a repair.

**Budget:** Offline audit first; at most 12 trajectory replay checks if required, with a two-hour total bound. Never run replay workloads concurrently with the current GPU campaign.

## 6. Stage P2 — Bounded checkpoint-selection diagnostic

**Design:** Use the six completed students from seeds 101 and 202, with fixed demonstration IDs. For each, compare the original validation-selected checkpoint with its final step-5000 checkpoint. This selection is fixed by availability and the question, not by performance; the resulting diagnostic scope is those six models.

**Evaluation conditions:** home and goal x/y ±20 mm.  
**Mode:** A0 only.  
**Development initial states:** 20 per condition, identical for all checkpoints.  
**Maximum:** 6 models × 2 checkpoints × 5 conditions × 20 = 1200 episodes.  
**Time cap:** 16 hours total; preflight against measured per-episode cost and available disk. Do not silently extend.

Candidate development seeds are 91000–91019. These are proposed namespaces, not certified unused seeds. The implementation must check all existing job manifests and expert receipts before reserving them; on a collision, deterministically reserve the next free contiguous block and record it before execution.

### 6.1 Measurements

- Per-condition success, initial-success exclusions, and step counts.
- Closed-loop reference competence and equal-condition macro success.
- Selected-versus-final differences within each fixed model.
- Offline validation score and checkpoint step.
- Continuous final distance and angular error as diagnostics, not replacement success metrics.
- A fixed sample of failures selected by seed order, never by visual appeal.

### 6.2 Analysis and decision

A consistent final-checkpoint advantage would implicate the selection procedure as a contributor; it would not by itself prove why offline validation failed. Mixed or negligible differences would reduce that explanation's priority.

Use an engineering flag if the mean within-model macro difference reaches 5 percentage points and the direction agrees in at least four of six models. Show all six differences regardless of the flag. Do not market this flag as a hypothesis-test threshold.

Do not choose the winning checkpoint separately for each final-test location. Do not overwrite the original campaign evaluations. Any new selection rule must be frozen before independent confirmation.

**Outputs:** checkpoint_diagnostic.json, checkpoint_rollouts.csv, per_model_differences.csv, selection_diagnostic.md.

## 7. Stage P3 — Calibrate learning before testing coverage

This stage is conditional, and its role is to decide whether a larger coverage experiment is interpretable.

### 7.1 First action: classify the bottleneck

Review P1/P2 plus current training/validation histories. Separate:

- a proven contract defect;
- a checkpoint-selection mismatch;
- insufficient task learning on supported locations;
- variance across optimizer/data seeds;
- spatial degradation despite adequate supported-location competence.

Failure labels based only on final pose must not claim contact dynamics or perception failures that were not measured. Directly observed no-contact, timeout, angular failure, or other labels must have documented definitions. Unknown remains an allowed category.

### 7.2 Bounded learning calibration

If supported-location competence remains low, train ACT on the fixed existing 40-trajectory pool using two new optimizer seeds, 1101 and 1102, without altering data.

Use a single 15000-update schedule per model and save at 5000, 10000, and 15000 updates. The two models share the same recipe except optimizer seed. This is a learning-curve diagnostic under one schedule, not a fair re-creation of the old 5000-update cosine schedule. Do not resume an exhausted 5000-step schedule under a changed training identity and call it the same experiment.

The candidate horizons and two seeds must be fixed before training. No unlimited extension beyond 15000 updates is permitted.

Use offline validation at all saved checkpoints. Choose one common horizon across the two models using a fresh supported-location development set: among horizons satisfying the two-model home gate in Section 7.3, select the one with highest mean five-condition macro success across the two models; break ties in favor of fewer updates. If none satisfies the gate, stop. For P4 use that fixed horizon for every student, not model-specific offline checkpoint selection. Never select different horizons by final-test outcome. Suggested development seed namespace: 92000–92019, subject to collision audit.

Maximum diagnostic evaluation: 2 seeds × 3 checkpoints × 5 conditions × 20 = 600 episodes. Training cap: 12 hours total; evaluation cap: 8 hours total.

### 7.3 Engineering competence gate

For the selected common horizon, require each calibration model to reach at least 60% valid home success on the development set. This is a modest engineering prerequisite for interpreting subsequent spatial experiments, not certification of deployment reliability. Always report the small denominator and uncertainty.

- If the gate passes, freeze the recipe and proceed to P4.
- If it fails, end with a learning-bottleneck report. Do not launch the full coverage study, adaptive acquisition, Diffusion retraining, or continuous-boundary claims.
- If both home-only reference models in P2 achieve at least 60% valid home success at their final step-5000 checkpoints, the additional 15000-update training can be skipped; freeze step 5000 as the common horizon. Do not select whichever data group happens to pass. Do not run it merely because a stage exists.

The non-home development results remain diagnostic; home competence does not imply competence across all supported positions.

## 8. Stage P4 — Factor optimizer randomness and demonstration realization

**Primary question:** Does balanced coverage outperform random selection once the training recipe and checkpoint rule are frozen?

### 8.1 Independent data cohorts

Create two independently generated expert cohorts. Each cohort contains exactly:

- home: 24 accepted training trajectories;
- goal x −20, x +20, y −20, y +20 mm: four accepted training trajectories per position;
- total: 40 accepted trajectories per cohort.

This preserves the old candidate pool's home-heavy composition. Do not quietly replace it with a uniform candidate distribution, which would change the random-selection baseline.

Generate a separate validation set of four accepted trajectories at each of the five locations, for 20 validation trajectories shared by all arms. Validation seeds and trajectories must be disjoint from both cohorts and all development/final evaluation sets.

New accepted-data target: 100 trajectories (80 train + 20 validation). Proposed expert seed namespace: 100000–100999; reserve explicit jobs before generation and verify collisions.

Limit attempts to twice each cell's required accepted quota: at most 200 attempts in total, with a 24-hour cap. Retain failed attempts. An underfilled cell blocks its dependent comparison; do not clone trajectories, relabel failures, use validation as training, or expand the cap automatically. Generated states remain within the simulator's existing reset contract.

The two cohorts are separate data realizations, not a large random sample of possible demonstration distributions. Generalization beyond them remains limited.

### 8.2 Factorial design

Within each cohort select once, deterministically:

- home-only: 20 of 24 home trajectories;
- random: 20 of the 40 pooled trajectories;
- balanced: four from each of the five positions.

Freeze the selected IDs. For every cohort × data-rule combination, train with all three optimizer seeds 1201, 1202, and 1203.

**Total: 2 cohorts × 3 rules × 3 optimizer seeds = 18 students.**

Within a cohort, keep normalization statistics identical across groups and optimizer seeds, computed only from that cohort's 40 train trajectories. Use common image normalization. This reproduces the shared-calibration assumption rather than concealing it. Record validation weighting, sampling, action horizon, optimizer schedule, and checkpoint selection from P3.

Do not pair a unique demonstration subset with a unique optimizer seed as in the earlier matrix. The crossed design is necessary to separate those sources of variation.

## 9. Stage P5 — Fresh independent confirmation and scientific synthesis

### 9.1 Test registration

Before P4 training or inspection of P5 results, freeze:

- 13 target-position conditions: home and x/y ±10, ±20, ±30 mm;
- A0 as primary inference mode;
- 100 reset seeds per condition, common across all models;
- primary contrast: balanced minus random at ±30 mm, using equal-condition macro success;
- secondary outcomes: home retention, ±10 interpolation, ±20 supported positions, and home-only comparisons.

Proposed final seed namespace: 93000–93099, subject to the same collision audit. Never use this set to change the training recipe, choose checkpoints, change sample quotas, or select a preferred inference mode.

**Full evaluation count:** 18 × 13 × 100 = 23400 episodes.

Cap each model's evaluation at eight cumulative hours, with a campaign total of 144 evaluation hours. These are stop limits, not runtime forecasts. Preflight actual disk growth from historical traces and projected throughput. If the forecast is infeasible, revise and freeze a smaller protocol before running any P5 episode; do not truncate adaptively after observing results.

### 9.2 Statistical reporting

The trained model, not an episode, is the relevant training-replication unit. Report:

1. Per-condition counts for every model.
2. Per-model macro success for each region.
3. Paired group contrasts at matched cohort and optimizer seed.
4. The mean contrast within each of two cohorts and its optimizer-seed variability.
5. Between-cohort differences without pretending that two cohorts support precise population estimates.

Treat reset seed as a cluster when aggregating across spatial conditions. Do not calculate narrow binomial confidence intervals by pooling all models and seeds as independent trials.

Only one primary contrast is defined. Secondary inferential families must be declared separately and use appropriate multiplicity control. With only three optimizer seeds and two cohorts, emphasize effect sizes, consistency, and uncertainty; avoid asymptotic significance claims that the design cannot support. Hierarchical modeling, if used, must state its assumptions and sensitivity.

The primary scientific interpretation must report all outcomes, including a null effect, inconsistent direction, or a trade-off with home success. Do not substitute a positive secondary result for a failed primary claim.

### 9.3 Final outcome routes

| Evidence pattern | Conclusion permitted | Next action |
|---|---|---|
| Coverage contrast is consistent across cohorts and optimizer seeds, with acceptable home retention | Evidence for a conditional coverage effect under the frozen protocol | Design a separate automated acquisition study |
| Effect direction changes across cohorts or seeds | Coverage benefit is unstable at this budget | Report variance; examine trajectory composition, not only model averages |
| Home competence remains low | Generalization interpretation is limited by task learning | Return to a bounded learning/contract question in a new protocol |
| A specific checkpoint-selection issue is demonstrated | Selection affects measured performance in this setup | Validate a frozen revised selector on fresh independent data |
| All groups remain poor at ±30 mm despite supported competence | Extrapolation remains unresolved | Consider a separately specified relational representation or wider-support intervention |
| P1 identifies an implementation defect | Previous measurement is affected to the demonstrated extent | Preserve the old evidence, quantify scope, and rerun only affected experiments under new identity |

No route automatically authorizes a new architecture, dataset budget, physical robot, or publication.

## 10. Implementation handoff for an execution AI

This document plans the following modules; they are **not yet implemented** by this planning task.

| Planned file | Responsibility | Verification requirement |
|---|---|---|
| src/spatial/next_stage.py | Stage graph, gate decisions, cumulative budgets | Full, skipped, paused, failed branch tests |
| src/spatial/evidence_audit.py | Frozen campaign and method/data audit | Missing, duplicate, mismatched record rejection |
| src/spatial/checkpoint_diagnostic.py | Explicit selected/final comparison jobs | No checkpoint discovery or test-based selector mutation |
| src/spatial/learning_calibration.py | Fixed-data learning horizon diagnostic | Schedule identity, consistent checkpoint selection |
| src/spatial/cohort_design.py | Independent expert cohorts and fixed subsets | No cross-split/seed leakage; exact quotas |
| src/spatial/factorial_study.py | Cohort × rule × optimizer design | Complete 18-model matrix and matching contrasts |
| src/spatial/hierarchical_report.py | Per-model, per-cohort reporting | No pseudo-replication; explicitly clustered summaries |
| configs/next_stage_v1.json | Frozen scopes, budgets, namespaces, gates | Strict schema and collision preflight |
| tests/test_next_stage.py | State and contract regressions | No mock evidence represented as real research |
| docs/NEXT_STAGE_RUNBOOK.md | English execution and recovery instructions | Commands correspond to implemented CLI |

Reuse existing verified training, explicit-checkpoint evaluation, atomic outputs, hash checking, and project-lock modules. Do not duplicate policy implementations unnecessarily. Extend interfaces only when required by the new frozen recipe.

### Execution sequence

1. Read AGENTS.md, this plan, current run state, and the scoped source modules.
2. Wait for the existing campaign to become idle before changing its source dependencies.
3. Implement P0/P1 and bounded diagnostics first; test them without launching the large matrix.
4. Implement the rest of the conditional graph, including deliberate skip and budget-stop outcomes.
5. Run a minimal real integration rehearsal after code changes affecting training or state handling; retain it as engineering evidence.
6. Freeze code/config/resources and provide a ready report with exact commands.
7. Wait for the user's new-stage launch authorization.
8. After authorization, automatically execute the agreed graph. Failure must preserve evidence and prevent invalid downstream work.

**Planned CLI contract, not an existing command:** next-stage-preflight; next-stage-launch --confirm NEXT_STAGE; next-stage-verify --run <explicit path>. The execution AI must implement and verify these names before documenting them as runnable.

## 11. TUI and unattended operation requirements

Keep existing B/F/E/P/R behavior compatible. Do not repurpose B silently while an older student campaign exists. Add an explicit new-stage selection or a distinct documented launch action.

Display: protocol version, active stage, completion units, training updates, accepted/attempted expert data, evaluated/valid/successful episodes, remaining cumulative budgets, checkpoint path, and reason for any skip or pause.

Pause training at optimizer boundaries and evaluation at episode boundaries. Save model, optimizer, scheduler, random states, sampler state, elapsed budget, and frozen identity. Resume by explicit run identity, never a directory scan for the latest checkpoint.

Resource waiting must not reset budgets or erase STOP. Report insufficient disk/GPU resources as a bounded pause. Ordinary terminal output or a passing unit test is not evidence that a scientific gate passed.

## 12. Priority and resource summary

| Stage | Priority | Maximum new workload | Conditional? |
|---|---|---|---|
| P0 | Immediate after current run completes | Offline final audit | Completion required |
| P1 | Before new training | 12 replay checks if needed; 2 hours | Replay only if necessary |
| P2 | First new simulation experiment | 1200 A0 rollouts; 16 hours | Contract audit must pass |
| P3 | Diagnose learning | 2 × 15000 updates; 600 rollouts; 20 hours | Skip if sufficient competence already demonstrated |
| P4 | Controlled replication | 100 accepted expert trajectories, ≤200 attempts; 18 students | Frozen recipe and competence gate required |
| P5 | Independent scientific confirmation | 23400 A0 rollouts; ≤144 hours | Complete registered P4 inputs required |

Per-student P4 training remains bounded by the frozen recipe and at most eight hours, giving a ceiling of 144 training hours across 18 students. Historical training took far less time, but that is not a guarantee for the revised recipe. Gate failure stops expansion rather than spending the full ceiling.

The first recommended execution scope is **P0–P3**, followed by a report. Prepare P4/P5 code in advance, but do not equate readiness with authorization to consume the full campaign budget.

## 13. Longer-term objective

If the controlled coverage effect survives replication, the next scientific question is whether an automated expert can allocate a fixed accepted-demonstration budget more effectively than fixed random or balanced allocation. A future acquisition study must separately account for expert attempts, simulator lookahead, learner diagnostic rollouts, and accepted trajectories.

If training support is expanded beyond ±20 mm, reclassify test locations honestly: a previously extrapolative location may become interpolative. Define a new untouched confirmation set before evaluating the intervention.

Only after controlled ACT evidence should a same-expert-data Diffusion student become a primary cross-model study. A second fully simulated task can subsequently test transfer of the evaluation protocol. Neither step requires human teleoperation, and neither is claimed to be implemented here.

The intended contribution is an evidence-based account of where a learned policy works, why measured rankings vary, and when a fixed demonstration budget expands its supported operating region—not a predetermined positive result for a particular model or sampling rule.


