# N9 Spatial Response Study — Executable Research Specification

Prepared: 2026-09-21. Status: DESIGN ONLY; no experiment has been launched.
Project: C:/Users/28389/Desktop/doastraforgpt.
Read this file together with EXPERIMENT_MATRIX_DRAFT.json and EXECUTOR_HANDOFF.md.

## 1. Decision and research question

Evaluate existing frozen policies before investing in another training intervention.

Question: For each existing policy checkpoint, how does closed-loop task success change when the target and object are translated away from the nominal task geometry, with the robot and camera fixed?

Primary study: joint target/object translation along the simulator world x and y axes at signed distances of 10 and 20 mm.
Secondary study: target-only translation at signed 20 mm on both axes.
Control: a newly evaluated home condition on the same fresh reset window.

The first output is a finite-grid spatial response profile. It is not a certified generalization boundary, an architecture benchmark, or a claim that these policies achieve reliable deployment performance. Translation of the target and object together preserves their relative geometry but changes their relation to the stationary robot and camera. It is not a global coordinate transformation of the entire system.

The latest N8 result motivates this design: Diffusion's mean home success increased from 3.21% to 13.34% across four new optimizer seeds under a longer recipe. It remains low, and update count is confounded with learning-rate scheduling. The old ACT d24 checkpoints have higher measured home success under their own recipe, but unequal recipes and two versus four trained models preclude an architecture-only conclusion.

## 2. Scope and prerequisites

Use six existing checkpoints, all in the d24 data arm:
- ACT A0, seeds 3101 and 3102, N5 step_001000.
- Diffusion, seeds 4301–4304, N8B4000 step_004000.

Exact relative checkpoint paths and modes are in EXPERIMENT_MATRIX_DRAFT.json. ACT checkpoint directories were verified to exist during planning; the four Diffusion checkpoints have completed training/evaluation receipts. The execution Agent must verify every checkpoint and processor hash before freeze.

Do not choose the best-performing seed. Do not add old Diffusion seeds 4201/4202 to the primary set. Do not select intermediate checkpoints, retrain models, modify action horizons, tune temporal ensembling or change normalization.

Before formal launch:
1. Complete the N8 evidence closure specified in ../20260921_n8_complete_closure/NEXT_TASK_PLAN.md, including the PF2 power-interface and output-routing repairs.
2. Audit the exact demonstration IDs and initial target/object positions for both policy families. A shared d24 label does not by itself prove identical training data.
3. Describe training support from recorded geometry. A home-trained model may have random object positions; do not call every moved object out of distribution.
4. Confirm that the proposed spatial conditions are implemented as specified and physically meaningful.
5. Freeze identities, unused evaluation windows and the full matrix before any formal N9 outcome is inspected.

Development and test preparation may proceed while the N8 analysis closes. Formal evaluation waits for accepted prerequisites and an explicit user launch instruction.

## 3. Fixed evaluation matrix

| Kind | x displacement (mm) | y displacement (mm) | Number |
|---|---|---|---:|
| Home | 0 | 0 | 1 |
| Joint | -20, -10, +10, +20 | 0 | 4 |
| Joint | 0 | -20, -10, +10, +20 | 4 |
| Target only | -20, +20 | 0 | 2 |
| Target only | 0 | -20, +20 | 2 |

Total: 13 conditions x 6 checkpoints x 100 resets = 7,800 attempted episodes, 78 cells.
One rollout per reset/checkpoint/condition. Maximum 1,000 steps. No outcome-based early stopping.

Joint means translating both the target marker and object initial x/y by the same vector. Target-only means translating the target marker while leaving object and robot initial states unchanged. Robot base, joints, camera, orientations, textures, physical parameters and action semantics remain unchanged.

No object-only branch, diagonal displacement, rotation, 40 mm grid or new demonstration collection is included. These are potential later extensions, not missing tasks.

Use the existing condition IDs exactly:
home; joint_x_m020, joint_x_m010, joint_x_p010, joint_x_p020; corresponding joint_y IDs; target_x_m020, target_x_p020, target_y_m020, target_y_p020.
The JSON gives offsets in metres. Do not confuse mm with simulator metres.

## 4. Geometry and reset contract

The inspected implementations in src/spatial/backend.py and scripts/n6c_batched_eval.py place the target using sign_home_xy + delta and move object qpos by delta, then call mj_forward. Their support is not proof that every candidate position is feasible.

Required reset-level tests, without policy outcomes:
- On a fixed seed, joint translation changes target and block positions by exactly delta within an explicitly justified numerical tolerance (initial target 1e-6 m).
- Relative block-to-target position and yaw are preserved under joint translation.
- Target-only translation preserves block, robot, camera and orientation states.
- Alternating shifted -> home -> shifted resets on the same environment restores the true home state. Check persistent model.body_pos, not only qpos.
- Verify the same transformed initial task state for ACT and Diffusion and for every batch slot.
- Detect clipping, nonfinite values, collisions or out-of-workspace placements using existing simulator bounds/geometry. An implementation envelope of 0.15 m is not a reachability certificate.
- Record the full raw reset seed list and geometry-audit results. Do not silently drop seeds because a policy fails.

If a candidate condition is invalid, block freeze and return a documented revision. Do not repair the matrix after seeing model outcomes. Failure without demonstrated reachability must be labelled unresolved task feasibility, not proven policy generalization failure.

Use existing predicate: distance <= 0.015 m AND yaw error <= 5 degrees. Audit agreement with environment termination. Do not substitute coverage for the success predicate.

## 5. Fresh seeds, validity and stochastic inference

Candidate formal reset window: 91000–91099.
Candidate development/rehearsal window: 90900–90909.
These are proposed values, NOT certified unused. Before freeze, audit all project experiment configs, run/job manifests and expert-data provenance. Avoid large trace/weight scans. Output SEED_AUDIT.json with exact ranges and sources.

If either window has been used, deterministically select the next unused contiguous range of the required length and update the DRAFT before launch; record why. Never replace individual seeds after outcomes. Formal seeds must not be used for pilot policy rollouts. Geometry-only preflight on them is permitted and must be recorded.

Share the formal reset window across all models and conditions intentionally. This enables matching of underlying resets; different translated conditions do not have identical absolute states.

Validity:
- Report all attempted episodes, initial-success exclusions and technical failures by condition.
- Marginal success excludes initial-success episodes according to the existing rule.
- For each home/shift contrast, use the intersection of valid reset keys and report exclusions on both sides.
- Joint translation should preserve initial eligibility; any discrepancy is a contract issue to investigate.
- Target-only translation can change initial eligibility. Report the conditional paired estimand and marginal estimands separately; do not compare rates with different denominators as if they were paired.
- Never force a denominator of 98, 99 or 100. Derive it from records.
- Technical failures prevent a PASS cell; they are not silently excluded policy failures.

Diffusion uses the validated fixed batch size 10; ACT uses its existing single-environment A0 evaluator. Keep stable groups of 10 consecutive reset seeds and fixed slot assignment in each Diffusion condition. No mixing conditions or checkpoints within a batch. Preserve finished slots until batch completion.

The current batched evaluator seeds one RNG stream for the batch, using the minimum inference seed. Record actual batch seed, grouping and slot mapping. Do not claim independent per-episode inference generators or matched ACT/Diffusion noise. Use the same grouping across conditions and preserve it on resume.

## 6. Estimands and reporting

Primary outputs are estimation, not a search for significant cells:
1. Per-checkpoint absolute success profile at home and all eight joint conditions.
2. Per-checkpoint paired risk difference: shifted minus home, on jointly eligible resets.
3. Per-checkpoint equal-direction mean difference at 10 mm and at 20 mm. There are four signed axis directions at each radius.

For a radius summary, average the four direction-specific paired estimates with weight 1/4; do not pool condition rows into independent observations. Report each constituent denominator and all direction-specific results. Never assume monotonicity or radial symmetry. Positive shifted effects are allowed and must remain visible.

Across optimizer seeds, show every checkpoint, the family-specific descriptive mean and range. Do not pair ACT optimizer seed 3101 with Diffusion seed 4301 as a matched training replicate. Different policy families have different recipes and replicate counts.

Secondary outputs: target-only response, final distance/yaw, timeout rate and audited qualitative failure categories. If continuous endpoints use different termination times, state that limitation. Ratios to home success are optional descriptive supplements, never the primary endpoint because the baseline may be near zero.

Uncertainty:
- Publish raw counts and denominators as the primary evidence.
- Marginal Wilson intervals and paired binary intervals may be reported as conditional model-based intervals; state episode-independence assumptions.
- Include a paired batch-block bootstrap sensitivity analysis for Diffusion: resample the ten frozen reset batches, keeping home/shift, directions and slot membership together; 10,000 replicates with a fixed recorded analysis seed. Recompute denominators on each draw. Report undefined draws, do not silently replace them.
- For consistency, the same reset blocks can be used for ACT sensitivity. Ten blocks is a small sample; bootstrap intervals are approximate.
- Shared batch RNG and shared evaluation resets limit naive episode-level inference. Do not advertise exact population coverage.
- Cross-seed summaries describe these fixed trained models. Do not derive a model-population interval by pooling thousands of episode rows.

There is no confirmatory p-value family in this first mapping study. Avoid a grid of uncorrected p-values or selecting the most dramatic displacement. A later confirmatory study must freeze a hypothesis, effect-size target, multiplicity family and unused resets before its own data.

Do not inherit research.json tau=0.8 or its nearest_tau selection rule. There is no agreed practical success threshold for these models. Use the term spatial response profile. A sampled supported region can be proposed later with an externally justified threshold and simultaneous uncertainty; no interpolation between these sparse grid points is certified here.

## 7. Code work required from execution Agents

This is a specification, not a statement that the new runner already exists.

The current scripts/n6c_batched_eval.py run-node path hardcodes the catalog to home. src/spatial/student_eval.py already accepts an explicit catalog for ACT. Reuse verified rollout behavior but create a separately identified N9 coordinator; do not change historical N6/N8 run semantics.

Planned files:
- configs/n9_spatial_response.json: validated, executable frozen configuration derived from the draft.
- scripts/n9_spatial_eval.py: preflight, freeze, authorized launch, status and resume.
- scripts/n9_spatial_report.py: immutable aggregation and plots.
- tests/test_n9_spatial_contract.py: matrix, geometry, eligibility and schema checks.
- tests/test_n9_spatial_resume.py: batch atomicity, identity and budget checks.
- docs/N9_OPERATOR_GUIDE.md: exact implemented commands, TUI status and recovery.
- New launch/monitor wrappers only if needed by the existing project convention.

Do not treat the planning JSON as an executable config. The runner must reject DESIGN_ONLY_NOT_LAUNCHABLE and missing freeze/authorization records.

Prefer an explicit catalog parameter or a new adapter over duplicating the entire evaluator. Record hashes for shared modules. No edits while another active campaign depends on them. Update only genuinely required interfaces and run the corresponding N8 regression tests.

Job identity must include protocol, checkpoint/processor identity, full condition geometry, reset and inference plan, evaluator/code identity and step limit. Current IDs alone are insufficient protection if a condition ID is reused with a different offset.

Resume must preserve batch membership and RNG identity. If a partially persisted batch must be rerun, retain/mark prior fragments and replace only under a verified atomic recovery contract. Never pack unfinished slots into a newly composed batch. Verify no duplicate completed episode keys.

TUI requirements: show model, condition, cell count out of 78, attempted episodes out of 7,800, valid/excluded/error counts, heartbeat, active budget, paused/completed status and exact run path. Preserve existing pause/continue controls and STOP behavior. Do not introduce another coordinator or clear a STOP marker automatically.

## 8. Tests and rehearsal

Before launch:
- Pure tests: 13 unique conditions, 6 exact model IDs, 78 cells, 7,800 unique jobs; metre conversion; unsafe paths; changed geometry changes identity.
- Synthetic analysis fixtures: different initial-success masks, zero successes, all successes, no discordance, technical failures, empty intersections and known directional means.
- State tests: pause mid-batch, resume, duplicate avoidance, code/checkpoint drift rejection, accumulated budget and no overwrite of historical outputs.
- Reset-contract tests described above.
- Real short rehearsal on the separate development window only after implementation/rehearsal authorization: one fixed ACT checkpoint and seed-4301 Diffusion, home plus joint_x_p020, ten resets per condition (40 policy episodes total). Do not select rehearsal checkpoints by best success.
- Exercise remaining transformation directions through reset-only checks. If rehearsal suggests a code defect, fix it and repeat only affected checks.
- Rehearsal acceptance is integrity, finite actions and correct recovery; low success is not a technical failure.
- Do not tune policies from rehearsal outcomes. Rehearsal records are excluded from final results.

The current request authorizes design preparation. It does not authorize running this rehearsal or formal matrix.

## 9. Resource plan

Measured anchors from completed node elapsed.json:
- Diffusion 4000: 5,193.515; 5,121.672; 5,029.469; 4,803.578 seconds for 150 episodes each.
- ACT d24 N7: 922.406 and 970.766 seconds for 150 episodes each.

Weighted means: 33.58039 seconds per attempted Diffusion episode; 6.31057 seconds per ACT episode.
Formal matrix: 5,200 Diffusion + 2,600 ACT episodes.
Estimated active time: 53.06 hours. Using conservative anchors 38.1 s and 7.0 s gives 60.09 hours. These extrapolate home timings; shifted workloads may differ.

Proposed caps, to be frozen before authorization:
- Whole formal campaign: 72 active hours, including bounded retries and orchestration overhead.
- Each 100-episode cell: 2 active hours.
- Separate development rehearsal: 2 active hours.
- One GPU worker; no simultaneous independent render/training workloads.

Do not sum per-episode wall_s, which repeats batched elapsed time. Disk demand must be estimated from existing trace sizes for 7,800 records plus a 20% reserve; do not invent a storage number.

If predicted cost exceeds the cap before launch, return a revised matrix for review. After launch, stop safely at the cap; never silently reduce seeds/conditions or expand hours. Low success must not trigger early stopping or more seeds.

Execution order: complete home anchors first, then run the remaining conditions in one deterministic frozen order, with all six models per condition. Do not adapt order or scope to success rates. Reuse model loading only if identity and state reset behavior are preserved.

## 10. Outputs and acceptance

Create a new runs/n9_spatial_response_<freeze_id>/ and reports/n9_spatial_response_<freeze_id>/ when authorized. Never append to N8 directories.

Required artifacts:
- frozen_protocol.json, checkpoint/input/code hashes and SEED_AUDIT.json
- GEOMETRY_AUDIT.json and REHEARSAL_ACCEPTANCE.md
- jobs, batch groups, manifests, terminal receipts and cell gates
- episode evidence and traces with checksums
- CELL_COMPLETENESS.csv, RESPONSE_CURVES.csv, PAIRED_CONTRASTS.csv
- TRAINING_SUPPORT_AUDIT.md, METHODS.md, CLAIMS_AND_LIMITATIONS.md
- figures showing all model curves and directional effects
- FINAL_REPORT.md, TEST_EVIDENCE.md and an index linking every result

Final acceptance requires all 78 planned cells accounted for. A stopped or failed matrix gets an explicitly partial report. Reconcile 7,800 attempted episodes without replacing scientifically poor outcomes.

All publication-facing prose and figure text are English. Use real data plots. Keep communication with the user in Chinese.

## 11. Decisions after this experiment

- If home remains low and displaced performance is also low: report a floor-limited profile. Do not conclude a narrow spatial boundary. Propose one bounded calibration hypothesis only if a new study is needed.
- If joint translation degrades performance reproducibly: propose a matched-size spatial data-allocation intervention using independently generated expert cohorts; freeze a new independent confirmation window.
- If degradation differs by direction or target-only versus joint motion: characterize anisotropy or geometry sensitivity; do not infer a representation mechanism without an intervention.
- If no clear change is resolved: report uncertainty. Absence of detected degradation is not equivalence.
- If useful evidence is complete: close this stage with a reproducible paper/report instead of automatically expanding the matrix.

Do not launch routing, distillation, 40 mm scans, new training or real hardware as hidden follow-on tasks. They require a specific scientific question and separate scoped design.

## 12. Agent handoff

One runtime-code owner implements coordinator and TUI integration. One analysis owner implements reporting after agreeing the record schema. One reviewer verifies contracts and numbers. They must not edit the same files concurrently. GPU/rehearsal/formal execution remains serial under one operator.

The planner receives the final draft config, exact implemented commands, test evidence, estimated resource use and all unresolved limitations before launch. Read EXECUTOR_HANDOFF.md for the ordered checklist.

All files and outputs remain under doastraforgpt. Do not access doastra or modify LeRobot dependencies. This plan is based on inspected local code and results; it does not claim a new literature review.
