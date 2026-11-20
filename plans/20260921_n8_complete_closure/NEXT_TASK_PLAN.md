# N8 Complete: Evidence Closure and Spatial Study Design

Status review: 2026-09-21 17:35–17:38, China time.
Project root: C:/Users/28389/Desktop/doastraforgpt.
Role: planning and evidence review. Implementation is assigned to execution Agents.

## 1. Current decision

The existing N7 -> N8A -> N8B1000 -> N8B4000 chain is complete. Do not resume it, retrain completed models, or automatically start N9. The next deliverable is an accepted analysis package and an updated English paper, followed by a bounded spatial-evaluation protocol.

This plan supersedes the pending-fourth-evaluation status in ../20260921_n8b_three_pairs/NEXT_TASK_PLAN.md. That file's detailed C1 regression fixtures and output-isolation requirements remain applicable. This document is the current entry point.

## 2. What was verified

N8B4000 terminal reports COMPLETE at 2026-09-21T09:35:06.148256+00:00, with eight of eight nodes complete: four trainings and four evaluations. Used active time is 28,413.3 seconds (7.89 hours), within the 12-hour cap. State records active_since=null and children=[]; the chain log records sequence complete at 17:35:45. These are persisted-state observations, not a machine-wide claim that no process is running.

Both N8B branches have four PASS evaluation gates. Each cell has 150 CSV rows, 150 unique reset seeds and 148 jointly valid pairs. Gate-referenced CSVs were read directly. Initial-success exclusions, complete manifest identity and recorded initial-state trace compatibility still require the final integrity audit.

| Optimizer seed | 1000-step successes | 4000-step successes | Difference, pp | Gain/loss | Exact raw p | Holm p, four comparisons |
|---|---:|---:|---:|---:|---:|---:|
| 4301 | 6/148 | 13/148 | +4.73 | 10/3 | 0.09228516 | 0.09228516 |
| 4302 | 4/148 | 21/148 | +11.49 | 19/2 | 0.0002212524 | 0.0006637573 |
| 4303 | 4/148 | 18/148 | +9.46 | 16/2 | 0.001312256 | 0.002624512 |
| 4304 | 5/148 | 27/148 | +14.86 | 24/2 | 0.00001049042 | 0.00004196167 |

The planner recomputed these diagnostics independently from paired binary CSV outcomes. Exact p is twice the smaller Binomial(gain+loss, 0.5) tail, capped at one; Holm uses all four planned same-seed comparisons. These calculations do not call the defective precision-sensitivity interface. They are review calculations pending full provenance and trace audit, not a replacement for the formal analysis package.

Descriptive mean success across the four models increases from 3.2095% to 13.3446%, a gain of 10.1351 percentage points. Effects range from +4.73 to +14.86 points. All four point estimates improve; three of four fixed-model paired tests pass Holm-adjusted alpha=0.05. Seed 4301 does not pass that threshold; do not omit it.

The denominator 592 in an aggregate calculation is four models times 148 valid episodes, not 592 independent training replicates. No model-population confidence interval is claimed here.

## 3. Scientific interpretation and necessary corrections

Supported conditional statement:
> On the fixed 24-demonstration home dataset and the shared development reset window, the 4000-update Diffusion recipe improved success relative to the 1000-update recipe for all four newly evaluated optimizer seeds.

The intervention stretches the learning-rate schedule together with the number of updates. Describe a recipe effect. Do not state that update count alone caused the improvement, that Diffusion has reached its ceiling, or that undertraining has been ruled out.

The new evidence changes the earlier concern: low Diffusion success is sensitive to training choices and cannot be treated as an immutable architectural property. It does not erase prior ACT checkpoint results. Those comparisons retain their exact data, budgets and evaluation scope; the new four Diffusion seeds must not be silently appended to the frozen N7 testing family.

The broader project studies learning and spatial robustness under limited demonstrations. N8 closes a calibration question within that project. It has not yet established a transferable spatial boundary, a broadly superior architecture, or real-robot generalization. An operationally useful home policy also cannot be inferred from a mean success of 13.34% without a justified practical criterion.

Do not substitute relative improvement for practical performance. Report absolute success, failures and uncertainty alongside the approximately 4.16-fold descriptive ratio if that ratio is used.

## 4. Work packages and ownership

### E0 — Seal completed evidence

Owner: existing runtime/evidence Agent.
Inputs: the two N8B run directories and original frozen manifests.
Outputs: a new report package's CELL_COMPLETENESS.csv and SOURCE_HASHES.json.

Required actions:
1. Reconcile all eight training terminals and eight eval gates across both branches.
2. Verify correct checkpoint step, recipe/schedule, fixed demonstration identities, evaluator version, reset window, hashes and exclusions.
3. Check unique reset/condition keys and identical intended reset sets. Record both marginal valid sets and their intersection.
4. Audit recorded initial states using the established PF2 trace mechanism; report how many were compared and what equality does not establish.
5. Preserve all source artifacts. Never rewrite gates, manifests or results to satisfy checks.

Acceptance: no missing planned cell; all discrepancies explicitly resolved or reported as blockers. Do not rerun valid experiments merely to regenerate report metadata.

### E1 — Repair the outstanding analysis defects

Owner: one analysis-code Agent. Check for other active users of these files before editing.
Scope: scripts/pf2_paired.py, scripts/pf_evidence.py, relevant focused tests, launcher generator and affected analysis launchers only.

The source hashes are unchanged from the preceding review:
- pf2_paired.py: 00e74e33262b009e6f76271302e22f158807a9c309199c7a52959d4a4e587f5b
- pf_evidence.py: 7e159ec36916a286d1a8086350ae91ca33944e9e6cc65ebdfd46403f8ea1a32e

Defect 1: pf2_paired.py line 358 calls discordance_sensitivity(n, loss/n), but the second positional argument is target_power. The report at line 532 still labels it 0.8.
- Supply target_power=0.8, alpha=0.05 and named loss_rates.
- Guard against positional confusion, preferably keyword-only optional parameters.
- Derive prose and short summaries from actual metadata.
- Test the real analyse/report call path.
- Independently validate the zero-loss binomial-tail fixtures from the preceding plan: n=148, gain=.015 gives power .0248543633990; the .001 grid first reaches .8 at gain=.053, giving .8015338440711.
- Confirm success counts, differences, intervals and exact p values remain unchanged by the power-interface fix.

Defect 2: PF2 still resolves different contrasts to one package/pf2 directory with fixed filenames.
- Add explicit contrast-specific destinations and corresponding index entries.
- Preserve all historical reports; refuse repeat writes unless a deliberately separate new destination is selected.
- Test coexistence, no prior-file mutation, collision refusal and path containment.
- Update the source launcher generator together with generated launchers to prevent reintroducing the collision.

Acceptance: focused regression tests pass and the actual final entry points resolve distinct output locations. Provide a patch summary and test evidence; do not merely mark this plan complete.

### E2 — Build the final immutable evidence package

Owner: statistical analysis Agent, after E0 and E1.
Destination: reports/post_n8_closure_<timestamp>/.
Required layout:
- INDEX.md
- CELL_COMPLETENESS.csv
- SOURCE_HASHES.json
- TEST_EVIDENCE.md
- METHODS_AND_CORRECTIONS.md
- CLAIMS_AND_LIMITATIONS.md
- FINAL_SYNTHESIS.md
- pf2/new4_within_seed_recipe/
- pf2/schedule_S_minus_D/
- pf2/duration_F_minus_S/
- pf2/combined_reference/
- pf4/ for the original frozen N8B supplementary matrix

Primary result: four same-seed 1000/4000 contrasts. Include paired counts, risk difference, declared uncertainty intervals, exact p, four-member Holm correction and all four model-level effects. Reconcile against the table above; investigate differences before publishing them.

Secondary decomposition: old seeds 4201/4202 with D=(1000 updates, schedule 1000), S=(1000,4000), F=(4000,4000). Success counts are D:4,4; S:9,5; F:6,18, each out of 148. Compute all contrasts on verified common pairs. The telescoping identity is not causal mediation and does not prove identical intermediate training histories.

Supplementary analysis: retain the existing frozen sixteen-comparison cross-seed matrix and its original eight-member families. Do not refreeze, change membership or call cross-seed pairings sixteen independent training replications. Keep the old two seeds separate from the new four in primary presentation.

Acceptance: numerical provenance is complete, all scopes are explicit, intervals match methods, output links work, and every headline conclusion names its limitations.

### E3 — Revise the English scientific output

Owner: manuscript Agent, after E2 acceptance.
Input: accepted final package and the existing September 17 manuscript.
Output: a NEW dated English manuscript directory; preserve older manuscripts.

Required additions:
- A clear question linking limited-data learning calibration to spatial robustness.
- Full N6–N8 chronology, including adaptive decisions and reused development windows.
- Four-seed paired-effect plot with all runs shown.
- Old-seed D/S/F plot, clearly separated from new-seed replication.
- Evidence/claim table: observed, supported conditionally, unresolved, not tested.
- Corrected statements about undertraining and architecture comparison.
- Data/code/provenance and reproducibility limitations.

Use deterministic plots from verified data. Do not generate synthetic result images. Do not manufacture prospective registration, independent cohorts or real-robot evidence.

Stage completion means a reproducible report and manuscript ready for scientific review. It is not a guarantee of journal acceptance. A new major experiment is not mandatory merely because a draft exists.

### E4 — Prepare, but do not launch, the spatial follow-up

Owner: design executor under the planning Agent.
Output: NEXT_SPATIAL_PROTOCOL.md plus a machine-readable draft matrix and resource estimate in a new plans subdirectory.
Dependencies: E2 interpretation; this task grants no experiment-launch authority.

Recommended first question:
How does a frozen policy's success change when task geometry moves away from demonstration support, after explicitly accounting for its home performance?

Require the protocol to specify:
1. Model/checkpoint selection without using future held-out outcomes. Preserve optimizer-seed coverage; do not select the best Diffusion seed.
2. Home anchor plus a small finite displacement grid with explicit coordinates, units, directions and target/object/joint semantics.
3. Development and genuinely unused test windows. Verify task-state identity and exclusion rules across paired policies.
4. Primary estimand, practical success threshold and multiplicity family before execution. If no justified operational threshold exists, call the result a response curve, not a validated boundary.
5. Absolute success curves for every model. Avoid unstable ratios to a near-zero home denominator; relative degradation is supplementary.
6. A finite budget estimated from completed batch/node wall times. Per-episode wall_s may duplicate batch time; do not sum it blindly.
7. Fixed integrity gates, failure handling and a stopping rule. Poor success is a scientific outcome, not a reason for technical retry.
8. Deterministic trace sampling across success/failure and geometry, with auditable failure categories.
9. An explicit interpretation limit: weak home learning constrains what spatial failures can establish.

Rank subsequent options:
- First: small, frozen spatial-response evaluation using existing trained checkpoints.
- Next, only if justified: matched-size data-allocation intervention across independently generated expert cohorts.
- If practical home competence is essential but insufficient: a separately bounded calibration study with a specific hypothesis, not an unlimited increase in training steps.
- Defer routing, distillation, broad model sweeps and physical transfer until they answer a demonstrated need.

A fresh spatial experiment is a new scope and must be reviewed before launch. The existing chain has fulfilled its registered scope.

## 5. Resource and coordination rules

Only write under doastraforgpt. Never access doastra or modify LeRobot dependencies. Preserve TUI, STOP semantics, existing locks and other Agents' work. E0 and a dependency-isolated E1 can proceed independently; E2 waits for both, E3 waits for accepted E2. Do not have multiple Agents edit PF2 or its tests concurrently.

Do not invent another training run to keep the GPU occupied. The next bottleneck is evidence quality and synthesis, not GPU availability.

## 6. Completion report required from execution Agents

Return exact paths, actual checks performed, all four seed contrasts, numerical reconciliation, source hashes, remaining limitations, and a proposed next bounded protocol. Distinguish implemented code, passed checks, completed experiments and supported scientific claims.

Planner review coverage: terminal/state/chain records, all eight N8B eval gates, their CSVs, reset uniqueness, independent paired counts and exact/Holm calculations, analysis source signatures and paper index. No GPU run, complete trace audit, source-code edit or runtime control was performed during this planning turn.
