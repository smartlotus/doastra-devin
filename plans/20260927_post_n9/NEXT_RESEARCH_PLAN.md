# Post-N9 Research Plan — From Spatial Baselines to a Tested Selection Method

> Execution update after web reviews r4/r5: use [the bounded pairing-increment plan](../20260927_pairing_increment_execution/EXECUTION_PLAN.md) for the next task. The repeat-home campaign and18-model pilot below are historical proposals, deferred pending that decision. They are not the current execution queue. The current offline quotas count expert attempts, not accepted demonstrations.

Date: 2026-09-27. Track: L1 / PushT.
Status: planning and development handoff; no new collection, rollout or training is launched by this plan.
Read RESEARCH_FINDINGS.md in this directory for the result audit and interpretation.

## 1. Objective and decision

Long-term objective: develop an effective generalization method and validate it on genuinely independent evidence. S1 is already complete and remains separate.

Immediate question: do paired home-to-shift failures contain reproducible information for choosing demonstrations, beyond ordinary shifted failure frequency and spatially balanced selection?

N9 provides directional hypotheses and outcome turnover, but its single demonstration cohort and low home success do not establish method effectiveness. Do not restart N9 or enlarge its grid now.

The existing long-term code under research/generalization is offline preparation, not an end-to-end method experiment. Reuse it and explicitly close the missing execution adapters.

## 2. Evidence to preserve

Source run: runs/n9_spatial_response_5703c375964a.
Source package: reports/n9_spatial_response_5703c375964a/final.
Registered window: 91000–91099.
78 complete cells, 7,800 attempts, 24 initial-success exclusions.
The source package is immutable. All new analyses go to a dated post_n9 directory.

The inspected N9 input hash map contains 15,991 matching entries. This planning review also independently reconciled all 7,800 episode JSON rows with reported counts. Reuse this audit unless inputs change; do not spend GPU time reproducing completed cells for formatting reasons.

Existing operational behavior: BAT-only start/pause/resume; read-only TUI; fixed Diffusion batch membership; GPU serial; CPU analysis may run independently. Preserve these capabilities in new stages.

## 3. Stage P0 — Offline transition and ranking audit

Owner: analysis Agent. Dependency: none beyond the completed N9 evidence.
GPU budget: zero. Scope target: one working session, at most four analyst hours before reporting unresolved items.

Implement or extend analysis in research/generalization rather than altering the frozen N9 evaluator. Proposed files:
- research/generalization/n9_diagnostics.py
- tests/test_generalization_n9_diagnostics.py
- reports/post_n9_<date>/TRANSITIONS.csv
- reports/post_n9_<date>/RANK_STABILITY.json
- reports/post_n9_<date>/TRACE_DIAGNOSTICS.md
- reports/post_n9_<date>/METHOD_DECISION.md

Tasks:
1. Import N9 records with explicit checkpoint, condition, reset and eligibility identities. Mark the imported outcomes as development for subsequent method design; do not rewrite their original formal-stage provenance.
2. Report all four binary transition states, gains, losses, retained success, loss/home-success and loss/all-valid for every model/condition.
3. Report target-only eligibility intersections and marginal denominators separately.
4. Compute the current acquisition rule's rankings from actual N9 outcomes. Compare balanced, ordinary shifted-failure and paired-risk allocation at the same demonstration-selection budget.
5. Resample the existing ten reset blocks jointly across conditions. Report rank order frequencies and allocation variation, not merely a single winning direction. A Wilson endpoint is a heuristic under this batch dependence.
6. Count whether different strategies actually choose different demonstrations/quotas. If allocations coincide, do not launch nominally different training arms and call their agreement an ablation result.
7. Use a deterministic trace sample from each of the four transition classes for home/joint_x_p020/target_y_m020/target_y_p020. At most two smallest reset IDs per available class/model/condition; report empty classes. Review approach, first contact if observable, final error and yaw. Missing contact labels are unknown, not inferred from distance alone.
8. Summarize training support already verified by N9: shared24 IDs, fixed target, random initial object positions. Only inspect unresolved expert/filter and observation/action-contract fields; do not restart an unrestricted audit of the entire project.

Acceptance: independently reproduced counts match the final package; all models/directions retained; score uncertainty and missing observables stated; no claim that conditional failures are uniquely spatial.

## 4. Stage P1 — Bounded repeat-home diagnostic

Purpose: determine how much success turnover can occur without changing the spatial condition. It does not determine an operational competence threshold.

Prepare the implementation now; execute only under an explicit diagnostic-launch instruction. Use a separate development run, never append to N9.

Matrix:
- The same six checkpoints.
- Home only.
- The first40 reset seeds of the existing N9 window, 91000–91039, selected by index before inspecting subset outcomes.
- Two NEW inference-noise realizations per model/reset.
- 6 x 40 x 2 = 480 additional episodes. The corresponding original N9 home and shifted records are references, not newly collected observations.

These seeds are deliberately reused development cases for repeated measurement; do not call this a fresh confirmation set. Record the exact subset and the two inference-stream identifiers before launch. Derive new streams reproducibly from a registered stage/model/repeat/block identity. Keep Diffusion batch10 and original slot grouping. Include repeat identity in job keys; N9's repeat-zero records cannot be reused as new replicates.

Output:
- PAUSE_AND_IDENTITY_ACCEPTANCE.json for the new adapter, where affected.
- REPEAT_HOME_TRANSITIONS.csv.
- NOISE_VS_SHIFT_DIAGNOSTIC.md.
- Immutable config, jobs, traces, hashes and a completeness ledger.

Analysis:
- Compare original home to each repeated home; compare repeated homes to each other.
- Report absolute discordance and losses per jointly valid reset, conditional losses with their small denominators, and uncertainty grouped by reset/batch.
- Compare these diagnostics with N9's fixed spatial contrasts on exactly the same40 resets.
- Do not assume subtracting home-repeat disagreement identifies a pure causal spatial effect.
- For ACT, unexplained disagreement despite deterministic inference requires a reset/state/software audit before interpreting a representation mechanism.
- For Diffusion, large repeat-home turnover weakens a rule based on a single home-success observation.
- A score whose allocation changes strongly across repeat/block resampling remains a developmental candidate; fallback to balanced selection is valid.

Cost estimate: 320 Diffusion episodes x33.58039 s +160 ACT episodes x6.31057 s = about3.27 active hours, excluding startup overhead. Hard proposed diagnostic cap:5 hours. No outcome-based extension of resets until a desired home-success denominator is reached.

If P0 establishes that the full paired proposal is already identical to the balanced/raw-failure proposal, P1 is optional for method selection. Report that degeneracy and choose the simpler baseline rather than spending compute to validate a non-distinct arm.

## 5. Stage P2 — Freeze a matched-size demonstration-selection pilot

This first method pilot studies SELECTION from a common candidate pool. It does not yet claim online active-acquisition efficiency. This distinction avoids confusing differing expert acceptance rates or demonstration counts with a better rule.

Default policy family: ACT A0, chosen for lower measured evaluation cost, not because it is universally superior. Diffusion remains a later replication family if a candidate warrants further investment.

### Data and replication

Three independently GENERATED expert cohorts, with disjoint generation random seeds and independently sampled initial states. Distinct IDs or subsets from the old pool do not suffice.

Candidate conditions: home, joint_x_m020, joint_x_p020, joint_y_m020, joint_y_p020. Use all four signed directions rather than only the observed worst one. Target-only behavior stays diagnostic for this first pilot.

For each cohort:
- Fixed candidate generation allowance:16 expert attempts per condition,80 total.
- Preserve every attempted trajectory, rejection and simulation/planning cost.
- Require at least8 qualifying distinct demonstrations per condition for the common candidate view. Take the first8 qualifying attempts in frozen order, never the best-looking trajectories.
- If a cell cannot supply8 within16 attempts, the cohort is infeasible under this protocol. Stop the pilot's data gate; do not silently refill, discard that cohort or substitute an easier seed. Report coverage/quality and revise the protocol BEFORE student training.
- Training set per method:24 demonstrations, exactly8 home and16 shifted.
- Independent validation demonstrations use disjoint seeds/content and the same fixed validation distribution for every arm. They are not drawn from the24 training examples; budget them separately before collection.
- Normalization uses each method's training data only. Record this as part of the method pipeline.

Three arms:
1. Spatially balanced:4 demonstrations from each of four shifted conditions.
2. Raw shifted-failure score: allocate16 shifted slots using development failure frequency.
3. Paired-risk score: allocate16 shifted slots using home-success/shift-failure information, with fallback/uncertainty behavior fixed after P0/P1.

All arms receive8 home demos and the same one-per-shift minimum and maximum8-per-shift capacity. Within-condition selection is deterministic under a frozen selection seed. Score-generating checkpoints are the two fixed N9 ACT checkpoints; aggregate their scores equally using a specified adapter, without selecting whichever teacher yields a preferred allocation. The existing single-checkpoint acquisition input requires an explicit aggregation extension.

If the two ACT teachers or repeat realizations yield unreliable ranks, choose a documented balanced fallback; do not force a new score because the project needs a named method. A noise-aware/shrunken score may be proposed only as a labelled development variant, with formula frozen before new student outcomes.

Train each arm on both optimizer seeds within every cohort:
3 cohorts x3 arms x2 optimizer seeds =18 trained models.
Same training recipe, batch size, steps, validation schedule and final-checkpoint evaluation across arms. Default development training length:5,000 updates, subject to a resource preflight based on existing ACT receipts. Do not select best checkpoints by test results.

The full80-attempt candidate-pool cost is attributed equally to each method when comparing this shared-pool selection study. Pool reuse is a paired experimental design convenience, not evidence that a deployable selector generated unchosen data for free. Active attempt-budget allocation is a possible later experiment.

### Evaluation

Home plus four trained joint20mm conditions,60 resets each:
18 x5 x60 =5,400 evaluation episodes.
Evaluation seeds must be unused for N9 and P0/P1 score selection and disjoint from demonstration/validation seeds. The executor must audit and reserve an actual window; this plan does not invent a certified-free range.

These are new initial-state generalization tests WITHIN trained displacement support. Do not call them unseen-position extrapolation. A later held-out-offset evaluation is required for that stronger claim.

Primary estimand: per-cohort paired-risk minus balanced mean success over the four shifted conditions, averaging optimizer seeds within cohort before cross-cohort summary.
Key comparator: paired-risk minus raw-failure selection.
Retention endpoint: same paired-risk minus balanced contrast on home.
Show all18 models, all cohort effects, valid sets and costs.

Development advancement rules (pragmatic compute-allocation rules, not significance or deployment standards):
- Mean shifted gain versus balanced >=5 percentage points.
- Positive shifted gain in at least two of three cohort means.
- Mean home loss no worse than5 percentage points.
- Paired-risk does not underperform raw-failure in the overall shifted mean.
Report uncertainty and the full results even if these pass. If raw-failure matches/exceeds paired-risk, the distinctive paired component lacks support; retain the simpler rule.
If the data do not meet these criteria, do not expand training or replace seeds automatically. Close the candidate or specify a separately justified revised hypothesis.

No formal method-efficacy declaration comes from three development cohorts. The5pp figures are explicit planning choices; they must not be retrofitted after results.

### Budget

Candidate attempts:240 across three cohorts, plus a separately frozen validation allowance.
Evaluation estimate:5,400 x6.31057 s =9.47 active hours.
Training: derive a conservative5000-update estimate from existing ACT training elapsed receipts; no guessed GPU hardware model.
Proposed overall pilot cap:40 active hours including expert generation, training, evaluation and bounded technical retries; maximum expert-generation share8 hours.
If the measured preflight estimate does not fit, revise the design before collecting data. Do not begin a knowingly incomplete18-model matrix or silently reduce replicas after seeing outcomes.

## 6. Stage P3 — Independent confirmation only after a useful candidate

Prepare a confirmation protocol after P2, before collecting confirmation outcomes.
- Compare one frozen candidate against the strongest relevant baseline selected on development data.
- Generate new independent expert cohorts, separate collection seeds and evaluation windows.
- Keep optimizer replication within cohort and analyze cohort-level differences; episodes are not data-cohort replications.
- Estimate variance from development with sensitivity to its small cohort count. Determine the required cohort count and precision for the prespecified effect, instead of automatically reusing3 cohorts or asserting arbitrary80% power.
- Freeze one primary shifted endpoint, home-retention criterion, multiplicity handling and finite cost cap.
- Add at least one genuinely held-out displacement set if claiming positional extrapolation; validate geometry before outcomes.
- If the required confirmation exceeds available resources, report a development result rather than weakly powered confirmation dressed as proof.
- Cross-policy or CubePlace replication is a separate scope. Existing CubePlace evidence has its own contract; this plan does not claim to have audited it.

## 7. Existing code and required changes

Reuse:
- research/generalization/acquisition.py: paired score and guarded quotas.
- contracts.py: identity, splits and cohort checks.
- adapters.py: attempted-data import and train-only normalization checks.
- analysis.py: within-cohort optimizer averages.
- cli.py: project containment and write-once outputs.

Required additions:
- Actual N9 transition import and rank-stability audit.
- Repeat-aware diagnostic run IDs and a bounded execution adapter.
- Raw shifted-failure selection baseline and two-teacher aggregation.
- Shared candidate-pool provenance and exact-size selection checks.
- End-to-end collection/train/eval coordinator for P2 with BAT controls/read-only TUI.
- Confirmation adapter only after its statistical design is approved; do not relabel development output.

Suggested files:
research/generalization/n9_diagnostics.py
research/generalization/repeatability.py
research/generalization/selection_pilot.py
configs/generalization/post_n9_repeatability_draft.json
configs/generalization/post_n9_selection_draft.json
tests/test_generalization_n9_diagnostics.py
tests/test_generalization_repeatability.py
tests/test_generalization_selection_pilot.py

Keep draft configs nonlaunchable until audits and resource checks pass. A planned filename is not proof of implemented capability.

## 8. Agent work packages

| ID | Owner | Dependency | Deliverable and acceptance |
|---|---|---|---|
| W0 | Analyst | N9 complete | P0 counts, transition ledger, rank stability, trace sample; source hashes and no outcome omissions |
| W1 | Runtime developer | W0 questions | Repeat-aware adapter, bounded budget, duplicate/seed tests, BAT/TUI integration |
| W2 | Operator | W1 + explicit diagnostic instruction |480-record P1 or an explicitly documented decision not to run; no formal N9 writes |
| W3 | Method designer | W0/P1 interpretation | Frozen score/control formulas, candidate-pool protocol, resource sheet and statistical endpoints |
| W4 | Data/runtime executor | W3 + explicit collection/training instruction | Three valid cohorts and complete18-model P2 matrix, or honest data/budget failure |
| W5 | Analyst/planner | W4 | Cohort-level decisions, negative cases, cost comparison, P3 proposal or candidate closure |
| W6 | Literature reviewer | Before novelty claims | Primary-source comparison against selection/active collection/equivariance methods; no invented novelty |

One owner per shared file. Preserve other Agents' work. GPU and rendering remain serial; independent CPU analysis can proceed concurrently.

## 9. Regression and scientific acceptance

Tests must cover:
- Duplicate/missing condition/reset/model detection and string-vs-boolean validity mistakes.
- Conditional losses with zero/few home successes; explicit fallback.
- Target-only exclusion intersections.
- Joint block resampling and correct optimizer-within-cohort averaging.
- All three quotas have equal total/home share and obey capacities.
- Data/validation/evaluation/cohort leakage and duplicate trajectory contents.
- Attempt-budget failure, no automatic refill and no selective cohort replacement.
- Repeat identity changes job keys without changing original N9 identities.
- Pause/resume preserves batch membership and completed bytes; CPU helpers do not block a GPU owner by name.
- Negative scientific outcomes do not trigger technical retries.

Scientific acceptance distinguishes evidence integrity, students learning, a method improving, and novelty. No PASS marker establishes all four.

## 10. Deliverables, publication and stopping

Immediate local deliverables are this plan and RESEARCH_FINDINGS.md.
P0 can form an L1 baseline technical report with real response/turnover figures. It is not a new validated-method paper by itself.
S1 remains complete; do not fold unconfirmed L1 claims into it.

Stop broad scanning now. Do not add more models,40mm grids, routing, distillation or a new architecture without a specific question that existing evidence cannot answer.

After P2, return an explicit advance/simplify/stop decision. If no useful improvement survives the controlled comparison, a well-documented negative result and a bounded pivot are valid outcomes.
