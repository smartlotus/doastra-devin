# CubePlace Assignment: D1 Accounting and Nominal-Failure Diagnosis

Task ID: L1-CUBEPLACE-D1-CLOSE. Scope: complete Stage05 interpretation, with narrowly scoped Stage04 receipt reconciliation. Read [the decision review](RESULTS_AND_NEXT_PLAN.md), project rules and the original D1 preregistration.

## Boundaries

Use existing files under `extensions/manipulation_lab`. Write new offline outputs only. Do not launch pool3, r2, a new spatial scan, partial-policy recovery, training or rollout. Do not alter immutable logs to make historical outcomes look complete. Preserve the user controls, active processes and all partial checkpoints. Existing driver completion is not evidence that every candidate completed scientifically.

## Execute in order

1. Build one candidate ledger for all12 frozen seeds:881001/11/21/31/41/51 and882001/11/21/31/41/51 (use the full six-digit identifiers from the actual manifests). Include screen windows, scientific disposition, technical errors, latest checkpoint step, final training receipt, home episodes, diagnostic receipt identity, source/revision and cost.
2. Reconcile each field from original artifacts. Distinguish SCIENTIFICALLY_SCREENED_OUT, DELIVERED, TECHNICALLY_INTERRUPTED and UNRESOLVED. Do not use a stale PAUSED report to discard a later checkpoint or treat a screen-accepted interrupted policy as a scientific failure. Resolve the pool1 dx-log discrepancy using the actual diagnostic artifacts.
3. Recompute the primary pool endpoint: number of delivered policies with at least one home success / number of delivered policies, subject to the frozen completeness rules. Report delivery counts and technical missingness separately. Pool2 currently has1/3 and fails2/3; pool1 currently has0/2 among delivered policies but remains technically incomplete. Do not convert this into a fully executed pool1 negative result.
4. Report both-pools confirmation as not established. If pool2 remains admissible, its failed gate prevents the conjunction. Explain why completing pool1 cannot turn that existing conjunction into a pass. Do not automatically spend GPU time just to fill the table.
5. Analyze all20 existing home episodes from the five delivered policies, including the single success. Reuse existing trace schema and phase diagnostics. Before inspecting detailed failures, write a deterministic coding specification for approach/contact, grasp, lift, transport and placement only where recorded fields support those distinctions. Define first failure, competing labels and UNKNOWN. Do not infer unrecorded contact or causality from a label. Keep missing traces explicit; no cherry-picked successful videos.
6. Cross-tab failure stage with screen values and dx metrics descriptively. The observations can show that proxy passage is insufficient; they cannot establish a universal predictor or refit an unbiased threshold on these same endpoints. Retain the previous threshold-calibration history and reused reset disclosure.
7. Identify at most one decision-relevant bottleneck, or conclude that available traces do not distinguish explanations. Provide two competing explanations and the minimum new measurement/intervention needed to separate them. A proposal is not authorization to run it.

## Deliverables

Write `extensions/manipulation_lab/reports/d1_closure_20260929/` (version if already present):

- `SOURCE_MANIFEST.json`, `CANDIDATE_LEDGER.csv`, `DISCREPANCIES.md`.
- `POOL_VERDICTS.json`, preserving technical versus scientific status.
- `FAILURE_CODING_SPEC.md`, `EPISODE_FAILURES.csv`, `FAILURE_ANALYSIS.md`.
- `DECISION.md`: bounded conclusions, whether extra pool1 execution has separate value, and one recommended next route.
- `HANDOFF.md`: actual checks, evidence paths, implementation changes if any and no-launch status.

Use exact source hashes and record the review time. Repeated pool_start events are history, not additional independent candidates. The same demonstration dataset and reused development resets must remain disclosed.

## Acceptance and stop

All12 candidates and all20 delivered-policy home episodes are accounted for or explicitly missing. Pool2 totals reproduce1/12 episode successes and1/3 home-positive delivered policies. All technical attrition is visible. No statement asserts reliable nominal competence or independent-data confirmation.

Default next route is Stage06 mechanism design only if the offline diagnosis provides a testable distinction; otherwise close D1 with an explicit information gap. Do not run spatial-generalization experiments on the assumption that reliable nominal capability has already been demonstrated. Do not keep repairing unrelated runtime features in this assignment.
