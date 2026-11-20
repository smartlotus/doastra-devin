# After03/05 — Planning Decisions and the Next Real Execution

Date:2026-09-28,23:06 China snapshot.
Readiness sources:
reports/l1_visual_shift_v3_readiness_20260928T142507Z/READINESS.md
extensions/manipulation_lab/reports/d1_r2_protocol_closure_20260928/R2_READINESS.md

## 1. Completion means preparation, not scientific outcomes

PushT03 Step1 CPU closure is complete. V3 has a freeze and prepared manifests, no trained/evaluated results established by this receipt.
CubePlace05 protocol/tooling closure is complete. D1 r2 has not executed; reported old attempts produced no trained policies at the closure snapshot.
Do not advance to Stage06 efficacy/confirmation merely because numbered task sheets are completed.

At23:06 old V1 evaluator and old D1 pool1 driver still existed. Re-read ownership before any new launch. This document does not pause or terminate them.

## 2. PushT source preservation decision

The readiness report found raw hashes sensitive to LF/CRLF and mixed line endings.
Choose the smallest non-disruptive correction: preserve exact working-tree bytes for every source bound into V3 in a new write-once source archive, with raw SHA256, project-relative paths and dependency/version inventory.
Verify that an isolated byte-preserving extraction reproduces every recorded raw hash. Include untracked bound files and the config/bundle identity.
Do not replace actual-runtime identity with HEAD blob identity: HEAD can omit working-tree changes and need not contain the executed bytes.
Do not normalize the whole repository or rewrite existing freezes merely to improve portability.
Record optional Git blob/canonical-text hashes as secondary metadata only.

Create SOURCE_SNAPSHOT_MANIFEST.json and SOURCE_SNAPSHOT_VERIFICATION.json in the new readiness supplement.
An archive does not itself prove the scientific algorithm correct, but it preserves exactly which source was executed and avoids losing future provenance.
If this can be completed without modifying bound runtime source, retain digest554a84961a4d. If runtime changes become necessary, use an explicit new identity and invalidate stale authorizations rather than patching the old freeze.

## 3. PushT next execution step

After byte snapshot verification and release of actual GPU ownership:
propose/execute only the first registered C/T100-update timing prefixes under an applicable explicit instruction.
Entry now exists: Prefix_L1_VisualShift_V3.bat.
Keep5000-update schedule from step0. Prefix counts inside the existing24h cap and restores full training/augmentation RNG state.
Measure the corrected real ACT path; test finite values, expected tensor shapes, pause/checkpoint/resume and C/T initialization/sample identity.
No efficacy decision or hyperparameter selection from these prefixes.

Full pilot remains conditional on accepted prefix evidence, measured forecast fitting cap and applicable full_pilot authorization. Do not infer full launch from timing_prefix authorization.
Use03_CURRENT_ASSIGNMENT_V3.md for all unchanged scientific rules.
No new widespread audit, old N9 rerun or V2 validation-best substitution.

## 4. CubePlace planner decisions — close the proposed wording before execution

CC-02: accept correlated-window wording. Two windows of one trajectory are not independent training runs.
Pools1/2 are disjoint optimizer-seed groups on ONE dataset, not independent acquisition cohorts.
Their home profile880300–880303 is reused development evaluation, not blind independent confirmation.

CC-03: accept the proposed validity prerequisite. Every registered candidate must have a completed scientific disposition; unresolved technical attrition makes the pool scientifically undetermined.
Keep delivered-only home arithmetic and candidate_yield separate. Zero delivered models produces no percentage or positive verdict.
One delivered success can satisfy the old arithmetic, but cannot demonstrate reliable population capability; show denominator and uncertainty explicitly.

CC-04: the original D1_PREREGISTRATION.md Section3 explicitly labels dx/lifted as 'non-gate'. Therefore DO NOT add a new requirement that every dx diagnostic PASS for the home-based primary gate.
Require diagnostics to be complete, identity-correct and interpretable because they are promised outputs. A verified diagnostic FAIL is a valid result and is reported separately; pending/unverified diagnostics block the final complete-report declaration.
Separate fields: home_gate_arithmetic, candidate_accounting_complete, diagnostics_complete, overall_report_valid, dx/lifted descriptive outcomes.
Even both seed groups passing the arithmetic is only the registered limited seed-group screen; it does not independently prove probability>=2/3 or a general success-profile mechanism.

Do not retain the old overclaims 'method ceiling confirmed' after two negative pools. A failed screen can be negative/inconclusive under its specified scope, not proof of an entire method-family ceiling.
Do not automatically launch a third pool after mixed results. Any new pool requires a fresh justified and authorized design.

Encode these decisions in a NEW adopted r2 protocol addendum and focused tests, preserving the old preregistration byte-for-byte. These are planning decisions; GPU authorization remains separate.

## 5. CubePlace next execution step

Before proposing pool1 r2:
- Re-read whether old r1 has now trained/evaluated any candidate. If so, revise the technical-replacement mapping from actual new evidence.
- Old r1 owner must release the pool and resources; no duplicate pool driver.
- Ensure r2 static configs, manifest paths and diagnostic readers pass the completed tests.
- Fix/avoid self-blocking resource checks based on an interpreter path containing 'train'. An idle control process is not GPU ownership. Use actual ownership and resource facts; do not weaken exclusive GPU/render checks.
- Bind finite resource-wait and compute budgets, distinguish waiting wall time from active compute, and preserve the19 old technical attempts as historical costs.
- Validate updated primary-versus-diagnostic logic on fixtures; no threshold change.

Then propose Launch_D1_Pool1_R2.bat for the exact new execution revision under a scoped instruction.
No pool2 automatic launch. Do not re-open PushT or change its scheduling.
r2 status is CPU-tested until real execution produces evidence.

## 6. Owner assignments and deliverables

PushT executor: source archive+verification, fresh ownership snapshot, exact prefix command, then PREFIX_ACCEPTANCE.json only when authorized.
CubePlace executor: adopted protocol addendum, focused verdict tests, source/identity and self-resource-check evidence, exact pool1 budget/command.
Both return a short READY / BLOCKED list with evidence; neither starts another audit stage by default.

Once a corrected pilot or seed group produces outcomes, return to the planner to apply its frozen analysis. Stage06 is a conditional future decision, not the next numbered action now.
All writes stay in doastraforgpt; doastra is prohibited; designated dependencies are read-only.
