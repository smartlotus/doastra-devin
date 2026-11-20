# V0.2 Stage-by-Stage Execution Package

> CURRENT ROUTING,2026-09-29 evening: the readiness assignments below are historical. V3 real execution is complete, with shifted gain below its frozen investment screen. CubePlace pool2 missed its gate and pool1 retains technical incompleteness. Assign [PushT closure](../20260929_post_v3_d1/PUSHT_NEXT_TASK.md) or [CubePlace closure](../20260929_post_v3_d1/CUBEPLACE_NEXT_TASK.md). Use [the updated Stage06 decision task](../20260929_post_v3_d1/STAGE06_DECISION_TASK.md) only after the relevant closure. See [results and stage map](../20260929_post_v3_d1/RESULTS_AND_NEXT_PLAN.md). Do not restart01–05 or automatically launch06.

> Current update: Stage02 and Stage04 deliverables exist. Use03_CURRENT_ASSIGNMENT_V3.md for PushT and05_CURRENT_ASSIGNMENT_D1_R2.md for CubePlace. Their concrete readiness gaps override older first-assignment text below. No automatic GPU execution follows from stage completion.

Date: 2026-09-28.
Source: webhelp/L1_MASTER_PLAN_20260928_V0.2_INTEGRATED_COMPLETE.md.
Source SHA256:4278809d3dff0e3032b34cb8e60d1ec1b1468923fe903c90ff95f454ddd05a79.
Status: planning package, not a launch authorization.

## How to use this package

Assign ONE numbered task at a time to its owner. Give that Agent this file plus the chosen task file. Do not ask one Agent to execute all downstream stages automatically.
Stage01 is complete (reports/l1_contract_audit_20260928T1947Z). Current assignment:02_CURRENT_ASSIGNMENT_AFTER_AUDIT.md together with02_PUSHT_REPAIR_AND_DISPOSITION.md. Preserve the original Stage01 sheet as provenance.
CubePlace's existing owner can separately receive04_CUBEPLACE_TECHNICAL_REPAIR.md; its CPU work does not wait for PushT's scientific result.

These files operationalize V0.2 rather than replacing historical evidence. The master plan remains the scientific reference. This package adds a narrow local scope, explicit file ownership and executable acceptance criteria.
A future task marked conditional is not currently runnable merely because its code exists.

## Current facts and fresh-state requirement

The preceding read-only review found:
- Six V1 training terminals record5000 updates; all six manifests' trainer hashes matched a source whose update path did not call pre, while validation did.
- The source loader returned /255 images and unnormalized joint/action arrays. The inspected ACTPolicy.forward did not replace the external normalizer.
- The V1 bundle contains40 train IDs; individual V1 jobs list24. Statistics scope must be resolved, not assumed.
- Actual evaluation cells/processes existed after the master's snapshot; a top-level FAILED status alone cannot identify what is now running.
- Existing V2 files include research/generalization/visual_shift_v2.py, scripts/l1_visual_shift_v2_train.py, evaluation/analysis adapters, configs/generalization/l1_visual_shift_v2.json and docs/L1_VISUAL_SHIFT_V2_DESIGN.md.
- The V2 proposal changes checkpoint selection based on development outcomes. It imports the shared trainer; its existence is not proof that numerical-contract defects are repaired.
- Its documentation includes a suspicious reversed reset-range string150300–150299. Compare actual config and jobs; do not silently invent a corrected range or declare execution from a prose typo.

Re-read these facts at takeover. Existing V2 implementation must be inspected and reused only where it passes the relevant contract. Never recreate it blindly, mark it accepted from its title, or replace a live run's identities.

## Stage map

| File | Master task mapping | Purpose | Starts when |
|---|---|---|---|
|01_PUSHT_CONTRACT_AUDIT.md|A00 PushT + scoped A01|Numerical contract, source/data lineage and per-run disposition evidence|Now: read-only/CPU|
|02_PUSHT_REPAIR_AND_DISPOSITION.md|A02|Confirmed defect repairs, tests, V1/V2 policy and ready-to-run entrypoints|01 evidence|
|03_PUSHT_EXECUTION_AND_ANALYSIS.md|P01/P02|Authorized remaining work or separately approved replacement pilot; immutable result|02 accepted + applicable launch|
|04_CUBEPLACE_TECHNICAL_REPAIR.md|A00 CubePlace/C01|D1 path/diagnostic/lock correctness without revising scientific endpoint|Separate owner; snapshot first|
|05_CUBEPLACE_SCIENTIFIC_STAGE.md|C02 + scoped A01|Task-specific nominal capability/failure analysis and one scoped study|04 disposition|
|06_NEXT_HYPOTHESIS_AND_CONFIRMATION.md|LIT01/M01/I01/I02|At most one justified next hypothesis and independently designed confirmation|Credible development result|
|07_PUBLICATION_AND_EVIDENCE.md|A01 claim ledger/W01|L1 evidence-appropriate English output; S1 remains separate|Any accepted terminal result|

## Routing rules

01 findings ->02 produces P-KEEP, P-RETIRE or UNRESOLVED for each affected scope.
P-KEEP permits only a proposal to finish the original remaining protocol.
P-RETIRE means old outcomes remain engineering/historical evidence, not valid results for the original efficacy claim. Repairing the code does not retroactively repair weights.
A corrected retraining programme needs a new protocol/run identity; preserve all comparators and prior seen-data disclosures. Do not mix corrected T with old C.
V2 checkpoint selection is a scientific change, separately reviewed from an execution-only repair.

03/05 complete -> either close/report, or enter06 with a specific new question.
06 is optional. Standard augmentation does not need an additional originality gate just to complete its already-justified empirical pilot.
Existing N9/P0 verifications are reused while source identity remains applicable. No blanket replay or full re-audit of unrelated history.

## Common receipt and handoff

Each stage returns:
TASK_ID, source/input hashes, snapshot time, changed files, tests actually executed, evidence paths, unresolved blockers, execution status and the exact next allowed action.
Use claim statuses PROVEN / DISPROVEN / UNRESOLVED for audited propositions; these are not overall method-effectiveness verdicts.
Use existing task records. The planned documents are not a second runtime state machine.

### Copy-paste assignment

Read AGENTS.md and plans/20260928_v02_staged/00_START_HERE.md. Execute only the task sheet I name next. Preserve active processes and unrelated files. Complete its authorized development/CPU checks and return its required evidence. Do not automatically advance into another stage, launch GPU work or alter scientific scope. If implementation already exists, inspect and close only the remaining gaps.

For the next PushT executor, the task sheets are02_CURRENT_ASSIGNMENT_AFTER_AUDIT.md and02_PUSHT_REPAIR_AND_DISPOSITION.md. Do not repeat the completed audit without changed evidence.
