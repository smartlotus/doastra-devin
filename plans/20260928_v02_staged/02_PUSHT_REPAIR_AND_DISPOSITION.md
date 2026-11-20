# Stage02 — PushT Repair, Versioning and Run Disposition

TASK_ID:L1-A02-P. Dependency: accepted Stage01 findings.
Goal: repair confirmed defects and deliver a tested, explicitly versioned execution path; no automatic retraining.

## Mandatory working contract

Work only under C:/Users/28389/Desktop/doastraforgpt. Read AGENTS.md and the task-relevant project rules first. Do not access doastra; explicitly designated LeRobot dependencies are read-only.
Read 00_START_HERE.md together with this task. Inspect current file changes, run identities and processes before touching executable dependencies. Preserve other Agents' work and all historical runs, checkpoints, gates and reports.

This task sheet specifies work when assigned; its presence grants no new rollout, training, collection, pause/resume or publication authorization. Complete authorized development and CPU checks without ceremonial stops. Real execution uses the concrete instruction already applicable to its exact scope; never infer it from a PASS marker.
Do not stop another Agent's worker or clear a lock/STOP to make this task easier. If active code prevents editing, prepare an isolated project-local patch/new module and give the runtime owner a precise maintenance handoff.

All research artifacts and publication-facing text are English. User explanations may be Chinese.
Use existing state/control/identity infrastructure; do not introduce another coordinator state store.
Write dated or digest-bound new outputs, refuse accidental overwrite, record source hashes and distinguish observation from inference.
Default one owner per file. GPU/render jobs stay serial; unrelated CPU jobs may coexist.

## Inputs

Stage01 report/fixtures; original V1 freeze/config/receipts; existing V2 proposal and modules; current runtime ownership; r6 scientific design; user authorizations and actual cost ledger.

## Editable scope

Only confirmed affected project modules, with one owner:
src/spatial/student_train.py and student_data.py if needed;
research/generalization/visual_shift_training.py, visual_shift_pilot.py, visual_shift_analysis.py;
scripts/l1_visual_shift_eval*.py, operations/monitor wrappers and affected V2 adapters;
new tests and new protocol/receipt files.
LeRobot source and all historical run contents remain read-only.
If a module is in active use, prepare an isolated project-local revision and a maintenance handoff rather than hot editing it.

## Repair work packages

R1 Numerical path:
- Ensure the selected new contract applies pre exactly once after any training-only augmentation.
- Confirm control follows the same numerical path without augmentation.
- Preserve postprocessing consistent with learned target units.
- Keep augmentation off during validation/evaluation.
- Regression must fail on the old missing/double-transform behavior, not merely assert that a function name appears.

R2 Data-statistics scope:
- If the intended24-demo regime is retained, derive fitted state/action stats from those exact24 IDs and cache with an ID/content hash.
- Share the same stats across C/T; retain fixed image constants if that is the declared regime.
- Alternatively, a40-training-pool-stats setting is a NEW disclosed information contract. Do not quietly relabel it as24-only.
- No validation/test contribution; tests must reject membership drift and held-out IDs.
- Changing normalization changes learned model meaning. Do not rewrite old checkpoint processors to claim old weights were trained correctly.

R3 Runtime execution:
- Verify real GPU/process ownership without name-based blocking of arbitrary CPU Python processes.
- Never delete a lock on parse/permission ambiguity; establish PID/create-time/run ownership.
- Check existing gate verdict, exact task identity, expected episode count and evidence hashes before skip/count.
- A single global ledger includes training, prefixes, evaluation, retries and overhead once; per-cell caps do not replace it.
- Validate authorization action, protocol digest, run identity and budget. Boolean fields alone do not prove a matching instruction.
- Preserve BAT-only control/read-only monitor and duplicate-launch refusal.
- Fix execution-only issues using explicit amendments without changing scientific IDs silently.

R4 V1/V2 disposition:
- P-KEEP only if numerical/source/data contract is shown suitable for the original claim.
- If training contract failed, mark affected assets unusable for that efficacy claim in a NEW disposition report. Preserve all original weights/outcomes.
- Existing V2 changes checkpoint selection; do not adopt it automatically as the bug fix.
- Separate each proposed change: preprocessing repair, stats membership, checkpoint rule, seed/reset windows, budget.
- The minimum corrected comparison should retain the original final-step rule unless a separately reviewed scientific question justifies another rule.
- If a validation-based rule is approved, bind exact validation IDs, metric, candidate milestones, ties, possible step0 selection and its interpretation BEFORE new training.
- Do not claim V1 deterioration from5000 updates while preprocessing is an unresolved explanation.
- Audit actual V2 ranges rather than guessing from a reversed prose range.
- Old seen V1 evaluation windows become development evidence for revisions; no claim of blind new confirmation.

## Tests

Use Stage01 fixtures plus:
C/T unchanged fields and matching initial parameter/sample-index contracts;
augmentation RNG isolation and full-state checkpoint recovery;
correct5000-step schedule through a100-step timing prefix;
final-versus-best checkpoint selection explicit;
failed/corrupt/incomplete gate never skipped;
auth digest/action/cap mismatch refuses;
global budget accumulates once and blocks exhausted resumes;
unknown/live locks preserved;
unrelated CPU process allowed;
small isolated subprocess/state tests only, no real policy execution.

Run only affected regressions. Record skipped integration tests and why; do not call them passes.

## Deliverables

reports/l1_repair_<timestamp>/
PATCH_REVIEW.md
CPU_TEST_RESULTS.json
RUN_DISPOSITION.csv
SCIENTIFIC_CHANGE_MATRIX.csv
EXECUTION_AMENDMENT.md
NEXT_RUN_SPEC_DRAFT.json
READY_FOR_AUTHORIZED_EXECUTION.md

The ready report must contain exact implemented BAT/CLI commands, source hashes, known untested real paths and the chosen protocol identity. Do not invent a CLI that does not exist.
Follow the project's scoped code-commit/private-backup policy; do not include unrelated Agent edits or bulk checkpoints.

## Acceptance and stop

No unresolved numeric mismatch in the corrected path; every source change classified; old evidence intact; global control/identity tests pass.
If a scientific decision is still missing, finish all independent fixes and return that precise decision. Do not pick a favorable checkpoint rule.
Only accepted P-KEEP or an approved NEW corrected protocol can enter03. Neither this document nor CPU test success authorizes GPU work.
