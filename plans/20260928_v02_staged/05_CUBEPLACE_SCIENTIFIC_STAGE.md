# Stage05 — CubePlace Nominal Capability and Failure Study

TASK_ID:L1-C02. Dependency:Stage04 accepted technical revision and the task owner's current protocol.
Goal: answer one CubePlace-specific capability or intervention question without importing PushT assumptions.

## Mandatory working contract

Work only under C:/Users/28389/Desktop/doastraforgpt. Read AGENTS.md and the task-relevant project rules first. Do not access doastra; explicitly designated LeRobot dependencies are read-only.
Read 00_START_HERE.md together with this task. Inspect current file changes, run identities and processes before touching executable dependencies. Preserve other Agents' work and all historical runs, checkpoints, gates and reports.

This task sheet specifies work when assigned; its presence grants no new rollout, training, collection, pause/resume or publication authorization. Complete authorized development and CPU checks without ceremonial stops. Real execution uses the concrete instruction already applicable to its exact scope; never infer it from a PASS marker.
Do not stop another Agent's worker or clear a lock/STOP to make this task easier. If active code prevents editing, prepare an isolated project-local patch/new module and give the runtime owner a precise maintenance handoff.

All research artifacts and publication-facing text are English. User explanations may be Chinese.
Use existing state/control/identity infrastructure; do not introduce another coordinator state store.
Write dated or digest-bound new outputs, refuse accidental overwrite, record source hashes and distinguish observation from inference.
Default one owner per file. GPU/render jobs stay serial; unrelated CPU jobs may coexist.

## First deliverable: bind the task

TASK_CONTRACT.md must identify exact observation fields, action dimensions/units/decoder, horizon, task success tracker, phase events and episode termination.
Do not use PushT's2D action or15mm/5degree predicate.
Bind expert sources, dataset splits, normalization and data/optimizer/reset identities.
Reuse accepted historical adjudications and only recompute a disputed or reused claim.

## Offline work before a new study

- Reconcile complete-task success versus grasp/lift/transport/release phase labels.
- Separate released_off_target, never_grasped and other supported classes; unrecorded phases remain UNKNOWN.
- Include every candidate: not launched, technical exit, screened, trained, delivered, evaluated.
- A screened seed's final full-task performance is unknown, not zero and not a success.
- Report unconditional candidate yield separately from conditional success among delivered models.
- Distinguish multiple windows on one trajectory from independent model runs.
- Show expert/task feasibility separately from student ability.

Outputs:PHASE_FAILURES.csv, CANDIDATE_DENOMINATORS.csv, HOME_CAPABILITY_REPORT.md.

## Design only ONE next intervention, if justified

State the competition between explanations and why one intervention can discriminate it.
If corrected D1 is the chosen study, preserve its accepted target and candidate cap; don't substitute phase oversampling or a spatial matrix.
If a different intervention is proposed, create its own design and identity; don't call it a D1 repair.
Bind exact data amount/attempt allowance, seed policy, selection metric, evaluation endpoint, missingness and total time cap from task-specific evidence.

No generic high-home threshold is invented here. The necessary capability criterion depends on the intended claim and must be justified before outcomes.
At low capability, a response profile can still be measured, but cannot automatically establish a reliable deployment boundary.

## Implementation and verification

Modify only the selected task-specific components under extensions/manipulation_lab.
Tests must cover all phase transitions, raw success predicate, timing/event boundaries, incomplete traces, selected-candidate denominators, data leakage and deterministic selection ties.
Use existing BAT/read-only monitor, resource lock and checkpoint controls.
Provide executable exact commands after testing; don't copy commands from PushT.

## Formal execution boundary

No GPU experiment until the task-specific design, budget and instruction are bound.
Run the fixed candidate/seed set once with recorded bounded technical retries; no favorable seed replacement or cap increase.
Raw failures, exclusions and time remain visible.

## Scientific decision and handoff

Produce one accepted task verdict with uncertainty and costs.
A nominal capability result does not establish spatial generalization.
A phase proxy result does not establish full-task success.
A negative confirmation does not justify changing denominator/threshold.
If a meaningful question remains, enter06 for THIS task; otherwise close/report in07.
CubePlace can proceed independently of PushT scheduling except shared GPU/render resources. No automatic cross-task claim.
