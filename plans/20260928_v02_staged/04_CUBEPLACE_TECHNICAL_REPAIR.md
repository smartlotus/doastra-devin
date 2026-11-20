# Stage04 — CubePlace D1 Technical Adjudication and Repair

TASK_ID:L1-A00-C/C01. Owner:the CubePlace executor, distinct from the PushT repair owner.
Goal: distinguish actual launch/diagnostic failures from scientific failure, then make the precise D1 execution path testable.

## Mandatory working contract

Work only under C:/Users/28389/Desktop/doastraforgpt. Read AGENTS.md and the task-relevant project rules first. Do not access doastra; explicitly designated LeRobot dependencies are read-only.
Read 00_START_HERE.md together with this task. Inspect current file changes, run identities and processes before touching executable dependencies. Preserve other Agents' work and all historical runs, checkpoints, gates and reports.

This task sheet specifies work when assigned; its presence grants no new rollout, training, collection, pause/resume or publication authorization. Complete authorized development and CPU checks without ceremonial stops. Real execution uses the concrete instruction already applicable to its exact scope; never infer it from a PASS marker.
Do not stop another Agent's worker or clear a lock/STOP to make this task easier. If active code prevents editing, prepare an isolated project-local patch/new module and give the runtime owner a precise maintenance handoff.

All research artifacts and publication-facing text are English. User explanations may be Chinese.
Use existing state/control/identity infrastructure; do not introduce another coordinator state store.
Write dated or digest-bound new outputs, refuse accidental overwrite, record source hashes and distinguish observation from inference.
Default one owner per file. GPU/render jobs stay serial; unrelated CPU jobs may coexist.

## Scope and snapshot

Project-relative task root:extensions/manipulation_lab.
Read its current plans/LATEST.md and task rules before assuming the master's snapshot remains current.
Master inputs:
plans/20260928_d1_deepline/D1_PREREGISTRATION.md;
scripts/run_d1_deepline_arm_20260928.py;
reports/d1_deepline_20260928/d1_pool1/DECISION_LOG.json;
actual configs, train/eval/diagnostic entrypoints and task success tracker.
Resolve these relative to the CubePlace task root and record exact existing paths.
Do not reopen H8 or C7 verdicts without a specific contradictory original record.

If a D1 worker is now active, read only its state and immutable files; do not replace live source or send a task-wide STOP.

## C01a — Establish the actual incident

1. Enumerate the registered candidate set, attempts, exact commands, return codes and resulting directories.
2. Determine for EACH attempt whether failure occurred before data loading, before optimizer updates, during training, during diagnostics or during evaluation.
3. Verify the reported d1_d1_pool1 filename construction against actual filenames. A single wrong path does not prove all later attempts failed the same way.
4. Trace diagnostic output path and reader path, including pool/run subdirectories.
5. Audit task success definition and required episode count; dx/loss proxies are not full-task success.
6. Locate the referenced D1_SPEC_FROZEN.md using bounded task-local lookup. If missing, record absence; do not manufacture an old freeze.
7. Reconcile preregistration prose, tables and code for the two validation windows and boundary branches. Two windows from one learning trajectory are not independent learning replications.
8. Compare source hashes and logs with any newer revision already implemented by another Agent.

Outputs:D1_TECHNICAL_ADJUDICATION.md, ATTEMPT_LEDGER.csv, SOURCE_ALIGNMENT.csv, CONTRACT_CONFLICTS.json.
Zero delivered models due to configuration loading failure is not six trained-policy failures.

## C01b — Minimal repair under a new implementation identity

Allowed after C01a:
- deterministic exact config resolution with static existence/schema validation before reserving a candidate attempt;
- correct diagnostic command/module invocation and write/read paths;
- explicit subprocess return-code propagation;
- complete expected episode keys/counts, verdict and identity checks before success;
- PID/create-time/run-bound ownership; malformed/unknown locks refuse safely;
- reviewed scientific predicate held unchanged.

Create new driver/config/version where needed; do not mutate frozen historical driver evidence.
If original scientific branches conflict, return the conflicting alternatives to the planner. Do not resolve ambiguity by choosing the easier success condition.
New authorization must identify whether any restarted pool is a technical replacement or a new scientific experiment and how the failed attempts/cost are counted.
No automatic pool2 or replacement-candidate launch.

## CPU tests

Each registered config path resolves exactly once; repeated prefix cannot arise.
Spaces/Unicode paths and task-root resolution tested.
Diagnostic outputs from wrong pool/run cannot satisfy gate.
Nonzero return, missing/corrupt episode and wrong identity cannot yield COMPLETE.
Boundary values of every scientific gate tested against the accepted spec.
Unknown/live/reused PID lock cannot be deleted.
Mock subprocess does not initialize GPU; control tests use isolated roots.

## Delivery and handoff

D1_PATCH_TESTS.json
D1_REVISION_PROPOSAL.md
EXACT_COMMANDS.md
AUTHORIZATION_REQUIREMENTS.json
Only completed current evidence is marked verified. Old positive H8 claims remain withdrawn.
Proceed to05 only after technical disposition and any scientific ambiguity are resolved. Formal D1 work still needs applicable user instruction.
