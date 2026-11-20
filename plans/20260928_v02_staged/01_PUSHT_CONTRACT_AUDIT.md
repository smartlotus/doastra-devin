# Stage01 — PushT Contract Audit

TASK_ID:L1-A00-P. Goal: establish exactly what entered training, validation and deployment, and which existing assets are affected.
Not a new literature review, simulator test or source-code repair.

## Mandatory working contract

Work only under C:/Users/28389/Desktop/doastraforgpt. Read AGENTS.md and the task-relevant project rules first. Do not access doastra; explicitly designated LeRobot dependencies are read-only.
Read 00_START_HERE.md together with this task. Inspect current file changes, run identities and processes before touching executable dependencies. Preserve other Agents' work and all historical runs, checkpoints, gates and reports.

This task sheet specifies work when assigned; its presence grants no new rollout, training, collection, pause/resume or publication authorization. Complete authorized development and CPU checks without ceremonial stops. Real execution uses the concrete instruction already applicable to its exact scope; never infer it from a PASS marker.
Do not stop another Agent's worker or clear a lock/STOP to make this task easier. If active code prevents editing, prepare an isolated project-local patch/new module and give the runtime owner a precise maintenance handoff.

All research artifacts and publication-facing text are English. User explanations may be Chinese.
Use existing state/control/identity infrastructure; do not introduce another coordinator state store.
Write dated or digest-bound new outputs, refuse accidental overwrite, record source hashes and distinguish observation from inference.
Default one owner per file. GPU/render jobs stay serial; unrelated CPU jobs may coexist.

## Inputs to bind

- runs/l1_visual_shift_bba838ac665e/: six train_* directories, manifests, terminal/checkpoint receipts, currently present eval_* cells.
- src/spatial/student_data.py: CachedDataset.batch and bundle-statistics construction.
- src/spatial/student_train.py: make_student, update, validation_l1, save/load_checkpoint, train.
- research/generalization/visual_shift_training.py and visual_shift_pilot.py.
- scripts/l1_visual_shift_eval.py and l1_visual_shift_eval_all.py.
- Actual installed ACT forward/predict_action_chunk and processor implementation from the designated read-only environment.
- Configs/authorization/binding/forecast under reports/l1_visual_shift and configs/generalization.
- Existing V2 design/config/train/eval/analysis modules: inspect without accepting their scientific revisions.
- r6 and plans/20260928_visual_shift/LOCAL_RESEARCH_PLAN.md.

## Allowed output/code scope

Create an isolated CPU audit harness under research/audits/visual_shift_contract_<date>/ and new reports/l1_contract_audit_<timestamp>/.
Do not edit live training, policy, evaluator, run state, checkpoints or original reports. No GPU device initialization, model forward, rollout, STOP write or lock deletion.
Read small processor safetensors on CPU if necessary; do not load multi-GB policy weights merely to inspect normalization.

## Steps

1. Snapshot git HEAD, relevant working-tree diffs and file hashes; list exact run and PID/create-time ownership from existing state plus OS evidence. Record timestamp. A stale top-level FAILED record must not hide active evaluation.
2. Build SOURCE_ALIGNMENT.csv for all six models: actual trainer/loader/config hashes, receipt step, final step005000 path, validation-best pointer, source availability, hash match status. Rehash model bytes only when necessary to establish integrity and no applicable receipt/cache exists.
3. Trace the actual batch: cached arrays -> CachedDataset -> optional augmentation -> preprocessor -> ACT forward/loss; then validation and deployment including action postprocessor.
4. Create a deterministic CPU fixture from one fixed small selection of the first sorted permitted training ID. No policy call. Record shape/dtype/unit/min/max and element examples for images, state, action and mask at each transform boundary.
5. Compare real normalization math against processor state. Preserve /255 conversion versus mean/std normalization as distinct operations. Check image, state AND action targets.
6. Establish whether any downstream model wrapper performs equivalent normalization. Read actual installed source and bind its hash; do not rely on mutable online LeRobot code.
7. Check deployment output decoding: if training learned raw physical action targets but deployment unnormalizes predictions as standardized targets, quantify the transformation on a CPU toy vector. This diagnoses an interface, not policy performance.
8. Determine stats-fitting IDs: source bundle train_ids, all24 selected IDs, validation/evaluation overlap, field-specific fixed image constants versus fitted state/action statistics. Recompute relevant small vector statistics for24 and40 where needed. Classify extra training-pool information separately from test leakage.
9. Check V2 reuse of the trainer and its checkpoint-selection claims. Do not infer that low V1 success proves final-step degradation while contract correctness is unresolved.
10. Verify declared authorization/action/digest/budget binding and global used-time accounting by code reading. Do not execute or test real control commands.
11. Reuse prior N9/P0 audit facts unless a specific version/dependency relation makes them suspect. Do not retroactively invalidate every earlier result because today's trainer is wrong.

## Assertions to decide

A: training receives exactly one correct preprocessing pass after augmentation.
B: validation/deployment use a numerically compatible input/action contract.
C: six V1 models were actually trained with the implicated source.
D: fitted statistics come only from the declared allowed training IDs.
E: final checkpoints are distinct from validation-best pointers and correctly identified.
F: V2 resolves, inherits or changes each issue.
G: auth/global budget/record gate controls are implemented as claimed.

Each assertion: PROVEN / DISPROVEN / UNRESOLVED, with paths/functions, fixture result and scope.
Distinguish suspected impact from a directly demonstrated numeric mismatch.

## Tests and acceptance

CPU fixture tests: identity normalization, known mean/std result, action normalize/unnormalize round trip, mask unchanged, augmentation before normalization, no missing/duplicate transform.
Capture exact commands and result files; a numerical harness must not import a launcher through side effects.
Acceptance requires a per-model disposition recommendation and evidence, not merely a prose warning.

Outputs:
CONTRACT_AUDIT.md
NUMERICAL_PATHS.json
SOURCE_ALIGNMENT.csv
STATS_MEMBERSHIP.csv
BLOCKERS.json
SNAPSHOT.json
CPU_TEST_RESULTS.json
INPUT_HASHES.json

## End condition and next step

Initial budget4 active CPU-analysis hours. If evidence remains inaccessible, name the precise missing source/receipt and stop; do not fill it with inference.
Recommend P-KEEP, P-RETIRE or UNRESOLVED for each affected scope. The planning review decides the final disposition before02.
If active evaluation is wasting resources under a confirmed defective contract, immediately report the exact run and pause recommendation to its owner. This task does not independently send STOP or kill a process.
