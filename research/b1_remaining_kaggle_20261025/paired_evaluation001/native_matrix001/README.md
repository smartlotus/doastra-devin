# B1 native matrix adapter — implementation, not admission

## Bounded evaluation job integration (2026-10-27)

`evaluation_job.run_job(job, registration, directory, hooks)` now connects the
remaining five offline16 diagnostics to development evaluation in one reserved
job. `diagnostic_worker` is its supervised CUDA child, not a separate provider
job. It verifies the real deployment, original model/checkpoint, teacher arrays,
source hashes and whole-job provider reservation before loading FreshStudent.
Historical dose30_seed886101 is verified and reused without queries. Each new
model reserves exactly16 attempted queries, all five total80; an interrupted
frame retains STARTED, and no existing job/child is automatically replayed.

The root freezes `doastra.b1.bounded_evaluation_job.v1`: `matrix_blueprint` is a
complete validated matrix with only the historical `offline16` reference;
`historical_reference`, `phase: development`, `diagnostics` maps the other five
model IDs to explicit `inference_seed`, `max_attempted_queries:16` and positive
`reserved_seconds`; `budget` has `max_attempted_queries:80`, finite
`max_job_seconds` and `closeout_seconds`. The whole bound must cover all five
diagnostics plus the matrix's original prospective native allocation and
closeout. `diagnostic_worker_sha256`, `diagnostic_source_sha256` and canonical
`job_id` bind actual source and inputs. No defaults choose scientific seeds or
increase any old budget. Only offline output references and enclosing digest are
added after all six verified references exist; matrix seeds/cases/FAIL/UNKNOWN,
model identities, source, budgets and analysis are unchanged.

Production hooks are now concrete in `production_hooks.py`: reserve/persist/read
back the job and actual JOB_PROVIDER_RECEIPT through original B1 T1 Objects; stage
inputs; supervise exact child PID+creation time under STOP/deadline; archive all
34 diagnostic records and provide original full-byte provider receipt; supply
native phase hooks using the same STOP/deadline; persist the entire job on every
exit. The CLI requires a real frozen job/staging mapping, existing assigned VM,
complete deployment and B1 exchange/access configuration. It neither allocates
a VM nor creates those missing inputs. New diagnostic archives use `offline_prefix/` and `ARCHIVE_MEMBER`, not a
summary-only receipt. Hook CPU fixtures are explicitly not provider evidence.

STOP is checked between frames and phases; the concrete Linux supervisor uses
a dedicated single-thread subreaper and original kernel identities before signaling owned descendants, including separate sessions.
Linux termination including setsid descendants is verified by five real WSL CPU cases; actual provider persistence and release remain unverified. A job that
returns does not imply the whole360-cell matrix completed. An existing
JOB_STARTED always requires root reconciliation rather than automatic resume;
durable outputs remain reusable for a separately reconciled successor. Detailed
CPU/real-input evidence is in `execution_wrapper002` reports.

This new source tree parameterizes the original B1 single-case worker without modifying it. It represents all 360 registered cells (3 optimizer seeds × 2 doses × 60 roots), retains development/confirmation labels, and permanently excludes dose30_seed886101/root941001 from new execution. Other retained exposures are represented explicitly and never replayed. Unknown attempts do not receive a false success label.

## Executable modules

- `worker.py`: `python -m research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.worker --base EXACT_CASE_BASE`. Actual FreshStudent CUDA load, original fixed teacher-frame forward and OSMesa qualification, root reset, up to 240 controls, per-frame prefix, complete trace, independent audit and commit. The complete action-loop AST matches the original worker.
- `native_audit.py`: original array/call audit, generalized only for case model/root/phase identity. Retains exact counter equations, clip/queue/memory/target semantics and SuccessTracker reconstruction.
- `model_diagnostics.py`: original offline16 diagnostic callable generalized to six model identities. `diagnose(inputs, original_contract, destination, student, model_sha256=..., stats_sha256=..., boundary=...)` performs exactly 16 forwards and no native scene. It requires the unchanged teacher-contract hash. This is a prospective scheduling change: run once per model and persist its full records instead of rerunning 16 teacher queries for every evaluation root. No original qualification is claimed to have occurred here. Existing source-bound results may be admitted by the root; the remaining five diagnostics run only inside the same finite evaluation job, with explicit accounting. Native root worker checks exact result/row bytes and a root-bound provider receipt. One known-training-frame forward remains per native case and its original +1 accounting remains unchanged.
- `prepare_case.py`: stages small binding files after root admission, verifies complete inference assets using FreshStudent's original package verifier and exact original recovery checkpoint/source binding. It never launches or overwrites an existing preparation. The root must stage `deployment`, `first_inference`, `offline_inputs`, `model_offline16` and confirmation seal before execution.
- `execution.py`: `run_phase(contract, registration, shared_run_directory, phase, hooks)` executes pending cases through the original lifecycle's concrete root-supplied hooks. Shared directory preserves aggregate reservations across separately invoked phases. Exclusive STARTED prevents replay; provider reservation must precede supervised child execution; full persistence must precede successor execution; first technical failure stops and remains blocking on reentry. Successful case completion is not a policy success: VALID/false is retained and the matrix continues.

## Current production inputs still required

The concrete production CLI now implements preparation, reservation, supervised execution and full persistence through the original B1 runtime/Drive Store. Root must still supply a complete prospective deployment, current exposure reconciliation, finite job and actual endpoint/access configuration; the matrix is not ready to launch until these real inputs exist. `build_inputs.py deployment` constructs the prospective manifest from original data, original source index and current frozen execution code; `build_inputs.py job` derives all six model bindings and360 cells from real records plus explicit exposure/seed/budget decisions. No fixture supplies these decisions. The caller retains existing resource ownership, STOP, provider lifecycle and reconciliation. DURABLE remains a local post-persistence marker, never a substitute for the actual provider receipt. Interrupted persistence blocks automatic reentry.

The new matrix contract must have schema `doastra.b1.native_matrix.v1`, status `FROZEN_ADMITTED_MATRIX`, and canonical digest `contract_id`. It contains:

- original `registration_contract_id`; exact 360 `cases`, keyed `dose30_seed886101_root941000` etc. Each binds model_id/root/phase, explicit prospective inference_seed (no invented historic seed rule), exposure_evidence_sha256, and disposition NOT_RUN_ADMITTED or RETAINED_NO_REPLAY;
- all six original FreshStudent `models` expected bindings, `checkpoint_sha256` by model ID, exact `native_source_files` closure;
- `execution_deployment` with the prospective manifest's exact `manifest_sha256` and `contract_id`. Preparation and the worker verify every manifest asset, the data contract digest, original fit IDs, statistics, recipe, and the complete native source closure. The worker also verifies the actual loaded integration modules against the manifest before provider connection. Historical training outer IDs remain checked by FreshStudent and are not rewritten to the prospective execution ID;
- original file SHA bindings `native_template_sha256`, `original_single_scope_sha256`; frozen `analysis_sha256`; retained `historical_cost_evidence_sha256`;
- `offline16` per model: actual `result_sha256` and `provider_receipt_sha256`. Case base `model_offline16/RESULT.json`, all sixteen FRAME_XX_RESULT.json and PROVIDER_RECEIPT.json must match. Receipt describes actual RESULT provider object with file_id/tier/bytes/sha256; root retains full archive evidence separately;
- finite `budget`: max_new_cases (at most359), max_new_native_seconds, historical_native_seconds, max_total_native_seconds. No default budget is assigned by this module. Each new case conservatively reserves original native180 + audit30 + pack40 =250 seconds; reservations never refund unknown work. Provider time/storage, per-model diagnostics and any prior costs remain root-controller accounting responsibilities, **not** covered by these local seconds alone. No old budget is expanded.

Confirmation requires a separate `CONFIRMATION_SEAL.json` binding the exact matrix contract ID and analysis SHA, status CONFIRMATION_ACCESS_ADMITTED. All six model bindings are frozen before any confirmation use. This seal is an external root decision, not generated by the worker. Original `STUDENT_DISPATCH.json`/provider full-byte receipt remains mandatory; matrix scopes and actual model must match it.

Historical offline diagnostics can instead bind `persistence_kind: ARCHIVE_MEMBER`,
`archive_path` relative to the case base, and `archive_prefix: offline_prefix`.
The receipt remains the original provider archive receipt. The verifier checks
the entire archive size/SHA and the exact unique RESULT plus all16 row members
against the staged diagnostic files. It never relabels an archive receipt as a
direct RESULT object. `restore_diagnostic.py --destination NEW_PROJECT_DIRECTORY`
materializes the exact historical dose30_seed886101 diagnostic once, retaining
the original archive by hardlink. Its complete historical16 queries must not be
repeated. The other five models require new16 queries each within the actual
evaluation task, as the original teacher contract forbids a separate GPU job.

Example preparation:

```powershell
python -m research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.prepare_case --base EXACT_CASE_BASE --matrix MATRIX_CONTRACT.json --registration EVALUATION_REGISTRATION.json --template ORIGINAL_NATIVE_TEMPLATE.json --single ORIGINAL_SINGLE_SCOPE.json --case dose120_seed886103_root942039
```

## Validation and remaining runtime evidence

Current evidence:48 CPU unit tests PASS after the subreaper correction, plus five actual WSL CPU process-tree/STOP/deadline/archive cases PASS. Real six-model packages, all four
teacher arrays/16 rows and the original historical diagnostic archive were
verified without model or provider calls. The original240-control action-loop
AST check remains passing. Production tests use explicit Store/process doubles;
they do not establish real Drive or CUDA behavior. Actual Linux control is covered separately by linux_supervisor001.

No new model query, optimizer update, native root, resource submission or cloud
release occurred. Remaining actual conditions: complete prospective deployment,
root exposure decisions and finite seeds/budgets, actual endpoint/access/namespace
readback, cloud execution/STOP transport, CUDA/OSMesa, full provider persistence and
independent release evidence. `execution_wrapper002/PRODUCTION_INTEGRATION.md`
describes the concrete CLI and input construction requirements.

Historical evidence: the original adapter first had11 tests; root takeover then
reported12 after a cross-contract substitution counterexample. Those historical
counts are not the current suite size. The former child host failure and original
single-case outputs remain retained; no historical diagnosis/root is replayed.