# N9 Prelaunch Closure — Current Execution Handoff

Snapshot: 2026-09-22, updated after the P1–P4 closure pass. Supersedes the 09:53 snapshot below, which
is retained as the task definition it was.
Scope of this update: the enforcement work P1–P3 and the readiness receipt P4. No experiment, freeze,
GPU rollout or formal run was performed to produce it, and none is authorized by it.

## Outcome of P1–P4

| Item | State | What settled it |
|---|---|---|
| P1 acceptance evidence enforced | COMPLETE | `freeze` and `require_frozen` validate the N8 receipts as fourteen derived checks and re-derive the four rehearsal cell gates from their own identity receipts; paths and hashes are stored and re-checked at launch |
| P2 runtime source manifest | COMPLETE | twelve project files in the coordinator's import closure, hashed into the freeze, drift refuses rollout and resume; report code separated; the legacy N6/N8 fingerprint was not broadened |
| P3 isolated STOP/resume tests | COMPLETE | pause at a batch boundary, pause honoured before any model load, committed bytes and batch table preserved, elapsed accumulated, all against an injected control root; a formal run cannot redirect its marker |
| P3 real incomplete-run recovery | COMPLETE, executed | the operator authorised exactly this option and it ran on 2026-09-22: 4 cells, 80 episodes, window 90920-90939, paused at 2/4 cells with 40 of 80 committed (exit 3, marker not self-clearing), resumed, completed. Committed bytes and batch/jobs/manifest tables re-hashed identical; no duplicate keys, no skipped job, no orphan; verify_records PASS x4; accumulator 1741.982 s against 1742 s active wall. Receipt: `reports/n9_recovery_20260922/RECOVERY_ACCEPTANCE.md` plus the accumulator correction. **One property left unit-tested only:** a single cell resumed while half-committed inside its frozen batch - the marker is checked at the top of a batch, and both real attempts landed outside the flight by 13 s and 1 s. Disclosed, not absorbed. |
| P4 readiness receipt and guide | COMPLETE | `reports/n9_prelaunch_readiness_20260922/PRELAUNCH_READINESS.md` and its `.json` pair; `docs/N9_OPERATOR_GUIDE.md` back in step with the code |

Standing after this pass: **code implemented and tested; development rehearsal passed; real
incomplete-run recovery NOT validated; matrix NOT frozen; launch NOT authorized; no conclusion reached.**
The four statements are deliberately separate — the first two do not imply the third.

## What the enforcement actually replaced

* `freeze` treated `reports/post_n8_closure_v2_20260921` existing as acceptance, copied the config's
  rehearsal string (still `NOT RUN`) into the record, and wrote `verdict: PASS`.
* `require_frozen` checked geometry, seed, disk, config and checkpoint identities but never enforced
  either acceptance.
* `code_fingerprint` covered `src/**/*.py` and `scripts/*.ps1`. The N9 coordinator, its evaluator
  adapter and `write_record` live in `scripts/*.py` and were in no fingerprint at all — verified, not
  inferred: `scripts/n9_spatial_eval.py` and `scripts/n6c_batched_eval.py` are the two closure members
  absent from the inherited set.
* A rehearsal with ten resets against a batch size of ten is one batch, so a pause could only land
  after the cell had finished. That is why the 40-episode rehearsal could not evidence recovery, and is
  the reason the prepared check widens the development scope to twenty resets rather than the design.

Three defects were found and fixed while closing this, all by tests written for the closure: a chained
comparison (`observed != expected != count`) that accepted a rehearsal cell which ran seven of its ten
resets; the pre-detach re-verification the operator guide describes never being called; and a policy
being loaded before the pause was checked, including for a cell with nothing left to do.

## Evidence

* N9 suites: 94 tests, no failures, no skips, under the read-only project interpreter with the
  `scripts/run.ps1` environment (43 before this pass; 51 new).
* Enforcement is load-bearing, shown by hollowing each check out and counting reds: N8 refusal 7,
  source manifest 2, rehearsal drift 3, both gate checks 3. The receipt-bundle hash comparison went
  red only after three further tests were written — the first attempt left 85 tests green on a disabled
  check, which was the real gap.
* Code identity was re-established before changing anything: the rehearsal's recorded `code` fingerprint
  matched `src/` byte for byte, so the rehearsal still evidenced the code it ran at the start of this
  pass, and P1 item 6 (revalidation after a code change) was not yet engaged.
* Matrix unchanged: 78 cells, 7,800 episodes, 6 checkpoints, 13 conditions, 100 resets, 72 h campaign
  cap, 2 h cell cap, `matrix_digest` `5703c375964a…`, suggested path
  `runs/n9_spatial_response_5703c375964a`. The closure work neither expanded nor reduced a budget.

## Boundaries kept

No N8 retrain, no new scientific matrix, no edited rehearsal evidence, no automatic launch, no formal
freeze. `.runtime/n9_rehearsal` and its receipts are untouched, including the historically wrong
3102.8 s accumulator, which is corrected by a separate receipt in the recovery check rather than by an
edit. Nothing outside doastraforgpt was written; LeRobot was read-only and `doastra` untouched.

## Current state

*as reviewed at 09:53, retained because the task definitions below were written against it*

- N8 experiments are complete. The revised evidence package is reports/post_n8_closure_v2_20260921; its ACCEPTANCE.json records Gate A and full record-integrity coverage with explicit replay limitations.
- The new English manuscript exists at papers/20260922_n8_recipe_sensitivity/manuscript_en.md. Do not recreate the September 17 update.
- N9 configuration, coordinator, report generator, contract/resume tests and monitor integration now exist.
- The development rehearsal completed four cells and 40 episodes on 90900–90909. All four gates PASS. Its report is reports/n9_rehearsal_20260922/REHEARSAL_ACCEPTANCE.md.
- The rehearsal report records 43 N9 tests passing after fixes. This documentation update did not rerun those tests.
- Completed-cell re-entry returned its existing gate without modifying evidence. This is not a demonstration of pausing and resuming an incomplete run.
- No formal runs/n9_* directory was present at this review. Formal freeze and the 7,800-episode matrix have not run.

The old handoff's claims that N9 implementation and the new paper are missing are historical and superseded. Preserve those old documents and all original evidence.

## Task definitions as issued at 09:53

*Retained verbatim as the specification each closure above was written against. P1, P2, P3's tests and
P4 are closed; P3's rollout is the single open item.*

### P1. Make freeze and launch verify actual acceptance evidence

Owner: runtime-code executor.
Primary file: scripts/n9_spatial_eval.py. Add focused negative tests in the N9 test modules.

Observed at review: freeze treats existence of the N8 package directory as acceptance, copies the config's rehearsal string (still NOT RUN), and writes an overall PASS record. require_frozen checks geometry/seed/disk and identities but does not enforce N8/rehearsal acceptance.

Required behavior:
1. Read and validate the actual N8 ACCEPTANCE.json schema, accepted verdict and referenced integrity receipt; do not accept an arbitrary existing directory.
2. Bind rehearsal acceptance to the four real cell gates, the intended model/condition/reset scope, and relevant implementation identity. A free-text PASS string is insufficient.
3. Record exact receipt paths and hashes in the freeze. Check them again at launch/resume.
4. Treat config gate text as a declaration, not evidence. Do not merely change NOT RUN to PASS in the JSON.
5. Reject missing, failed, contradictory or changed acceptance evidence with an actionable message.
6. If code changed after the rehearsal, document which validated behaviors are unaffected and which need targeted revalidation. Do not silently relabel the old run as executed under new code.
7. Keep freeze distinct from launch authorization.

Tests: absent N8 receipt; existing package with nonaccepted receipt; missing/failed rehearsal gate; mutated receipt after freeze; valid evidence accepted. Use isolated fixtures without touching real STOP or run records.

### P2. Freeze all N9-critical Python code

Owner: same runtime-code executor.
The inherited code_fingerprint covers src/**/*.py and scripts/*.ps1. It does not cover the N9 Python coordinator or its imported script helpers.

Implement an N9-scoped source manifest covering the actual coordinator, evaluator adapters and relevant helpers. Identify report code separately from runtime code, so a prose/report-only change does not invalidate rollout evidence without reason. Include config/checkpoint/processor identities already used.

Store file paths and hashes in the freeze. Require equality before new rollout/resume. Missing or changed files must refuse execution. Do not broaden the legacy N6/N8 fingerprint in a way that invalidates historical identities.

Tests: editing an N9-critical .py file blocks launch/resume; unchanged code passes; report-only edits follow the explicitly documented separation. Use temporary fixtures, not live source edits.

### P3. Validate STOP/resume on an incomplete development run

Owner: runtime operator, only under applicable explicit test-run authorization.
The existing rehearsal did not exercise a real pause during an unfinished run. Its accounting fix was covered by regression tests; completed-cell replay is a different check.

First implement isolated STOP-path/state tests. Inject a test control path or a supported sandboxed control root rather than manipulating the user's real global STOP in unit tests.

Then prepare the smallest authorized real recovery check:
- Reuse the fixed rehearsal checkpoint selection and development scope; no formal reset window.
- If necessary, use a separately identified development run with at least two Diffusion batches so that a pause can leave unfinished work.
- Request STOP while a batch is in progress; verify it pauses at the documented boundary.
- Record committed episode hashes and batch membership.
- Resume the exact run under the existing control contract, retaining completed evidence and original batch composition.
- Verify no duplicate keys, no skipped jobs, no changed committed bytes and no double-counting of active time.
- Preserve the original 40-episode rehearsal and its historically incorrect accumulator; add a separate correction/recovery receipt rather than rewriting it.

Acceptance: evidence demonstrates both an actual paused incomplete state and successful continuation, with bounded total active time and stable identities. No policy-success threshold is involved. A failed policy episode is not a technical retry.

The current documentation request does not authorize this new rollout. Complete implementation and pure tests first; use authorization only if it is explicitly available in the operator's conversation.

### P4. Finalize operator documentation and readiness

After P1–P3:
- Update docs/N9_OPERATOR_GUIDE.md with exact implemented commands and current evidence links.
- Publish a dated PRELAUNCH_READINESS.md and machine-readable receipt listing checks, sources, versions and any remaining limitations.
- Refresh seed, geometry, checkpoint and storage audits at freeze time.
- Retain six models, thirteen conditions, 100 resets per cell: 78 cells and 7,800 episodes.
- Retain 72 active-hour formal cap and 2-hour cell cap. Do not expand budgets due to the old double-counting bug.
- Record the intended immutable run path and matrix digest.
- If a check is unresolved, report BLOCKED/NOT READY for that item. Do not equate passing unit tests with formal-run readiness.

## Sequence and boundaries

P1 and P2 -> relevant tests -> authorized P3 recovery check -> P4 readiness -> freeze under the applicable instruction -> formal launch only after explicit launch authorization.

No N8 training rerun, no new scientific matrix, no fabricated acceptance and no automatic launch. Do not edit running dependencies or interfere with another Agent. All changes stay under doastraforgpt; doastra is out of scope and LeRobot is read-only.

## Interpretation

The rehearsal's ACT 3/10 and 3/10, Diffusion 2/10 and 1/10 counts demonstrate pipeline execution only. They are excluded from the formal study and cannot establish spatial robustness.

The scientific plan remains ../20260921_n9_spatial_design/SPATIAL_EXPERIMENT_PLAN.md. N9 produces conditional spatial response profiles; it does not certify an operational boundary or architecture-wide superiority.

## Required return from the executor

Return changed paths, exact test results, acceptance-gate and source-fingerprint evidence, recovery-test status, readiness receipt, intended frozen run path and precise next commands. Distinguish code-ready, recovery-validated, frozen and authorized-to-launch.

## Return, 2026-09-22

Paths changed:

* `scripts/n9_spatial_eval.py` — acceptance verification, runtime source manifest, control-root
  resolution, pause ordering, lazy backend, pre-detach re-verification, development-config freeze refusal.
* `configs/n9_spatial_response.json` — `gates.rehearsal` de-asserted to a declaration; new
  `acceptance_evidence` block naming the receipts the freeze must read. Matrix, budgets and windows unchanged.
* `configs/n9_recovery_check_dev.json` — new, development-only, refuses to be frozen.
* `tests/test_n9_spatial_acceptance.py` — new, 51 tests.
* `docs/N9_OPERATOR_GUIDE.md`, `plans/20260922_n9_prelaunch/CURRENT_HANDOFF.md`,
  `plans/20260922_n9_prelaunch/RECOVERY_CHECK_PROTOCOL.md`,
  `reports/n9_prelaunch_readiness_20260922/PRELAUNCH_READINESS.md` and its `.json` pair.

Tests: 94 N9 (was 43), no failures, no skips; 402 repository, 4 pre-existing opt-in skips.
Enforcement verified by disabling it: 7 / 2 / 3 / 3 tests red, and one check that stayed green at 85 was
followed by three tests written for the gap it exposed.

Standing: **code-ready yes; recovery-validated no; frozen no; authorized-to-launch no.** Intended
immutable path `runs/n9_spatial_response_5703c375964a`, digest `5703c375964a5cf9…`. Next commands are in
the readiness receipt. The only item awaiting an explicit instruction is the bounded 80-episode GPU
recovery check; the formal matrix awaits two further instructions after it, freeze and launch.

## Standing after the recovery check

**Ready to freeze on the evidence; freeze and launch each remain a separate explicit instruction, and neither has been given.** No formal `runs/n9_*` directory exists, the project `STOP` marker is absent, no campaign lock is held, and the rehearsal receipts still match their manifest with zero mismatches. The measured 20-episode rates project the formal matrix at about 55.9 active hours against the unchanged 72 h cap.
