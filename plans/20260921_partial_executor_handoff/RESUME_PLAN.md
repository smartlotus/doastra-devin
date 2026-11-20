# Partial Implementation Recovery — Precise Agent Handoff

> Historical snapshot. N9 implementation, its development rehearsal and the new English paper now exist.
> For current work, use [the September 22 prelaunch handoff](../20260922_n9_prelaunch/CURRENT_HANDOFF.md).
> Preserve the body below as the September 21 record; do not repeat its completed tasks.

Review date: 2026-09-21, approximately 23:03–23:10 China time.
Scope: inspection and planning, not experiment execution.
Project: C:/Users/28389/Desktop/doastraforgpt.

## 1. Resume point

The previous executor substantially completed N8 analysis repairs and built reports/post_n8_closure_20260921. N9 remains a design: no N9 coordinator, executable configuration, reporting module, tests or operator guide were found in the planned locations.

Start by finishing the small N8 acceptance gaps below. Then implement N9 from ../20260921_n9_spatial_design/SPATIAL_EXPERIMENT_PLAN.md. Do not restart N8 experiments or repeat the two fixes already implemented.

Historical plans saying the power bug and contrast-directory collision remain unfixed are superseded by this review. Their scientific constraints remain applicable.

## 2. Verified inventory

| Component | Evidence | Assessment |
|---|---|---|
| N8 experiments | Both N8B terminal records COMPLETE; last state has no children; campaign.lock absent at review | Finished; no restart |
| PF2 power fix | Keyword-only helper, explicit target_power/alpha, metadata-derived heading, regression tests | Implemented; preserve |
| PF2 routing | Four named contrast directories, pinned run/update/seed arguments, write refusal | Implemented; preserve, small validation gap below |
| Holm adjustment | Four primary rows match the independently reviewed values | Implemented and numerically reconciled |
| Closure checker | scripts/n8_closure.py added; 20-node ledger exists | Implemented with audit limitations |
| Final analysis package | Four PF2 contrasts, frozen PF4 matrix, synthesis/methods/claims/test files | Exists; needs final correction/acceptance |
| Frozen supplementary matrix | Byte-identical SHA256 in source and new package | Verified |
| Source provenance | All 20 entries in SOURCE_HASHES.json match current files at review | Verified for listed files only |
| Regression evidence | Prior full-suite log: 291 tests, OK, 4 skipped | Located; preserve exact log |
| PF tests | Reviewer reran 95 tests in 104.935 seconds: OK | Independently verified |
| Launcher tests | Reviewer reran 13 tests in 0.113 seconds: OK | Independently verified |
| N8 paper update | papers/LATEST.md still points to September 17; no newer paper directory found | Not done |
| N9 | Only plans/20260921_n9_spatial_design exists | Implementation not started |

Git status is not authorship evidence. docs/N6_RUNBOOK.md, n6c_monitor.py and some launcher/test changes predate this partial executor. Preserve them; do not reset the working tree to remove unrelated changes.

The reviewer has not rehashed approximately 32 GB of checkpoints or replayed simulation. The previous executor's checkpoint-integrity claim is recorded in its ledger/test report, distinct from the reviewer's source-hash verification.

## 3. Existing results to retain

Primary new-seed comparisons, 148 jointly valid pairs each:

| Seed | 1000 -> 4000 successes | Gain/loss | Holm-adjusted p |
|---|---:|---:|---:|
| 4301 | 6 -> 13 | 10/3 | 0.09228515625 |
| 4302 | 4 -> 21 | 19/2 | 0.000663757324 |
| 4303 | 4 -> 18 | 16/2 | 0.002624511719 |
| 4304 | 5 -> 27 | 24/2 | 0.00004196167 |

Mean success: 3.21% -> 13.34%. This is a coupled training-recipe effect on one fixed demonstration pool and reused home reset window. All four improve; one seed does not cross the corrected significance threshold.

Each new-seed pairing audit records 12 of 148 initial-state comparisons, all 12 identical on recorded pose components. Do not upgrade this to exhaustive simulator-state identity.

## 4. Concrete remaining N8 tasks

### R1 — Correct narrative errors without changing results

Owner: evidence-writing executor.
Input: reports/post_n8_closure_20260921.
Output: a NEW dated revision package or explicitly versioned correction package, preserving the current package byte-for-byte. Prefer copying unchanged numerical artifacts with a source inventory rather than recomputing all analyses.

Required corrections:
1. FINAL_SYNTHESIS.md section 3 says the new 1000-update models are "indistinguishable" and implies this is what same-recipe comparisons should show. Replace with: no difference was detected after the declared correction at the available precision; equivalence was not tested. Different-seed same-recipe models need not have identical performance.
2. FINAL_SYNTHESIS.md section 4 and CLAIMS_AND_LIMITATIONS.md C10 imply N7 used different update counts throughout. N7 has both equal-update ACT1000/DP1000 and unequal-update ACT1000/DP4000 families. Name both. Architecture isolation remains unresolved for additional recipe/data-contract reasons.
3. CLAIMS_AND_LIMITATIONS.md limitation 6 says no intermediate checkpoints were trained or evaluated. N8B4000's config has checkpoint_every=2000. The reviewer verified step_000000, step_002000 and step_004000 in the seed-4301 directory. Distinguish saved intermediate checkpoints from evaluated checkpoints; do not deny the existence of saved steps.
4. The synthesis and limitations say excluded reset IDs are listed in CELL_COMPLETENESS.csv. Its current schema has counts and intersections, not excluded IDs. Add a separate exclusion ledger derived from records and link it, or narrow the prose. Never invent IDs.
5. METHODS_AND_CORRECTIONS.md implies one batch replay would settle inference-noise correspondence. A sampled replay provides sampled evidence; it cannot establish every stream in every cell. Correct the scope without scheduling GPU replay.
6. Retain the positive result and all limitations; these are reporting corrections, not a reason to rerun training.

Acceptance: every method/claim statement matches the exact family, source and audit coverage. A reviewer can find excluded IDs if the prose promises them.

### R2 — Finish the package index and test evidence

Owner: analysis-code executor.
Files: scripts/pf_evidence.py, focused index tests, new revision package.
The current INDEX.md has legacy PF2 filenames marked "not written", labels valid N8B files as unregistered, and ends with N7/PF1/PF3 reading instructions that do not describe this package. Entries use inline code rather than usable links.

Implement an index that recognizes contrast subdirectories and the N8B family. Include root completeness, provenance, synthesis, methods, claims and test files. Use working relative Markdown links and distinguish optional absent artifacts from missing required outputs. Test the rendered index's links and correct family labels.

Promote exact test evidence from .runtime/tmp/e_full.txt and o_full.txt into the NEW correction package with hashes and command/environment details. The existing log reports 291 tests in 114.935 seconds, OK (skipped=4). Identify the four skip reasons before describing coverage. Do not call skipped tests passes. Do not repeat the full suite merely to improve wording; rerun affected tests after relevant edits.

### R3 — Close narrow provenance and validator gaps

Owner: analysis-code executor.
Files: scripts/n8_closure.py, scripts/pf2_paired.py, scripts/pf_evidence.py and focused tests.
Do not rewrite the already-correct statistics.

Observed gaps:
- n8_closure.check_run iterates manifest plan entries but does not reconcile branch terminal completion and expected config-derived node membership. A shortened plan could appear complete to this checker.
- check_eval reads gate/episode counts and checkpoint metadata but does not independently verify jobs_hash, episode job keys/hashes or trace checksums. Thus "0 blockers" is not a full record-integrity certificate.
- SOURCE_HASHES.json covers 20 selected top-level sources, not the entire per-node evidence inventory.
- No tests referring to n8_closure were found in tests at review.
- assert_contrast_arguments checks run basenames, update counts and seed text, but not the declared arm and condition. Named d24/home contrasts should not accept another arm/window label.
- contrast_directory validates an unknown contrast only on the no-out branch; a direct helper call with explicit out bypasses that check. The CLI choices mitigate this, but helper semantics/tests are inconsistent.

Required implementation:
1. Reconcile exact planned membership, dependencies and terminal summaries against the frozen configuration. Missing required source entries must fail explicitly rather than be silently skipped.
2. Reuse existing record-verification functions for job identities and trace checksums. Keep the source runs read-only. Report whether the audit is full or sampled and precisely what was verified.
3. Produce a compact per-node evidence inventory including gate, jobs, terminal/manifest, gate-referenced CSV and verification result. Record actual excluded reset IDs.
4. Enforce d24/home and exact registered paths for the four named contrasts, while preserving intentional legacy/custom analysis entry points.
5. Validate the contrast name independently of the out override.
6. Add isolated negative tests: missing planned node, inconsistent terminal, duplicate or altered job, trace/hash mismatch, altered exclusion, wrong arm/condition/path and unknown contrast with explicit out.
7. Preserve valid old hashes and checkpoint audit receipts. Repeat expensive checkpoint reads only if needed by the changed verification contract; never regenerate models.
8. Generate a new acceptance receipt in the correction package. Do not label the existing package corrupt solely because its audit was narrower.

Acceptance: no silent missing evidence, no mislabeled named contrast, reproducible exclusions and a truthful description of integrity coverage. The primary numeric table must reconcile unchanged.

## 5. Then implement N9, without redesigning its science

Owner: runtime-code executor, with one analysis-code owner if work is explicitly divided. One owner per file.

Authoritative specification:
../20260921_n9_spatial_design/SPATIAL_EXPERIMENT_PLAN.md
Machine-readable design:
../20260921_n9_spatial_design/EXPERIMENT_MATRIX_DRAFT.json

Keep six existing checkpoints, 13 conditions, 100 resets per cell: 78 cells and 7,800 episodes. No new training. ACT A0 batch 1; Diffusion fixed batch 10. Estimate approximately 53 active hours, proposed cap 72 hours.

Files still to create:
- configs/n9_spatial_response.json
- scripts/n9_spatial_eval.py
- scripts/n9_spatial_report.py
- tests/test_n9_spatial_contract.py
- tests/test_n9_spatial_resume.py
- docs/N9_OPERATOR_GUIDE.md
- Only the necessary launcher/TUI integration.

Implement in this order:
1. Schema and exact matrix validation; resolve explicit checkpoint/processor identities.
2. Seed-use and demonstration-support audits. 91000–91099 and rehearsal 90900–90909 are candidates, not certified fresh.
3. Reset geometry audit, including shifted-to-home restoration of persistent model.body_pos.
4. Explicit-condition evaluator adapter. Existing Diffusion run_node still hardcodes home; do not merely change its config.
5. Frozen job/batch identities, atomic persistence, accumulated budgets, STOP/resume and one coordinator.
6. Analysis schema and synthetic fixtures for marginal/paired eligibility, directional averages and batch-block sensitivity.
7. TUI progress for 78 cells/7,800 attempts, valid/excluded/error counts and exact run path.
8. Pure/state tests; deliver exact implemented rehearsal and formal commands.

The JSON design is deliberately not launchable. Do not rename it into a runnable config without fulfilling validation and freeze requirements.

A short real rehearsal requires actual authorization. Reuse any explicit, scoped authorization available in the executing Agent's conversation, but do not treat this handoff or a test PASS as permission. Likewise, formal launch requires its own applicable instruction. Prepare everything that can be completed without launch first.

## 6. Paper lane

A new N8 English paper version and data-derived figures are still outstanding. This can proceed after the revised N8 evidence is accepted; it does not need N9 outcomes.

Preserve papers/20260917_complete_student_study. Create a new dated English copy and update papers/LATEST.md only after validating its figures, tables and references to the accepted package. Do not insert predicted N9 results into the paper.

## 7. Delivery gates

Gate A — N8 accepted:
- Existing repairs retained.
- R1 wording corrected, R2 index/test evidence complete, R3 integrity coverage explicit.
- Primary results unchanged and frozen supplementary design preserved.
- New acceptance/correction package linked; old package retained.

Gate B — N9 implementation ready:
- Planned source/config/test/operator files exist.
- Geometry, seeds, model provenance and resource estimates are documented.
- Relevant tests pass with exact logs.
- Rehearsal is accurately marked not run, blocked, or passed.
- User launch status is explicit; no invented approval.

Gate C — publication draft:
- New English manuscript and reproducible figures use accepted evidence only.
- Scientific claims remain conditional on dataset, recipe and evaluation scope.

## 8. Do not redo or disturb

Do not retrain N8, restore deleted obsolete PF2 launchers merely because git shows deletions, overwrite reports, reset/stash unrelated edits, clear locks/STOP, or modify LeRobot/doastra. The four replacement PF2 launchers are intentional generated replacements.

No need to reimplement keyword-only power parameters, named contrast destinations, Holm columns or the 16-comparison frozen matrix. Extend their validation only where specified.

## 9. Required completion message from the executor

Return:
1. What changed, with exact file paths.
2. Tests actually run and skipped coverage.
3. New N8 acceptance package and any unresolved discrepancy.
4. N9 code/config/audit paths and exact commands.
5. Rehearsal and launch status, separately from code readiness.
6. New English manuscript path if completed.
7. Remaining blockers and the precise next command or missing decision.

Use English for project/research artifacts and Chinese for user-facing explanation. Write only inside doastraforgpt.

## 10. Review fingerprint

At review, the following SHA256 values identify the inspected implementation:
- scripts/n8_closure.py: 9864addbc7d65d5fbcbe027a7c6f3be9def3afd9ff1f47ea6fffc7a157944b70
- scripts/pf2_paired.py: 4b2810fb8bf7359cfbc75285d4089e167798b36c571b176dfa002c1d4b4b084d
- scripts/pf_evidence.py: cc92b6c3d3a8cc15508e0fc894c5699c5f7b737a81c2d23e0aeeba66a14090cc
- tests/test_pf_evidence.py: 34f0d853324277e6c2d03b1236b296080da08eee632900a88cc83e68a3b5bb12

If these change before takeover, inspect the new delta instead of blindly applying this backlog. The review's PF tests wrote ordinary temporary/rehearsal fixtures under .runtime; no formal experiment or source-code edit was performed.
