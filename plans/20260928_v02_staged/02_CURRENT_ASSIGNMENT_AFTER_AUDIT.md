# Stage02 Current Assignment — After the Completed PushT Audit

Date:2026-09-28. Read with02_PUSHT_REPAIR_AND_DISPOSITION.md.
Input:reports/l1_contract_audit_20260928T1947Z/CONTRACT_AUDIT.md and its supporting artifacts.
This is a planning disposition and implementation assignment, not a new rollout/launch instruction.

## Accepted disposition

- Accept P-RETIRE for all six V1 models as evidence of the intended visual-augmentation efficacy claim. The audit demonstrated missing training preprocessing with normalized validation/deployment, and matched the implicated trainer hash across all six manifests.
- Preserve V1 weights, records, gates, costs and reports as historical/engineering evidence. Do not delete or overwrite them, and do not describe their low performance as a valid negative augmentation result.
- Keep the existing V2 proposal BLOCKED. It reuses the defective trainer; its validation-best selection rationale is unsupported by a unit-inconsistent validation metric. A new name is not a repair.
- Treat40-versus24 fitted-statistics membership as extra training-pool information, not demonstrated test leakage. For the corrected24-demo study, fit state/action statistics on the exact24 IDs. ImageNet visual constants remain declared fixed constants, not estimates fitted on24 demos.
- Historical source hash0d303a99... was not recovered by Stage01. This limits attribution to older experiments but does not block repairing the directly demonstrated current defect. Do not reopen the entire N9/S1 history or assume they share the defect.

## Next tasks, in order

1. Re-read current process/run ownership. The audit observed active evaluation; its timestamp is not current process evidence. Ask the owning operator to apply an already-authorized safe pause if required for shared-code maintenance. This plan does not send STOP or authorize killing a worker. Until ownership is released, prepare isolated project-local changes and CPU tests.
2. Reuse the25 passed audit fixtures and source findings. Do not repeat Stage01 except for changed inputs. Create a NEW repair report directory and list every changed file.
3. Implement cached raw batch -> optional training-only image augmentation -> exactly one preprocessor -> forward/loss. Validation and deployment must share the numerical contract and consistent action decoding. Never fix only the favorable arm.
4. Build a new bundle/statistics receipt for the exact24 training IDs; reuse immutable caches read-only. Do not overwrite the old40-ID bundle. Bind IDs, source hashes, fitted statistics and fixed image constants.
5. Test real processor CPU fixtures: normalized image/state/action values, unchanged masks, post(pre(action)) round trip at justified tolerances, augmentation before normalization, and absence of a second preprocessing pass. Tiny epsilon differences should be quantified, not used as a reason to change the read-only LeRobot implementation.
6. Test C/T matching, augmentation RNG isolation and full-state resume. Keep the5000-update scheduler denominator through any100-update timing prefix.
7. Repair actual action/protocol/run/budget authorization binding, the single global cost ledger and complete-gate checks. Completed filename existence alone cannot authorize skipping. Ordinary CPU Python processes remain allowed; actual GPU/render ownership remains serial.
8. Do not adopt the V2 validation-best rule as the repair. Prepare a uniquely named corrected protocol after checking current registry names. Default scientific design stays two arms, three fresh seed pairs,5000 updates/final checkpoint, five conditions and3000 evaluation episodes. Altering the checkpoint rule requires a separate scientific decision, not an execution fix.
9. Check the V2 missing validation_cells config access with a CPU/mock entrypoint test if its adapter is reused. Do not fabricate launch authorization to reproduce a KeyError. Correct any reused config schema explicitly.
10. Deliver the corrected source, regression evidence, new data/normalization contract, exact BAT commands and a measured/projected cost sheet. New optimizer/evaluation identities must be audited; old observed windows are development evidence. Do not train the corrected models yet.

## Required deliverables

PATCH_REVIEW.md
CPU_TEST_RESULTS.json
RUN_DISPOSITION.csv
SCIENTIFIC_CHANGE_MATRIX.csv
NEW_DATA_NORMALIZATION_RECEIPT.json
NEXT_RUN_SPEC_DRAFT.json
READY_FOR_AUTHORIZED_EXECUTION.md

Use the Stage02 document's file ownership and acceptance requirements. Preserve unrelated edits, CubePlace activity and all historical frozen identities. Follow the project's scoped code-backup policy; do not upload bulk checkpoints or unrelated work.

## Exit to Stage03

Stage02 passes when the demonstrated numerical defect is fixed in both arms, statistics scope matches the declared data, relevant tests pass, control/budget identities are real, and a new run can be started with exact reviewed commands.
Then return to the planner for acceptance and the user for any missing scoped launch instruction. Stage03 would run the NEW corrected comparison, not resume defective V1 weights or silently reuse V2's scientific changes.

## Copy-paste executor instruction

Read AGENTS.md, plans/20260928_v02_staged/00_START_HERE.md,02_PUSHT_REPAIR_AND_DISPOSITION.md and this file. Stage01 is complete. Accept the scoped V1 technical retirement above, preserve historical evidence, and implement only Stage02 repairs with CPU verification and a new protocol draft. Do not repeat broad audits, launch training, change checkpoint selection, clear locks or interfere with active jobs. Return the listed deliverables and exact remaining readiness/authorization conditions.
