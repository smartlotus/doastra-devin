# D1 receipt reconciliation — discrepancies and their resolutions

Task L1-CUBEPLACE-D1-CLOSE step 2 · Reviewed 2026-09-29 20:33 (+08) · git HEAD `1bd322f2f`
Every claim below is checked against original artifacts. Nothing immutable was edited; the resolution
column says what a reader must believe instead.

## D-1 — pool 1 logs `pending_analysis` for diagnostics that exist, are complete and pass

| Seed | `DELIVERY_LOG` says | Artifact says |
|---|---|---|
| 881011 | `gate_info.status = pending_analysis`, `gate = null` | `reports/d1_deepline_20260928/d1_pool1/TEACHER_DIAG_seed881011.json/TEACHER_DIAGNOSTICS.json`: `status complete`, `identity.checkpoint = runs/training/d1_pool1_seed881011_20260928_001/checkpoints/step_010000`, partitions `train, validation` only, `test_partition_used_for_inference_or_metrics = false`, dx amplitude 0.70918, mae 0.04601 → gate **true** |
| 881021 | same stale `pending_analysis` | same structure, dx amplitude 0.58943, mae 0.05309 → gate **true** |
| pool 1 `pool_verdict` #4 | `pending_analysis: true` with `delivered_count: 2` | both delivered diagnostics are present and pass |

Cause: the r1 driver's diagnostic reader dropped the pool subdirectory from the read path
(Stage04 defect DT-03, `run_d1_deepline_arm_20260928.py:162` reading
`reports/d1_deepline_20260928/TEACHER_DIAG_seed…json` while line 160 wrote into
`…/{pool}/TEACHER_DIAG_seed…json`). Pool 2's three delivered records log `complete` with the same
values as their artifacts, so the reader was repaired between pool 1's deliveries and pool 2's;
the pool 1 log lines were never rewritten, and correctly so.

Resolution: **for the diagnostic status of pool 1's two delivered policies, the artifacts govern.**
The outputs are not missing, so the adopted CC-04 completeness requirement is satisfied for all five
delivered policies, and `pending_analysis` here is a stale record rather than an absent measurement.
No log line was edited to say so.

Consequence if ignored: a reader trusting the log would report "diagnostics outstanding" for pool 1 and
would also be entitled to doubt pool 2's `complete` values, which the artifacts do confirm.

## D-2 — checkpoints run ahead of stale training reports (three candidates)

| Seed | Latest checkpoint | `TRAINING_REPORT.json` | `progress.json` | Log |
|---|---|---|---|---|
| 881001 | `step_001500` | `PAUSED`, steps 1000 | done 1531, **status FAILED**, active 111.6 s, 2 sessions | `screened` then `second_window_error` |
| 881051 | `step_009250` | `PAUSED`, steps 1000 | done 9250, **status FAILED**, active 1963.5 s, 2 sessions | `screened` (×2), `resume_error` |
| 881031 | `step_001000` | `PAUSED`, steps 1000 | done 1000, `PAUSED`, 57.6 s, 1 session | `screened` ×2, `resume_error` ×2 |

Mechanism (Stage04 DT-09): the trainer writes `run/STOP = {"reason":"training recovery probe"}` when a
stage reaches `--pause-after`, and the report at that moment describes the screening stage. The driver
then runs `train-resume … --execute` without checking its return code and decides from
`TRAINING_REPORT.json.status != COMPLETE` — reading the earlier stage's report as the resume's outcome.

Rules this closure applies instead, per the assignment:
- **a stale PAUSED report never discards a later checkpoint.** 881001 and 881051 are coded by what the
  checkpoint set and progress record: both advanced past their report and ended `FAILED`.
- **a screen-accepted policy that was interrupted is not a scientific failure.** 881031 (w1 0.247449),
  881051 (w1 0.261252) and the boundary-band 881001 (w1 0.322882, second window never produced) are
  `TECHNICALLY_INTERRUPTED`, not `SCIENTIFICALLY_SCREENED_OUT`.

## D-3 — pool 1's log under-reports what happened

`DECISION_LOG.json` for pool 1 holds 45 entries with **5 `pool_start` events and 4 `pool_verdict`
records**. Those are restart history, not additional candidates: the registered candidate set is the
same six seeds each time, and re-screened seeds produce identical recomputed windows
(881031 and 881041 and 881051 each appear twice with the same w1 to the last digit). The final verdict
reads `delivered: [881011, 881021], delivered_count: 2, seeds_with_home_success: 0,
primary_gate_met: false, pending_analysis: true`.

It is not a complete-pool negative result: 881001, 881031 and 881051 never reached a scientific
disposition, and the log carries no entry for 881051's `FAILED` progress at step_009250 — that fact
exists only inside the run directory. `POOL_VERDICTS.json` therefore records pool 1 as
`NOT_EVALUABLE_POOL_INCOMPLETE`.

## D-4 — recomputed windows agree with the log everywhere they can be compared

All 12 recomputed `w1` values equal the logged values bit-for-bit; the four registered second-window
values (882001 0.3197923106, 882021 0.3698994557, 882031 0.2681616632, 882051 0.2311909468) also
match. This closes the Stage04 concern that the driver's step-renumbering path (DT-07) could hide a
short or shifted window: on these real traces the guard was not needed to catch an error, and the
screen values are sound.

Notation caution kept in the ledger: for the eight candidates that rule v3 accepted or rejected at
`w1`, a `step_002000`/`step_010000` trace also yields a computable 1751-2000 mean. That value is
labelled `informational_only_not_used_by_rule_v3` — the registered second window applies only inside
the 0.31-0.38 band. Reading those numbers as extra confirmations would invent a rule.

## D-5 — evaluation directories carry a doubled pool prefix

Home evaluations live at `runs/evaluation/d1_d1_pool1_seed881011_home_20260928_001` (and likewise for
the other four), because the r1 driver composes `d1_{pool_name}` for the evaluation path only. Writer
and reader agree, so the results are intact and identity-verified
(`identity_hash` matches `digest(identity)` for all five manifests, purpose `research`,
`train_step = 10000`, checkpoint path equal to the candidate's own `step_010000`, seeds exactly
880300-880303). Operational cost: the frozen single-prefix monitor spec cannot see them. Recorded, not
renamed.

## D-6 — repeated screening of the same candidate is history, not replication

881031, 881041, 881051 appear with two `screened` events each (identical recomputed windows), and
881001/881011/881021 carry four `screen_error` records each from the pre-fix path defect plus one
contention exhaustion. Ledger candidate count stays 6 per pool; the repetitions are reported as
`screen_error_count` and `pool_start_events`.

## D-7 — cost fields disagree across artifacts, deliberately

For an interrupted candidate the report's `active_total_seconds` covers only the screening stage
(881051: 55.4 s) while `progress.json`/`BUDGET_LEDGER.json` carry the run's cumulative active compute
(1963.5 s). The ledger stores both plus a `cost_note`. Total recorded active compute over all 12
candidates is **5361.3 s = 1.49 h**, which excludes waiting: the 21 pool 1 `screen_error` attempts and
the multi-hour retry loops are not in any active-seconds field, consistent with the budget contract's
rule that the active clock starts after input verification and resource preflight.

## Not discrepancies, checked anyway

- All 20 episode trace checksums match their receipts; recomputed `success` and `lifted` agree with the
  receipts in 20/20 cases (`coding = KNOWN`, zero `RECEIPT_DISAGREES`, zero `UNKNOWN_*`).
- All five evaluation manifests share one identical `spec`, `conditions` (`home`, delta `[0,0]`),
  `render = true`, `reset_profile = "default"`; all five use the same dataset
  `datasets/m1_research_20260925_001`, whose `bundle.json` hash is recorded in `SOURCE_MANIFEST.json`.
- The two pools are one dataset with disjoint optimizer seeds, and the home resets 880300-880303 are
  the reused development profile. That is a disclosure, not an error, and it is carried in
  `POOL_VERDICTS.json` and `SOURCE_MANIFEST.json`.
