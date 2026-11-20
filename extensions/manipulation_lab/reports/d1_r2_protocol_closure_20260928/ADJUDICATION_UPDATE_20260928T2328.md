# Adjudication update — D1 produced its first real observation at 23:27, then r1 lost it

Snapshot: 2026-09-28 23:28:46 (+08). Supersedes the "zero outcome" premise in the Stage05 artifacts for
candidate 881031 and 881041 only. Log evidence: `reports/d1_deepline_20260928/d1_pool1/DECISION_LOG.json`
(30 entries at snapshot), `runs/training/d1_pool1_seed881031_20260928_001/`.

The planning sheet required this re-read (`NEXT_AFTER_03_05.md` §65: "Re-read whether old r1 has now
trained/evaluated any candidate. If so, revise the technical-replacement mapping from actual new
evidence"). It has.

## What changed between 23:11:49 and 23:28:46

| Time | Observation |
|---|---|
| 23:11:49 | 26 log entries, 0 `d1_*` run directories. Zero-outcome premise held |
| 23:25:51 | screening child pid 31684 created for candidate **881031** |
| 23:27:06 | 881031 reached step 1000: `checkpoints/step_001000` exists, `manifest.json`, `source.zip`, `BUDGET_LEDGER.json`, `TRAINING_REPORT.json` status `PAUSED`, steps 1000, active 57.625 s, wall 75.170 s |
| 23:27:06 | log records `screened 881031 w1 = 0.247448844358325 verdict accept` — **the first genuine D1 scientific measurement**, and it lands in the deep band (≤ 0.31) |
| ~23:27-23:28 | log records `resume_error 881031 status PAUSED` — the accepted candidate was dropped without delivery |
| 23:28:28 | 21 `screen_error` total; new run directory `d1_pool1_seed881041_20260928_001` screening at step ~47 s active |
| 23:28:46 | `.runtime/d1/STOP` **absent**: no operator pause occurred |

## DT-09 — r1 attributes a stale report to a stage that never produced it (new, severe)

The resume failure is not primarily a contention story; it is a **report-attribution defect**:

- `learning.py:674-675`: when a stage reaches its `--pause-after` step, the trainer writes
  `run/STOP = {"reason": "training recovery probe"}` as a pause/resume recovery probe and exits
  `PAUSED`. That file is the trainer's own artifact, **not** an operator pause — the reason string says
  so, and `.runtime/d1/STOP` is absent.
- `run_d1_deepline_arm_20260928.py:147-152` then runs `train-resume --run … --execute` **without**
  `--pause-after`, ignores its return code, and decides from
  `TRAINING_REPORT.json → status != "COMPLETE"`. After a screening pause that file still holds the
  **screening's** `PAUSED` report, so r1 reads the previous stage's outcome as the resume's outcome,
  logs `resume_error`, and advances to the next seed.
- The log records only `status`, no stderr, so whether the resume was refused resources, paused on the
  probe, or never really ran is **unrecordable from r1's own evidence**.

Consequence: a candidate that passed the preregistered screen is recorded as a failure-like
`resume_error`, and its paid-for 1000-update identity is abandoned mid-pool. Under the accepted CC-03
vocabulary its correct status is *screened-accept, delivery unresolved*, which is neither a delivery nor
a scientific rejection — and r1 has no such state.

## DT-08 — the exclusive-render scan counts an interpreter path (new, confirmed live)

Confirmed by the classification now running in r2: the live scan named
`research=[17700, 25400, 36424, 47180]` for one refusal and
`research=[17700, 33268, 35980]` for another, where **33268 is the D1 driver itself** — matched only
because its interpreter lives in `.venv-train`, while the identical script under pid 33720 (a path
without `train`) is never matched. `d1_execution.command_is_worker` fixes this by starting at argv[1];
tests pin both directions so real workers still count.
No `runtime.py` edit was made (`ce5b41ae77f04fd7…`, lf — unchanged). The proposal is in
`RUNTIME_OWNER_PATCH_PROPOSAL.md`.

## Revised technical-replacement status per candidate

| Seed | r1 state at 23:28:46 | Scientific disposition | Replacement class |
|---|---|---|---|
| 881001 | `screen_error` ×4 (path defect, then contention exhaustion) | none | engineering attempts, no outcome |
| 881011 | `screen_error` (contention exhaustion ~23:2x) | none | engineering attempts, no outcome |
| 881021 | `screen_error` — `Lab worker lock exists` | none | engineering attempt, no outcome |
| **881031** | **screened, w1 = 0.247449, accept; step_001000 persisted; `resume_error`** | **deep-band accept, delivery unresolved** | **NOT a clean retarget: a real 1000-update identity exists** |
| 881041 | run directory created, screening in flight at 23:28 | undetermined | outcome pending |
| 881051 | not reached | none | untouched |

## What this means for the next action — and it is not mine to take

1. **The cheapest correct path for 881031 is a resume of its own `_001` run**, whose resume branch
   deletes the recovery-probe STOP before preflight (`learning.py` resume path). Re-screening 881031
   from scratch under r2's `_002` would train the same registered seed twice and create an
   "unrecorded but real" second sample. The r2 resolver deliberately keeps `_002` separate, so nothing
   collides, but **the owner must not treat 881031 as untouched**.
2. Therefore: r2's "same registered candidates under a new identity" licence now holds for 881001,
   881011, 881021 and 881051 only, and must be re-derived for 881031 and 881041 from whatever r1
   produces. `REPLACEMENT_MAP.json` was regenerated from disk to carry this per-candidate truth.
3. If r1 finishes the pool in this state, its `pool_verdict` will report `delivered_count: 0` for a
   pool that actually produced one accepted screen — the exact CC-03 failure mode, now with a live
   example. Do not let that record be read as "the deep-band profile failed".
4. No candidate is to be counted twice and no outcome cherry-picked: if the owner resumes the `_001`
   identity, that path is the experiment; the `_002` path must then start from the *remaining* seeds.

## Non-actions taken here

Nothing was stopped, paused, resumed, deleted or edited in the live path. The 881031 run directory, its
STOP probe, its checkpoints and every `screen_error` record are left exactly as r1 wrote them, and this
document only timestamps what they say.

## Extended snapshot at 23:30:40 — the arm produced real science for three candidates

The GPU window opened and r1 advanced through the rest of pool 1 in about two minutes. Log is now
32 entries: 4 `pool_start`, 21 `screen_error`, 3 `pool_verdict`, **3 `screened`**, 1 `resume_error`.

| Seed | w1 (updates 751-1000) | rule v3 | Run state |
|---|---|---|---|
| 881031 | **0.247448844358325** | **accept** (deep band) | paused at step_001000, `STOP` present, 57.6 s active — **abandoned by `resume_error`** |
| 881041 | **0.409101766705513** | **discard** (above 0.38) | paused at step_001000, `STOP` present, 55.3 s active — a legitimate scientific rejection |
| 881051 | **0.2612524950802326** | **accept** (deep band) | **resuming now**: step_001250 committed, no `STOP`, past its screening report |

So the arm's first real numbers are: two deep-band accepts and one boundary discard out of three seeds
that actually reached a screen. These are the first D1 observations that mean anything, and they came
from r1, not r2.

## End state of pool-1 launch 4, recorded 2026-09-29 00:05

The driver did not finish the pool; it was cut short and then marked for later resume by an operator.

| Evidence | Value |
|---|---|
| r1 driver processes (33268 / 33720) | gone at 00:04, no `manipulation_lab` process remains |
| `.runtime/worker.lock` | absent (released) |
| GPU compute apps | none |
| `.runtime/d1/STOP` | present, written **23:55:33**, `{"reason":"operator pause (requested for later resume)"}` |
| main-project `STOP` / `campaign.lock` | absent |
| `DECISION_LOG.json` last write | 23:29:56 — **nothing has been logged since**, so launch 4 has **no `pool_verdict` record** |
| 881031 | `progress` 1000/10000 PAUSED, `step_001000`, recovery-probe STOP at 23:27:06 — accepted, never resumed |
| 881041 | `progress` 1000/10000 PAUSED, `step_001000` — scientifically discarded (0.409102) |
| 881051 | `progress` **9250/10000, status FAILED**, active **1963.5 s**, last checkpoint `step_009250`, updated 00:02:05; its `TRAINING_REPORT.json` is still the **stale screening report** (`PAUSED`, steps 1000) |
| home evaluation / diagnostic artifacts | none — `runs/evaluation` has no D1 directory and no D1 `TEACHER_DIAG_*` exists |

Two facts worth naming precisely:

1. **881051's failure exists only in the run directory.** The decision log never recorded it, because the
   driver was terminated while that stage was running. A reader of `DECISION_LOG.json` alone would see an
   accepted seed and no outcome. This is the same blind spot CC-03 addresses, now demonstrated on a
   candidate that actually trained for 33 minutes.
2. **881051's stale report is the DT-09 pattern at a larger scale.** Its screening report still says
   `PAUSED / steps 1000` even though the run reached 9250. r1's completion test would read that file as
   the resume's outcome. r2's `training_report_final` requires `status COMPLETE`, `complete true` **and**
   `steps == 10000`, so a screening report can never satisfy it — pinned by
   `TrainingReportPredicateTests`, including a fixture built from the real 881031 report on disk.

## What this pool can and cannot support

- **Can:** the rule v3 screen executes correctly on real D1 candidates and both branches occurred as
  registered — accept at 0.247449 and 0.261252, discard at 0.409102. That is the first genuine evidence
  that the screening mechanism works on this arm.
- **Cannot:** any delivery, home-success or dx-gate statement. No candidate reached 10000 updates with a
  completed training report, so the primary gate and its companions have never been evaluated for D1.
- **CC-03 reading:** `undetermined` — three registered candidates never screened (technical), two accepted
  candidates unresolved at delivery (one interrupted, one abandoned by DT-09), one scientific discard.
  The absence of a `pool_verdict` for launch 4 is not a result, and the three earlier
  `delivered_count: 0` verdicts are not results either.

## Next action — and it is not r2

The owner's resume path (`恢复D1.bat`, which clears the marker and re-invokes r1) is now unblocked: no lock,
no GPU work, an operator pause explicitly requesting resume. The resume branch deletes each run's
recovery-probe STOP before preflight, skips re-screening because `step_001000` exists, and continues
881031 and 881051 from their existing checkpoints.

Proposing r2 over pool 1 now would retrain two accepted seeds that already hold real run identities —
two samples of one registered candidate, which is precisely what the adopted accounting forbids. r2 stays
prepared for the three never-screened candidates or for a fresh revision after the owner chooses.

## Verification note

`./.venv-train/Scripts/python.exe -m pytest tests/ -q` at 00:04 with the lab idle: **244 passed**
(145 pre-existing + 99 new), 0 failed. An earlier identical run at 23:32 reported 12 failures — all in
`test_operator.py` / `test_recovery.py`, both `Blocked: …worker lock exists…`, while the live r1 resume held
`.runtime/worker.lock`. Neither file imports anything this task changed, and `runtime.py` is byte-identical
(`ce5b41ae77f04fd7…`, lf). The tests fail closed against a live single writer; that is correct behaviour,
not a regression, and it is recorded rather than hidden.


A wholesale r2 retarget of pool 1 is **no longer the right next action**, and this task does not
propose it:

1. r1 already holds valid 1000-update run identities for 881031, 881041 and 881051. Starting the same
   three registered candidates from scratch under `_002` would train them twice and hand the next reader
   two outcomes per candidate to choose between. That is the failure mode CC-03 exists to prevent.
2. The recovery path is r1's own resume: `runs/training/d1_pool1_seed881031_20260928_001/checkpoints/
   step_001000` exists, so `run_d1_deepline_arm_20260928.py` skips re-screening, recomputes the same w1,
   accepts again, and the trainer's resume branch deletes the recovery-probe `STOP` before preflight.
   The operator gesture for that is `恢复D1.bat`, and it is the cheapest correct continuation of the
   registered protocol.
3. The blocked state that caused `resume_error` for 881031 is the DT-09 stale-report defect plus
   whatever contention existed at that moment. Until DT-09 is fixed, **any accepted seed can be lost the
   same way and recorded as a failure**, which is why 881031's loss matters more than its elapsed seconds.
4. r2 stays exactly what it is: prepared, tested, not launched, and now scoped to the candidates r1
   cannot finish — or to a fresh revision after this pool resolves. Its `_002` naming keeps it from
   colliding with whatever r1 produces.

Consequence for the record, stated before it can be misread: if r1 finishes this pool in the current
state, its `pool_verdict` will summarise a pool of three accepted-or-discarded screens and zero
delivered models. Under the adopted CC-03 vocabulary the honest reading is *screened, delivery
unresolved* — not "the deep-band profile failed", and not `delivered_count: 0, primary_gate_met: false`
as a scientific result.

