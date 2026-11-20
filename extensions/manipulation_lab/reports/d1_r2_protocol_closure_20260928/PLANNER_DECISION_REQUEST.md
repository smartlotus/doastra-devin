# Planner decision request — CubePlace D1 pool 1

Raised: 2026-09-29 00:1x (+08) · By: CubePlace Stage04/05/After03-05 executor
Status: **work stopped at the user's instruction; nothing is launched.** Local commit `988132a51`, no push.
Read with: `AFTER03_05_CUBEPLACE_RECEIPT.json`, `ADJUDICATION_UPDATE_20260928T2328.md`,
`plans/20260928_d1_deepline/D1_R2_PROTOCOL_ADDENDUM_20260928.md`.

## Why the planned next step no longer applies

`NEXT_AFTER_03_05.md` §72 said: after the amendment, ownership and cost are settled, propose
`Launch_D1_Pool1_R2.bat` for pool 1. That assumed §65's re-read would still find zero outcomes. It did
not: between 23:25 and 00:02 the live r1 driver trained three registered candidates and delivered none,
then was cut short. A wholesale r2 retarget would now train two already-accepted seeds a second time, so
the plan's own anti-duplication rule (CC-03) blocks its own next step. That contradiction is the reason
this is a planner question rather than an engineering one.

## Ground already settled — no decision needed here

Adopted in the addendum and implemented with tests: CC-02 correlated windows and one-dataset seed
groups; CC-03 validity prerequisite; CC-04 five separated fields with **no** new dx-pass requirement;
CC-08 waiting/compute/unknown categories and finite bounded waits; §68 interpreter-path artifact
classified without weakening the exclusive check; §69 budgets bound and the 19 historical attempts
preserved as engineering cost. `runtime.py` and every frozen input are byte-unchanged.

## Decision 1 — which execution identity carries the two accepted seeds

Facts: 881031 accepted at `w1 = 0.247449`, checkpoint `step_001000`, abandoned by `resume_error`;
881051 accepted at `w1 = 0.261252`, progressed to `step_009250` with `progress.status = FAILED` after
1963.5 s active, 1500 updates short of target; 881041 discarded at `w1 = 0.409102` — a legitimate
scientific rejection; 881001/881011/881021 never screened (two contention exhaustions, one worker-lock
refusal).

| Option | Cost | What the verdict means later |
|---|---|---|
| A. resume r1's `_001` identities (`恢复D1.bat`) | ~750 s active to finish 881031, ~820 s for 881051, by the measured 55-164 ms/update range | one identity per candidate, the registered protocol finished as written; DT-09 still live in r1, so an accepted seed can again be lost as `resume_error` |
| B. r2 only for the three never-screened seeds | ~3 × 54 s screening plus whatever it accepts | the pool becomes mixed-identity: three `_002` candidates and two `_001` candidates in one registered six; the verdict must name per-candidate identity or it is not auditable |
| C. r2 for all six, fresh | ~6 × 54 s + delivery of every accept, and it re-trains two accepted seeds | two observations per registered candidate with no preregistered rule for which counts. **Not recommended**: this is the failure mode the adopted CC-03 exists to prevent |

My read, offered not imposed: A for the accepted seeds, and B only if the planner explicitly accepts a
mixed-identity pool with per-candidate identity recorded. C should be refused on protocol grounds.

## Decision 2 — how launch-4's truncated record is treated

Launch 4 wrote no `pool_verdict`. The only evidence that 881051 failed at step_009250 is in
`runs/training/d1_pool1_seed881051_20260928_001/progress.json`; `DECISION_LOG.json` stops at
`screened` for that seed. The planner should decide whether a pool whose terminating event was never
logged may be resumed forward (my assumption in option A) or must be re-opened as a new revision group.
This is not a defect I can settle from code: both readings are internally consistent.

## Decision 3 — who owns the DT-09 fix, and whether the r1 side gets it

DT-09: the trainer writes `run/STOP {"reason":"training recovery probe"}` at `--pause-after`
(`learning.py:674-675`) and leaves a `PAUSED / steps 1000` report; the r1 driver judges the final
resume from that stale report while ignoring its return code
(`run_d1_deepline_arm_20260928.py:147-152`). r2 is closed against it (`training_report_final`, tested
against the real report on disk). Fixing r1 means editing live-source, which its owner must schedule at
a run boundary — I neither edited it nor launched anything that would. If Decision 1 goes to A, r1's
resume path is exposed to DT-09 again, so 1 and 3 are coupled.

## Decision 4 — §68: apply, or keep classifying around it

The precision fix (scan argv[1:], not the interpreter path) is a one-line change plus an optional
basis report, specified in `RUNTIME_OWNER_PATCH_PROPOSAL.md` with its identity consequence: new runtime
bytes, so authorisations bound to `ce5b41ae77f04fd7…` must be invalidated rather than inherited. r2
currently works around the artifact by classifying and stopping honestly. Either is defensible; leaving
it unaddressed means every resident driver process silently starves every other `manipulation_lab` run.

## Also worth a line from the planner, not an action item

- **Co-residency cost.** 881051 measured ~164 ms per update while another track was resident, against
  53.8 ms median from 27 exclusive runs. Pool estimates in `RESOURCE_AND_COST_SPEC.json` are optimistic
  whenever two tracks coexist, and a 2700 s `max_seconds` budget is consumed by waiting-as-compute at
  that rate. One sample, recorded not generalised.
- **The arm's status sentence, for reuse:** the rule v3 screen is now demonstrated to work on real D1
  candidates with both branches occurring as registered; the delivery path (resume → home evaluation →
  diagnostics) has never completed once, so no home-gate, dx or lifted statement about D1 is available.
- Not reopened, by instruction: H8, C7, N9, and the S0/S1/S2 outcomes. The old
  "method ceiling confirmed" framing is corrected going forward in the addendum, not by editing
  historical reports.

## Re-entry steps, exact

1. `cd C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab`
2. `PYTHONPATH=src ./.venv-train/Scripts/python.exe -m pytest tests/test_d1_execution_r2.py -q` → expect
   99 passed; `… -m pytest tests/ -q` → 244 passed **only while no live worker holds `.runtime/worker.lock`**;
   12 shared-`.runtime` tests in `test_operator.py` / `test_recovery.py` fail closed during a live run,
   which is correct behaviour.
3. Read `AFTER03_05_CUBEPLACE_RECEIPT.json` → `pool1_end_state` for the current truth. The r1 log stays
   **unstaged on purpose** — it belongs to its run owner.
4. Nothing is pending on my side. GPU authorisation, and the identity decision above, are the gates.
