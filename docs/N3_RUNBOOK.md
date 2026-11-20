# N3 bounded learning calibration — manual launch package

## Scope and status

Prepared on 2026-09-17. This is a new diagnostic experiment, not a continuation or replacement of the COMPLETE N2/student results. Formal N3 has NOT been launched. Engineering rehearsals remain under `.runtime/n3_*`; their low-budget outputs are not scientific results.

Authoritative protocol: `configs/n3.json`. The nine-node plan is: CPU evidence audit; for each of optimizer seeds 1101 and 1102, train, fitting probes, initial checkpoint home evaluation, final checkpoint home evaluation. N4 is disabled.

- Use the first two lexicographically sorted home training IDs from the frozen student bundle. Selection does not use N2 outcomes. IDs are frozen in the N3 manifest.
- Retain existing training-only normalization and the independent home validation trajectory. No new demonstration collection.
- Two independent optimizer runs, each 1000 updates; registered ACT recipe otherwise unchanged, checkpoint every 100 updates. Always compare initial against FINAL checkpoint; no rollout-driven checkpoint selection.
- Fit probes sample four fixed observation times per trajectory. Report normalized L1 on training and validation separately. This is not exhaustive proof that every trajectory is fitted.
- A0 only, home only, development seeds 82000–82039, shared across models/checkpoints: 160 planned evaluation episodes total. Source job files and expert seeds are checked for collisions before launching.
- These are two optimizer replicates of ONE two-demonstration cohort, not independent demonstration cohorts. N3/N2 development results cannot be relabeled independent test confirmation.
- No statistical superiority or learning-success threshold is invented. Low success does not trigger automatic retraining. Report descriptively; interpret model fitting, validation and closed-loop behavior separately.

## Operations alignment

Existing `scripts/run.ps1` supplies the contained environment. `scripts/n3_pipeline.py` is the sole coordinator and run-state writer. Child stages own only their node outputs. Existing ProjectLock and ROOT/STOP are reused; no competing global state machine or watchdog is added.

CPU source-to-cache checks use two threads; GPU training/inference/rendering remains serial as required by `OPS_PIPELINE_PROFILE.md`. This does NOT reuse N2's two simultaneous GPU workers. No parallel speedup or bitwise cross-process equivalence is claimed.

The frozen manifest binds config, source bundle/data/cache files, prerequisite job/terminal files, model/environment resources and relevant code. Resuming refuses identity drift. Source runs are read-only.

## User controls

- Start/resume: double-click `发车N3.bat` from Windows Explorer.
- Pause: double-click `暂停N3.bat`. It checks the exact N3 coordinator identity before writing STOP. Training saves at optimizer boundaries; evaluation stops after the current episode. A short CPU audit/fit stage finishes its bounded unit first.
- Monitor/reopen: double-click `查看N3.bat`. `Q` closes ONLY the monitor.
- Default formal output: `runs/n3_learning_calibration/`.

The launcher uses Explorer -> wscript -> PowerShell -> run.ps1. When started manually from Explorer, it does not rely on a running ZCode session. The launch wiring is implemented, but closing/restarting the actual ZCode application was NOT part of the current acceptance test. Sleeping, rebooting or powering off Windows is not supported as uninterrupted execution; resume verifies persisted artifacts afterwards.

The launcher opens an N3-specific read-only TUI directly. It shows node states, update/episode counts, valid-success totals, active budget, current stage and recent log lines. No automatic ETA is shown: N3's full 1000-update recipe has not been timed here. Legacy TUI R is not the N3 resume entrypoint; use the N3 launcher.

## Protection and recovery

- One project lock prevents duplicate coordinators. Resume checks persisted child pid AND creation time; a surviving child blocks duplicate GPU work.
- STOP is cleared only after acquiring the lock, validating identity and checking remaining budget, on explicit launch/resume.
- Active execution cap: 8 hours across resumes (not 8 hours per restart); training caps 2h per run, evaluation caps 0.5h per node.
- Total-cap enforcement requests STOP; completion of the current optimizer/episode/CPU unit may exceed the cap slightly. It is NOT a hard process-kill deadline.
- After an unclean coordinator death, the unaccounted wall-clock interval is charged conservatively; downtime can exhaust budget. Never edit state to extend it.
- Logs are append-by-attempt, committed episodes/checkpoints are reused after verification. Failures stop downstream stages.
- Unexpected live orphan: inspect the recorded child identity and logs; do not delete locks or launch another worker. If budget or identities disagree, preserve results and resolve explicitly.
- A small spawn-to-child-identity persistence crash window remains; this is not a fault-tolerant job service or a power-loss guarantee.

## Acceptance actually performed

1. Real initial smoke: audit, 2 optimizer updates, fitting probes and two evaluations of 1 episode x 3 steps; COMPLETE.
2. Integrated test: pause on entering training saved step 0; resume completed; heartbeat changed; concurrent second launch refused; monitor snapshot rendered; no remaining coordinator/child/project lock/GPU compute processes. This did not prove a nonzero-step pause roundtrip.
3. Final-code real rehearsal `.runtime/n3_final_03`: all five reduced nodes COMPLETE.
4. Test suite: 74 tests, 70 passed, 4 existing opt-in integration tests skipped. Includes child identity, recovery-path blocking, cumulative budget, drift rejection and ready-state monitor checks.

Acceptance evidence is copied into `reports/n3_preparation_20260917/`. The tests do not establish that the student learns, that a full run finishes within 8h, or that all physical observation/action timing assumptions are correct.

## Scientific interpretation after completion

Poor fitting on the selected two demonstrations suggests further inspection of training/optimization; low training error with poor home rollout suggests a closed-loop or distribution problem. With only two optimizer replicates, use these as diagnostic directions, not causal proof. No automatic N4 extension, new data collection, hardware operation or Git publication is performed by the runtime.
