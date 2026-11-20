# N5 manual launch package: nested demonstration-dose ladder under the frozen recipe

## Decision and scientific scope

N3 completed at 2026-09-17 10:55:52 UTC: two home demonstrations are fitted well (final train probe L1 ~0.08) yet closed-loop home success stays low (5/39 and 3/39). N4 completed at 2026-09-17 13:07:48 UTC: crossing WHICH two home demonstrations (three disjoint cohorts) with two optimizer seeds gives final successes of 1,2 / 2,0 / 2,0 out of 40 (7/240 pooled), all classified evidence_below_threshold; cohort membership has no detectable effect at this scale.

N5 therefore manipulates the remaining dose factor: HOW MANY home demonstrations. Four nested arms take prefixes of the lexicographically sorted home train IDs at sizes 2, 4, 8 and 24 (24 is the full home train split; one home demonstration is reserved as the independent validation sample). No arm is selected by any evaluation outcome. The size-2 arm is exactly N4 cohort c0, giving a cross-run consistency reference. Each arm crosses optimizer seeds 3101 and 3102, yielding eight students.

Because updates are fixed at 1000 while the dataset grows, effective epochs shrink with dose. N5 is a fixed-compute dose-response, not an epochs-matched one; this is stated in the frozen report interpretation. No Diffusion retraining, acquisition algorithm, representation change or second task is included.

## Frozen protocol

- Config: `configs/n5.json`, schema `n5-dose-response-v1`.
- 33 nodes: one CPU audit plus 8 x (train, fit probes, initial evaluation, final evaluation).
- Eight ACT training runs, 1000 updates each, registered recipe, checkpoints every 100 updates. Report initial and FINAL checkpoint only; no rollout-driven model selection.
- A0, home only, development seeds 84000–84039 shared by all runs (within-subject comparison); 16 x 40 = 640 planned evaluations. Prior campaign/N2/N3/N4 job files and expert seeds are checked for overlap (audited clean on 2026-09-17).
- Report raw dose-by-seed fitting/validation and success/valid counts. Descriptive only: no automatic significance or equivalence claim from two seeds per arm. No automatic N6 or expansion after completion.
- Total active budget 8 cumulative hours; each training run capped at 3 hours, each evaluation at 1 hour. Initial disk guard requires 48 GiB free (about 6 GiB of checkpoints per student, 8 students).

## Parallel schedule

GPU discipline is unchanged: audit, training and fitting probes run strictly serially, one at a time. Evaluation nodes carry no cross-dependencies and write to isolated per-node directories, so up to `eval_workers = 2` evaluations run concurrently while the GPU slot pipelines the next training. The scheduler (`next_launches` in `scripts/n5_pipeline.py`) is a pure function covered by unit tests; the coordinator records all live children (pid + creation time) in `state.json`. A parallel rehearsal measured three nodes running simultaneously (one training plus two evaluations) with both CUDA contexts healthy and identical gates.

## Operations

Start/resume by double-clicking `发车N5.bat` — either the copy on the Desktop or the one in the project root. Pause with `暂停N5.bat`. Reopen the read-only monitor using `查看N5.bat`; Q closes the monitor only. Output is `runs/n5_dose_response/`.

Explorer -> wscript -> PowerShell -> `scripts/run.ps1` supplies the contained environment (n5 / n5-monitor commands). It does not depend on a chat session remaining open. Windows sleep, reboot and power loss are not uninterrupted execution.

One coordinator owns top-level state and the existing ProjectLock. Child nodes own their node artifacts. CPU source/cache audit uses two threads; GPU training, fitting probes, inference and rendering remain serial. The N5 monitor adds coloured states, per-arm progress bars, a live dose-response panel and N3/N4 reference rows; `run.ps1 n5-monitor --snapshot` prints the full view. No new watchdog or global state schema replaces existing project operations.

## Pause and recovery

- Explicit resume first checks lock, frozen config/code/resources/input identity and child pid plus creation time for ALL live children, then cumulative budget, then storage. Only afterwards may it clear STOP.
- Nodes already committed by an earlier coordinator are verified once and never re-executed; the resume that follows a pause reuses them.
- Training pauses at an optimizer boundary and saves state; evaluation stops after the current episode. CPU audit and fitting finish their bounded unit. With two evaluations in flight a pause request drains both before the coordinator reports PAUSED.
- A duplicate launch while the coordinator is alive is rejected by the project lock (verified: the second process exits with `Paused: Active campaign lock`).
- Unclean coordinator death conservatively charges the unaccounted interval, including downtime. A surviving child blocks restart. Do not delete locks or edit state to bypass this.
- Per-attempt logs and checkpoints are preserved; failed nodes stop downstream execution. The small spawn-to-child-identity persistence crash window inherited from N3/N4 remains; no fault-tolerant service guarantee is claimed.

## Acceptance

N5 launched manually on 2026-09-17 22:57 China time and reached COMPLETE at 2026-09-18 07:17 China time: 33/33 nodes, all gates PASS, 1.60 active hours against the 8-hour cap, `eval_workers = 2` in effect. Raw results are in `runs/n5_dose_response/report.json`; interpretation below is descriptive only.

Formal-launch history and rehearsals:

- Preflight PASS after the final code state: 33 nodes, nested arm construction verified, evaluation-seed collision audit clean, cache integrity verified.
- Unit tests: 17 new N5 tests PASS (config pinning, nested arm construction, dependency plan, scheduler slots, budget accounting, multi-child liveness). Full regression suite: 96 tests, 0 failures/errors under the `run.ps1 test` environment.
- Parallel rehearsal COMPLETE at `.runtime/n5_rehearsal` (workspace since pruned to reclaim disk): 9/9 nodes PASS with three nodes observed running concurrently (one training plus two evaluations).
- Interruption acceptance (driver-driven): duplicate launch rejected by the project lock; STOP at a work boundary produced PAUSED with saved state; resume recomputed identity, reused committed nodes and reached COMPLETE with a monotonic cumulative budget (4.5 s -> 119.4 s). Two real defects were found and fixed by this sequence: manifest integer arm keys broke resume identity comparison, and resume initially re-executed already-committed nodes.
- Disk guard: the first manual launch attempt at 21:57 China time aborted silently because only 31.4 GiB was free against the original 48 GiB reserve. The checkpoint interval was raised to 500 updates (the experiment only consumes the initial and final checkpoints) and the reserve lowered to 24 GiB; the guard then passed.
- Post-run cleanup (user-confirmed): all checkpoints except each student's initial (`step_000000`) and final (`step_001000`) were removed after the report was written, together with earlier rehearsal workspaces and the smoke/pilot runs. Evidence (episodes, traces, gates, logs, manifests) is intact.

Full 1000-update N5 runtime is not measured. N4 (six students, 480 episodes) took 1.49 active hours; N5 (eight students, 640 episodes) is expected at roughly 2.5–3 hours, subject to source checking, disk writes and contention. Eight hours is a stop budget, not a promised completion time.

## Git and provenance

This commit archives N4 evidence (runs/n4_cohort_crossing: manifests, gates, heartbeats, logs, evaluation records, episodes and traces; checkpoints excluded by the existing `.gitignore`; about 36 GiB of N4 model/checkpoint files remain local, so Git alone is not a full model backup). N5 contains no formal results until manually launched. Historical COMPLETE runs and reports are preserved unchanged.
