# N4 manual launch package: disjoint demonstration subsets crossed with optimizer seeds

## Decision and scientific scope

N3 completed at 2026-09-17 10:55:52 UTC. Final training probes were 0.0796 and 0.0786 normalized L1; validation probes were 0.3594 and 0.3505; home rollout outcomes were 5/39 and 3/39 versus 0/39 for each initial model. These are four-time-point fitting probes, NOT exhaustive trajectory-fit proofs. Low closed-loop performance is not a demonstrated causal mechanism.

This N4 package selects a bounded variant of the first extension in the September 17 plan. It compares disjoint subsets from ONE existing expert collection, not independently collected demonstration cohorts. It explores subset and optimizer-seed sensitivity, rather than proving which factor dominates population variance. No Diffusion retraining, acquisition algorithm, representation change or second task is included.

Three two-demonstration home subsets take sorted home training IDs at indices [0,1], [2,3], [4,5]. No subset is selected by success rate. c0 intentionally reuses N3's two demonstrations; N3 is a historical reference, not another independent replicate. Each subset crosses optimizer seeds 2101 and 2102. Shared normalization uses the existing frozen five-cell training pool; validation is the same independent home validation trajectory. This limits generalization beyond this pool.

## Frozen protocol

- Config: `configs/n4.json`.
- 25 nodes: one CPU audit plus 6 x (train, fit probes, initial evaluation, final evaluation).
- Six ACT training runs, 1000 updates each. Existing recipe; checkpoints every 100 updates. Report initial and FINAL checkpoint only; no rollout-driven model selection.
- A0, home only, development seeds 83000–83039; 12 x 40 = 480 planned evaluations. Prior campaign/N2/N3 job files and expert seeds are checked for overlap.
- Report raw cohort-by-seed fitting/validation and success/valid counts. No automatic significance claim or equivalence claim from six runs; repeated initializations under the same optimizer seed are not additional independent initial models.
- No automatic N5 or expansion after completion. These development data are not a fresh confirmatory test set for post-hoc hypotheses.

## Operations

Start/resume by double-clicking `发车N4.bat` in Windows Explorer. Pause with `暂停N4.bat`. Reopen the read-only monitor using `查看N4.bat`; Q closes the monitor only. Output is `runs/n4_cohort_crossing/`.

Explorer -> wscript -> PowerShell -> `scripts/run.ps1` supplies the contained environment. It does not depend on a chat session remaining open; actual ZCode shutdown was NOT part of this acceptance run. Windows sleep, reboot and power loss are not uninterrupted execution.

One coordinator owns top-level state and the existing ProjectLock. Child nodes own their node artifacts. CPU source/cache audit uses two threads; GPU training, fitting probes, inference and rendering remain serial. TUI shows progress and active budget, with an active-node window on smaller terminals; `run.ps1 n4-monitor --snapshot` prints the full view. No new watchdog or global state schema replaces existing project operations.

## Pause and recovery

- Explicit resume first checks lock, frozen config/code/resources/input identity and child pid plus creation time, then cumulative budget, then storage. Only afterwards may it clear STOP.
- Training pauses at an optimizer boundary and saves state; evaluation stops after the current episode. CPU audit and fitting finish their bounded unit.
- Active budget is 8 cumulative hours, not reset on restart; each training run is capped at 2 hours and each evaluation at 0.5 hours. Budget exhaustion requests STOP, with a possible current-unit overrun; it is not a hard kill deadline.
- Unclean coordinator death conservatively charges the unaccounted interval, including downtime. A surviving child blocks restart. Do not delete locks or edit state to bypass this.
- Initial disk guard requires 42 GiB free (remaining planned checkpoint allowance decreases as this run writes checkpoints), minimum 3 GiB reserve. Old checkpoints are never deleted automatically.
- Per-attempt logs and checkpoints are preserved; failed nodes stop downstream execution. There remains a small spawn-to-child-identity persistence crash window inherited from N3; no fault-tolerant service guarantee is claimed.

## Acceptance

Formal N4 has not launched. Rehearsals remain under `.runtime/` and are not scientific outputs.

- First real reduced run: three subsets, one rehearsal optimizer seed, two updates each, one episode per checkpoint with three-step maximum; 13 nodes COMPLETE.
- Final integrated reduced run: user pause endpoint, step-0 checkpoint persistence, resume, heartbeat refresh, duplicate-launch rejection, monitor snapshot and 13-node completion PASS; no remaining N4 process or project lock.
- This explicitly tests pause before the first update, not nonzero-step optimizer resume equivalence.
- Regression suite: 79 tests; 75 passed, 4 existing opt-in tests skipped. N4 tests cover count/index contracts, disjoint subset assignment, cumulative accounting, pid reuse and GPU/budget restrictions.
- Evidence: `reports/n4_preparation_20260917/`.

Full 1000-update N4 runtime is not measured. N3's completed elapsed run (~half an hour) gives a rough 1.5–2-hour order-of-magnitude expectation for this roughly threefold workload, subject to source checking, disk writes and contention. Eight hours is a stop budget, not a promised completion time.

## Git and provenance

Archive N3 metadata, reports, logs, evaluation records and traces. The existing `.gitignore` excludes oversized checkpoint directories; approximately 12 GiB of N3 model/checkpoint files remain local, so Git alone is not a full model backup. N4 contains no formal results until manually launched. Historical COMPLETE runs and reports are preserved unchanged.
