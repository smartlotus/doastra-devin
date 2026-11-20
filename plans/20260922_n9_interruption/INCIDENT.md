# N9 formal campaign interruption and launcher hardening

Recorded 2026-09-22. Facts below come from the run directory, the supervisor records and commands
re-run against them; the two refusal mechanisms were reproduced, not inferred. This document
authorises no rollout, freeze, launch or resume.

## What stopped, and where

| Item | Value | Evidence |
|---|---|---|
| Run | `runs/n9_spatial_response_5703c375964a` | `matrix_digest 5703c375964a…`, 78 cells, 7,800 episodes, `identity n9-spatial-response-d24-six-frozen-checkpoints` |
| Disposition | 1 cell gated, 1 cell halted mid-flight, 76 never started | `eval9_act_d24_3101_home/gate.json` = PASS 17/100; `eval9_act_d24_3102_home` holds 78 of 100 episodes, no `gate.json`, no `elapsed.json` |
| Last progress | 17:33:12 local, batch 78/100, tick 790/1000 | cell `heartbeat.json` + `progress.json` |
| Processes | supervisor 56988, coordinator 63064, cell child 70816 all gone | `process_alive` on the recorded pid+creation-time pairs returns False for each |
| Cause of exit | external termination of the whole process tree, not a Python error | `supervisor.log` 0 bytes, `07_FORMAL_EVALUATION.log` 0 bytes, `status.json` carries no `error`, no `finally` ran (`elapsed.json` absent), no traceback in the cell log, machine never rebooted (last boot 09-19) |
| Budget | 0.27 h accounted (977.157 s); the meter reads 3.2 h and rises | `state.json` against `budget_used()` |
| Remaining work | ~53 h of the 72 h cap | `05_PREFLIGHT.log`: `estimated_active_hours 53.062644`, `budget_hours 72` |

Nothing was lost that had already committed: every one of the 178 records still hashes, and the
re-verification of the completed cell is what `evaluate_cell` does before it returns a stored gate.

## Why relaunching it looked impossible

1. `发车N9.bat` (Start) is now permanently refused while that run holds a `state.json`:
   `n9_operations.py` raises before it spawns anything. Only Resume is admissible. The refusal did
   not name the run or the entry, so the operator saw a dead end rather than a redirect.
2. The monitor reported `phase FORMAL_EVALUATION` with `supervisor False coordinator False worker False`,
   i.e. a running label for a run with no live process.
3. `docs/N9_RUNTIME_DESIGN.md` told the operator that closing the window does not affect the research
   processes, and `scripts/n9_monitor.py` repeated it in its footer. Both are false for the frozen
   code: `dispatch()` starts the supervisor with `CREATE_NO_WINDOW`, which inherits the calling
   console, so closing the window that pressed F terminates supervisor, coordinator and rollout child
   together. That is the mechanism of this interruption.
4. `budget_used()` extrapolates while `state.json.active_since` stays armed. A hard kill never disarms
   it, so the campaign's active-hours cap drains during an outage at 24 h per day. This run reached
   3.2 h of a 72 h cap with 0.27 h of compute, and 69.3 h of idle time would have made it permanently
   unresumable. The one-time conservative charge at recovery is designed and tested; unbounded
   growth while nothing runs is not.
5. `暂停N9.bat` writes `STOP` into `.runtime/n9_intracell_control/` unconditionally, and Resume only
   clears the project-root marker. Reproduced here: with that marker present, the launch-time
   acceptance check refuses with `intra-cell recovery evidence refused: the recovery marker is still
   set after claimed completion`, and removing it makes the same check pass again. Because every
   launch and every resume re-derives that acceptance, one stray pause press would have refused this
   frozen matrix forever.
6. `.runtime/retired_locks/n9_63064_verified_dead_*.json` exists from 17:38 and is read by no code
   (`retired_locks` appears nowhere in `scripts/`, `src/` or `tests/`). `ProjectLock` already reclaims
   a dead lock by itself, so the file records manual surgery rather than a mechanism, and the real
   lock state is `.runtime/campaign.lock`, now absent.

## Verification of the current gates (read-only)

Re-run against the live tree: `validate` ok, `formal_run` ok, `require_frozen` **PASS**,
`verify_recovery_acceptance` **PASS**, both recorded identities provably dead, `Controller.active()`
False, `ensure_committed()` = `3e0c63bff`, GPU idle, no `campaign.lock`, no `STOP`, `cap_spent` False,
1 cell with a gate, 78/100 episodes in the halted cell. So Resume is admissible: 22 remaining
rollouts in cell 2, then 76 cells.

## The constraint that governs any launcher change

`require_frozen` re-hashes the 16-file runtime import closure recorded in `frozen_protocol.json`, and
that set contains `scripts/n9_spatial_eval.py` and `scripts/n9_operations.py` themselves. Editing the
launcher therefore invalidates the run it launches, and the refusal says so: *the N9 runtime source
changed since the freeze … re-freeze, or revert the files named*. Two properties of this repository
make "revert" more exact than it sounds:

* `file_hash` reads bytes, and these files carry mixed line endings (1,657 CRLF plus 248 bare LF in
  the launcher), so the recorded digest is neither the pure-LF nor the pure-CRLF form of the blob.
* A fresh `git checkout-index` of the same commit reproduces only 1 of 9 sampled frozen closure files,
  because `core.autocrlf=true` re-smudges everything to CRLF. Any `git checkout`/`switch`/`stash`
  over those paths would break the freeze gate by line endings alone.

A hardened launcher can therefore never run the matrix that was frozen against the unhardened one.
The two are mutually exclusive by design, and which one goes first is an operator decision, not an
implementation detail.

## What was hardened, and how it is preserved

The fix is implemented and was green against the real run; it is **not applied to the working tree**,
because applying it closes the door on resuming this frozen campaign.

| Change | File | Effect |
|---|---|---|
| `DETACHED_FLAGS` = `DETACHED_PROCESS` + `CREATE_NEW_PROCESS_GROUP`, used for the supervisor and for every `phase()` child | `scripts/n9_operations.py` | closing or losing the initiating window can no longer terminate the campaign; the monitor's claim becomes true |
| `coordinator_dead()`, `unaccounted_downtime()`, `budget_used()` armed only by a live coordinator | `scripts/n9_spatial_eval.py` | an outage stops draining the active-hours cap; the conservative one-time charge at recovery is untouched, so no budget is widened |
| recovery ticket now records the stale status it found, the halted cell, its progress and the downtime charged | `scripts/n9_spatial_eval.py` | an interrupted run explains itself instead of leaving `RUNNING` as the only clue |
| Start refusal names the run path and the Resume entry | `scripts/n9_operations.py` | the dead-end button becomes a redirect; it still refuses, and still spawns nothing |
| probe `STOP` written only while that probe is live | `scripts/n9_operations.py` | removes the permanent-refusal landmine without weakening `verify_complete` |
| `phase_of()` plus an `INTERRUPTED` line showing the downtime a resume will still charge | `scripts/n9_monitor.py` | the operator sees "nothing is running, press R" instead of a stale phase name |

Eight tests in `InterruptionTests` (`tests/test_n9_operations.py`) cover each row; all eight failed
before the change and passed after it, with the module's twelve pre-existing tests green throughout.
`n9_monitor.py --snapshot` against the real halted run rendered `phase INTERRUPTED`, `active
0.27/72 h` and the pending-downtime figure.

Re-entry for the hardened code: `git apply .runtime/tmp/n9_launcher_hardening.patch` (verified to
apply cleanly against the restored tree), or copy the byte-exact files archived with their hashes in
`.runtime/n9_hardening/MANIFEST.json`.

## Honest state of the tree

This section described the incident session, which ended with the hardening prepared but **not**
installed, and the four touched files restored byte-for-byte (`drift after restore: NONE`,
`require_frozen` PASS, `verify_recovery_acceptance` PASS, pristine `test_n9_operations.py` 12/12).

That has since changed. A second session installed the archived hardened files and committed them as
`95fa737b5` at 21:04 — see
[reports/n9_interruption_resolution_20260922/RESOLUTION.md](../../reports/n9_interruption_resolution_20260922/RESOLUTION.md)
for what it applied, and [READINESS.md](READINESS.md) for the present gate state, the memory/OOM
investigation and the exact re-entry commands for either door. As of that audit the working tree
carries the hardened runtime, so **both** the formal Start and the Resume of
`runs/n9_spatial_response_5703c375964a` are refused by design until the operator picks a door.

