# Recovery playbook (doastra)

Use when a stage fails, an interrupted run must be resumed, or you inherit a半成品 state. Act in order.

## Step 0 — Freeze the scene
1. Delete nothing. Half-built records, old logs, `status.json`/`heartbeat.json`, `attempts/*.json`, and lock files are evidence.
2. Check processes. A live training/compute process is not to be killed — only observe. Do not delete a lock, `STOP`, or `manifest.json` to "clean up."
3. Read state: the run's `manifest.json` (what was frozen), `status.json`/`heartbeat.json` (last attempt/stage), `state.json` (N9 budget/children/coordinator pid).

Common mistake: re-running immediately. A restart with no root cause is a dice roll and can pollute the scene.

## Step 1 — Locate and classify
1. Read the run's `manifest.json` + log tail + any `gate.json` / `attempts/*.json`.
2. Classify:
   - **Integration gap** (code never ran end-to-end) → do the nano/smoke rehearsal first, then fix code.
   - **Transient** (OOM / driver / window closed) → bounded L1 retry; prefer `--start-detached` so a closed window cannot kill the coordinator.
   - **Config/data drift** (inputs changed vs the frozen identity) → not a retry; fix the plan/inputs. `verify` rejects a mismatched identity.
3. If a `STOP` marker is present and the coordinator is genuinely dead, removing the marker is part of a deliberate resume, not a bypass. Confirm the owner is provably gone first (`process_alive` false).

## Step 2 — Resume decision table
| Situation | Action |
|---|---|
| Process alive (lock owner alive / GPU busy) | Do nothing destructive; observe. No second coordinator, no lock removal, no hot code edit. |
| Process exited, inputs unchanged | Resume the **same pinned run** through its entrypoint (`run.ps1 ... --run` or N9 resume). Committed units are skipped; missing units are recomputed; `verify` re-checks every gate. |
| Inputs changed (config/code/resources differ from `manifest.json`) | Refuse to pass it off as the same run. Fix the plan or start a new frozen experiment. |
| Budget exhausted | Stop. Do not extend by editing files/hashes. |
| Low/low-quality result | Keep it. Continue per the pre-registered next step; no silent retry/seed swap. |

## Step 3 — Worked case (real): N9 formal campaign window-close
- Frozen formal run `runs/n9_spatial_response_5703c375964a` started and was interrupted when its launch window was closed: one cell gated (PASS 17/100), the second halted at 78/100 committed records.
- Resume is admissible and is validated against every gate; committed records are kept, no duplicates, intra-cell continuation is real (a cell stopped at 10/20 was carried to 20 in the development rehearsal).
- The `--start-detached` launcher hardening that would have survived a window-close exists, is tested, and is preserved — but it was **deliberately not applied** to the frozen run, because it would invalidate the frozen identity. This is the rule in action: do not "fix" a live run by changing its identity.
- The dedicated pause/resume **recovery probe** exists but has not run on the GPU; it proceeds only under its own applicable authorization.

## Step 4 — Handoff (so a no-context agent can act)
Write, beside the project's designated incident/handoff location, a package containing: symptom (error class + exit code + verbatim message), chain state (which cells/stages PASS with `run_id` vs failed vs deferred), root cause (or "pending + excluded"), evidence (absolute log path + line numbers + relevant file paths), suggested repair, the **exact re-entry command** (which units auto-skip), and attempts so far. Standard: a no-context agent reading only this package must know the next action.

## Step 5 — Repair + defense
- Fix code/config with a test; record an F entry (problem → method → old-code reproduction proof → test).
- Ask what gate check would catch this in minutes instead of hours, and add it.
- If the fix touches any stage script, run nano/smoke first; full chain green before re-entering a long campaign.
- Idempotent re-entry: PASSed units are reused by manifest-run_id; a redone unit's downstream is marked dirty (its input is no longer the accepted one) and rerun as needed. Never write into an old run directory for a new attempt.

## Escalate to the user when
- Retry budget for a leg is exhausted (config/data errors: 0 retries); or the action needs out-of-scope permission (killing another owner's process, deleting another owner's files); or disk/RAM is below safe floor with degrade paths used up; or you see suspicious signs (products modified by an unknown source, two owners at once, state file contradicting disk facts) — reach out, do not overwrite.
