# Runtime handoff — CubePlace D1 pool 1 (live r1 driver)

From: Stage04 executor (task sheet `04_CUBEPLACE_TECHNICAL_REPAIR.md`)
To: the owner of the running D1 pool-1 driver
Time of observation: 2026-09-28 20:41 → 21:35 (+08), git HEAD `08854a2b1`
**Severity: the pool is currently invalidating itself, one candidate at a time, with no user
decision involved.** Nothing here was stopped, restarted, patched or deleted.

## What is live

| pid | since | what |
|---|---|---|
| 33268 → 33720 | 16:43:21 | `scripts/run_d1_deepline_arm_20260928.py d1_pool1` (venv launcher → so101 base interpreter; one driver, not two) |
| 32284 → 41388 | 20:41:37–~20:46 | one `manipulation_lab train --config configs/d1_pool1_seed881011_20260928_001.json … --pause-after 1000` attempt; exited, no run directory created |
| 17700 | 16:36:53 | the other track's `scripts/l1_visual_shift_eval_all.py` runner — this is the blocker |
| 31348 (20:35) → 31784 (21:03) | rolling | its current `l1_visual_shift_eval.py` child, holding the GPU |

Driver CPU time between two samples 20 s apart: 0.03 s and 1.73 s total. It is idle inside
`run_cli`'s 30-second sleep loop, not working.

## What is happening, precisely

`runtime.preflight(render=True, scope="shared_project")` builds a `research` list from the command
lines of every python process it can see, excluding only itself and its parents, and refuses if that
list is non-empty (`src/manipulation_lab/runtime.py:109-112`). `is_observer` whitelists only
`manipulation_lab` monitor-style actions and `spatial tui|status` (`:39-42`). A long-lived sibling
runner whose command contains `eval` therefore blocks D1 **for as long as that process exists, not
merely while it uses the GPU.**

Consequences, in order:

1. Every D1 screening attempt burns full CPU setup first: dataset bundle verification
   (`learning.py:224/248`, 162 MB cohort), `require_dedicated_gpu` (`:282`), then refusal at
   `:333`. Roughly 20-40 s of real work per retry.
2. 240 retries ≈ 2-3 hours per candidate. Observed once: 881001 queueing from 16:43:21 to a
   `screen_error` record at 19:51.
3. The candidate is then `continue`d past, and the pool verdict is computed over whatever that
   launch delivered — so a launch that delivers nothing records `primary_gate_met=false` as if it
   were a scientific outcome. Three such `pool_verdict` records already exist in the log.
4. At the current contention rate, pool 1 will reach its end-of-log verdict with 0-1 candidates and
   no trained policy, having consumed roughly 12-18 hours of wall clock on the remaining four.

Nuance that matters for your decision: because the screening guard is
`if not (run_dir/'checkpoints/step_001000').exists()` (`:115`), a later relaunch **does** retry
881001 and 881011. "Dropped" here means dropped by this launch, and each re-drop costs hours again.
Nothing is permanently lost; what is being lost is wall clock and the meaning of the recorded
verdicts.

## Decision points, cheapest first

1. **Do nothing and let the other track finish.** Correct if `l1_visual_shift_eval_all.py` still has
   a bounded number of cells left. When it exits, D1's next retry succeeds. Verify with the read-only
   commands in `EXACT_COMMANDS.md` §1 rather than assuming from a report.
2. **Pause pool 1 and wait for a clean window.** Use `暂停D1.bat`. Understand the latency: the r1
   driver checks the STOP marker only at seed boundaries, before the second window and before the
   final resume (`:107`, `:131`, `:143`) — **not inside `run_cli`'s retry loop**, so a pause
   requested mid-queue takes effect about three hours later. If you need an immediate stop, the
   honest options are to stop the driver process yourself (it is yours, not mine) or to accept the
   delay.
3. **Stop mixing the two tracks on one GPU without a queue.** The keyword scan is the project's
   GPU-serial discipline; the fix is scheduling, not weakening the check. Do not edit
   `runtime.preflight`, do not raise the retry budget, do not clear a lock to let D1 in.
4. **If pool 1 is relaunched, do it under r2** once the two protocol questions in
   `D1_REVISION_PROPOSAL.md` are answered, because r2 (a) records a resource block as
   attempt-not-consumed and stops the pool at the budget instead of quietly discarding candidates,
   (b) checks the STOP marker on every retry, and (c) refuses a missing or invalid config before any
   subprocess starts.

## Fixes you can apply to r1 later, when no run depends on it

Not applied here — the file is live source and its identity is evidence. Line numbers are the
current r1 (`4592bcd9f139176d…`):

- `:162` `diagnostic_gate(seed, ROOT / "reports/d1_deepline_20260928")` → pass the **pool**
  directory that `:160` writes into. As written, every D1 dx gate is permanently `pending_analysis`.
- `:154` and `:164` `runs/evaluation/d1_{pool_name}_…` → drop the extra `d1_`; this is the only
  remaining doubled-prefix construction, and it hides home evaluations from the single-prefix
  monitor spec.
- `:154` `evaluate` and `:157` diagnostics results are bound and never inspected → check
  `returncode` and the artifacts, or reuse `d1_execution.stage_outcome`.
- `:166-167` home counting from `ep_dir.iterdir()` → replace with
  `d1_execution.read_home_outcome` (or `evaluation.eval_report`), which pins the manifest identity,
  the four expected reset seeds and the exact episode key set, and rejects `.pending-*` leftovers
  instead of raising `FileNotFoundError` and killing the pool.
- `:68-82` `clear_stale_lock()` → replace with `d1_execution.reclaim_worker_lock` or the existing
  `runtime.archive_dead_worker_lock`. Today a malformed or keyless lock is unlinked, and a
  reused-PID lock is judged by PID number alone through a PowerShell existence probe.
- `:59-65` `window_mean` → stop renumbering steps; pass the raw rows so
  `adjudication.plateau_window_mean`'s missing/duplicate/extra guards actually apply.
- `:49-55` `run_cli` → after 240 attempts it returns the last result with no record of the retries;
  emit a `resource_block` event with `attempt_consumed=false` and stop, rather than falling through
  to `screen_error` at `:119`.
- No `COST_LEDGER.json` and no timestamps anywhere in the log; the predecessor
  `run_strategy_arm_20260927.py:190` already writes one.

## Index and spec updates you own

- `plans/LATEST.md:3-4` "D1 … 等待用户发车" is stale: pool 1 has been running since 16:43:21 and has
  consumed 19 attempts. I did not edit it while your run is live.
- `plans/LATEST.md:7` cites `D1_SPEC_FROZEN.md`, which does not exist and was never tracked.
- `configs/d1_monitor_spec_20260928_001.json` lists training runs only, and only `_20260928_001`.
  **If pool 1 is restarted under r2, the monitor will show nothing** until the spec gains the
  `_002` paths (and ideally the evaluation and diagnostic directories). That is a real cost of the
  new identity and it is yours to accept or amend.

## What this task touched, in full

New files only: `src/manipulation_lab/d1_execution.py`,
`scripts/run_d1_deepline_arm_20260928_r2.py`, `tests/test_d1_execution_r2.py`, and
`reports/d1_technical_repair_20260928/` (this handoff plus the six C01a/C01b artifacts).
No existing file was modified. No process was signalled, no lock or STOP marker created or removed,
no pool relaunched, no GPU work started. `git status` in the lab shows exactly those additions and
the one file your driver is still writing (`reports/d1_deepline_20260928/d1_pool1/DECISION_LOG.json`,
`M`, left uncommitted on purpose).
