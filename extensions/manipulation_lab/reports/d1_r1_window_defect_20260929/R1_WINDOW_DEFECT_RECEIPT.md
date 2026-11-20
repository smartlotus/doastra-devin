# R1 window defect — D1 pool 2 stalled at 08:27 with an idle GPU, diagnosed and cleared

Recorded: 2026-09-29 08:5x (+08) · by: the agent the owner asked to continue the stuck CubePlace side track.
Supersedes nothing historical. Reads with `d1_r2_protocol_closure_20260928/PLANNER_DECISION_REQUEST.md`
(DT-09/Decision 1-4 stay open and were not acted on here) and
`plans/20260928_d1_deepline/D1_R2_PROTOCOL_ADDENDUM_20260928.md`.

## Symptom as the owner saw it

`查看D1状态` / `监控D1` showed pool 2 not advancing and `nvidia-smi` reported 0 % utilisation with no
compute process. Observed at 08:31: the only live `manipulation_lab` processes were the two read-only
`sampling-monitor` instances the owner started at 07:55:29. No D1 driver existed. Pool 2's
`DECISION_LOG.json` ended at `screened 882001 w1=0.335792 verdict=pending_second_window` (08:25), while
`runs/training/d1_pool2_seed882001_20260928_001/` had reached `step_002000` and paused at 08:27:17 with
`{"reason":"training recovery probe"}`.

So the pool was not paused by an operator and not starved by contention. **The driver process was gone.**

## Root cause (new defect; named DT-10 to continue the closure sheet's numbering)

`scripts/run_d1_deepline_arm_20260928.py:window_mean()` filtered the checkpoint loss trace by the requested
window and then **renumbered the surviving rows from `start`**, calling
`adj.plateau_window_mean(rows)` **without forwarding `start`/`end`**. `plateau_window_mean` defaults to
`WINDOW_START, WINDOW_END = 751, 1000` (`src/manipulation_lab/adjudication.py:14,25`).

- First window (751-1000): the renumbering happened to land on the default window, so screening worked.
- Second window (1751-2000): rows were labelled 1751..2000 while the completeness check demanded 751..1000,
  so it always raised `ValueError: window steps missing: 751..1000 (250 of 250)`.
- That call site had **no guard** (unlike the first-window read, which records `window_unknown`), so the
  exception was uncaught and the driver exited.

Reproduced read-only against the real 882001 checkpoint before touching anything
(`.runtime/tmp/d1_w2_repro.py`, verbatim copy of the r1 function):

```
total_loss_rows 2000 w2_rows 250 steps 1 2000
w1_first_window: OK mean=0.3357923357486725
w2_second_window: RAISED ValueError: window steps missing: 751..1000 (250 of 250)
```

Consequence: **every rule-v3 boundary-band candidate (0.31-0.38) kills the pool at its confirmation
window.** 881001 (w1 0.322882) reached the boundary band yesterday and today but its second-window stage
failed earlier for other reasons, so the defect stayed hidden; 882001 is the first candidate in the project
to actually complete a second window, and it took the driver down on the first one. This is why GPU usage
went to zero: no worker survived to start the next seed.

## Changed

Only `scripts/run_d1_deepline_arm_20260928.py` (the r1 driver). No `src/` file, no frozen input, no run
directory, no historical record was edited.

1. `window_mean` now carries the real step values and forwards the bounds:
   `plateau_window_mean(rows, start=start, end=end)`. Non-integer steps are filtered out so a damaged trace
   fails closed as `window_unknown` instead of averaging what survives.
2. The second-window read is wrapped in the same `except ValueError -> log window_unknown; continue` the
   first window already had, so a bad trace can never abort a pool again.
3. The second-window resume is skipped when `checkpoints/step_002000` is already committed, mirroring the
   guard the driver already uses for `step_001000`. Without this, re-invoking r1 on 882001 could not pause
   again (`--pause-after 2000` is compared only after `step += 1`, and the run was already at 2000), so it
   would have trained ~8000 further updates on a candidate whose verdict the committed checkpoint already
   determines.
4. `diagnostic_gate(seed, ROOT / "reports/d1_deepline_20260928")` -> `diagnostic_gate(seed, out_dir)`. The
   reader dropped the pool component while the writer used `.../<pool>/TEACHER_DIAG_seed<seed>.json`, so a
   finished diagnostic was always recorded `pending_analysis` and the dx gate was never written. This is the
   same defect r2 closed as "Diagnostic reader dropped the pool directory".
5. `resume_error` now records `returncode` and a 200-char stderr tail. DT-09's judgement logic was **not**
   changed - that is Decision 3, still the owner's - only the evidence the closure sheet said was
   unrecordable from r1's own log.

Driver bytes: `4592bcd9f139176de128f9b1005c6fc9c12b60b96ac55fcc6a5707dd67b69d42`
(as registered in `REPLACEMENT_MAP.json:execution_identities.r1_old.driver_sha256`)
-> `509aeadbd78c63914945ef2a5f84ef88196b4ec373890bb9dd17cbccb947d401`, CRLF and ASCII preserved (199 lines,
9634 bytes). Pre-patch copy kept at `.runtime/tmp/run_d1_deepline_arm_20260928.py.orig_4592bcd9`.
`REPLACEMENT_MAP.json` was left as written: it is a snapshot, and this paragraph is the correction.

## Verified

- `storage.py:77` builds the code identity from `src/**.py`, `scripts/*.ps1`, `assets/**`,
  `requirements.lock`, `pyproject.toml`; `d1_pool2_seed882001`'s `manifest.json` contains **zero**
  `scripts/*.py` keys. The patch therefore cannot break a `_001` resume identity, and the relaunched driver
  demonstrably started a worker.
- Re-ran the patched function on the real checkpoint: `w1 = 0.3357923357486725` (bit-identical to the
  recorded screening value, so no historical number moves), `w2 = 0.3197923105955124`,
  `rule_v3_second_window -> discard`.
- Short-window fail-closed still holds: 150 of 250 rows -> `window steps missing: 1901..2000 (100 of 250)`.
- `python -m py_compile` passes; whole lab suite `PYTHONPATH=src .venv-train/... -m pytest tests/ -q` with
  the pool running: **244 passed, 83 subtests passed** (same counts as the 00:04 idle baseline).
- Pool 2 relaunched at ~08:47 as a detached process (the command `恢复D1.bat` option 2 runs), and by 08:48
  `DECISION_LOG.json` carried `{"event":"second_window","seed":882001,"w2":0.319792,"verdict":"discard"}` -
  the first recorded confirmation-window verdict in this project - and `nvidia-smi` showed 29 % utilisation
  with compute pid 16916 training `d1_pool2_seed882011`. Launch console log:
  `.runtime/tmp/d1_pool2_r1_launch_20260929.log`.

## What this now says about 882001, stated so it cannot be misread

`w1 = 0.335792` (boundary band) and `w2 = 0.319792` (> 0.31) -> **rule v3 discard**. Per the adopted CC-02
wording, the second window is a later window of the *same* learning trajectory, not an independent
replication; r1 logs it as `second_window`. Pool 1's two delivered arms (881011, 881021) both recorded
`home_successes: 0`, and their dx gates - which the fixed reader now computes as **PASS**
(amplitude 0.709176 / 0.589430, mae 0.046013 / 0.053086) - were written to the log as `pending_analysis` by
the pre-fix reader. The historical log was not rewritten; this paragraph is the correction.

## Not done here (owner's decisions, unchanged)

- DT-09 completion judgement, Decision 1 (pool 1 identity for 881031/881051), Decision 2 (launch-4's
  truncated record), Decision 4 (the `argv[1:]` ownership patch). Pool 1 was not touched.
- **r2 carries the same window defect**: `scripts/run_d1_deepline_arm_20260928_r2.py:172-174`
  `candidate_window()` builds raw-step rows via `d1x.loss_window_rows(..., start, end)` and then calls
  `adj.plateau_window_mean(rows)` without the bounds, so its second-window call (line 259, 1751-2000) raises
  -> disposition `window_unknown`, `attempt_consumed: True`. It fails honestly instead of crashing, but
  **every boundary-band candidate under r2 would be consumed as a technical exit and never adjudicated.**
  r2's bytes are the bound revision identity (`revision_tag 3948916839c8`,
  `driver_normalized_sha256 3948916839c8b0d5...`), so this was reported, not patched; whoever launches r2
  should schedule the one-line forwarding fix first.
- No push. The branch `codex/manipulation-sampling-execution` still carries the closure task's unpushed
  commits, and this task does not decide to publish someone else's work.
