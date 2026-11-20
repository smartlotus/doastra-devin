# N9 launch readiness audit — read-only round, 2026-09-22 ~21:25-21:55

Scope: inspection only. No runtime source, configuration, run directory, lock or marker was created,
modified or deleted in this round; the only repository change is this document plus a pointer
correction in [INCIDENT.md](INCIDENT.md). No rollout, freeze, launch or resume was attempted.

Purpose: state what is blocking a manual N9 launch right now, settle the "was it memory?" question
with evidence, and hand over exact re-entry commands for either door so nobody has to re-derive them.

## 1. Present gate state — both doors are closed

| Measurement | Value | How read |
|---|---|---|
| `require_frozen(run, config)` | **REFUSED** — `the N9 runtime source changed since the freeze: scripts/n9_operations.py changed; scripts/n9_spatial_eval.py changed … re-freeze, or revert the files named` | in-process call, read-only |
| `verify_recovery_acceptance(config)` | **REFUSED** — `intra-cell recovery evidence refused: runtime changed across the recovery check` | in-process call, read-only |
| Closure drift vs `frozen_protocol.json` | 2 of 16 files (`scripts/n9_operations.py`, `scripts/n9_spatial_eval.py`) | sha256 per recorded path |
| `ensure_committed()` (dispatch gate) | PASS at `66850ce74` | in-process |
| Recorded child / coordinator (70816 / 63064) | both provably dead; `Controller.active()` False | `process_alive` on pid+creation-time |
| `budget_used` / cap | 977.2 s of 259,200 s (0.27 h of 72 h); `cap_spent` False | live state.json |
| Committed evidence | cell 1 gated PASS 17/100; cell 2 at 78/100, no gate, no `elapsed.json`; 178 records total | run directory |
| GPU / lock / markers | `check_gpu_idle()` PASS; no `.runtime/campaign.lock`; no root `STOP`; no probe `STOP` | read-only |
| Disk | 69.2 GB free of 952.6 GB; whole matrix needs 0.51 GiB | `shutil.disk_usage` |
| RAM | 15.1 GB total, 2.74 GB available; pagefile 2.9 GB used of 32 GB | `psutil` |

Consequence for the operator: `发车N9.bat` **and** `恢复N9.bat` both refuse right now, and neither
refusal is a fault in the run — the tree carries code that the freeze record does not cover.

A later commit, `66850ce74` at 21:38, swept the previously untracked deliverables and the interrupted
run's evidence into git (377 tracked files under the run directory; `extensions/manipulation_lab/.runtime`
stays ignored). It touched **no** runtime-closure path, so it neither opened nor closed either door, and
`ensure_committed()` passes at it.

## 2. Was the stop caused by memory? No.

Six independent checks, all against primary records rather than inference:

| # | Check | Result |
|---|---|---|
| 1 | Application log, all Error/Critical today | only `taskkill.exe` 17:24:32 (0xc0000005) and WINWORD 08:49. **No python.exe entry** |
| 2 | `%LOCALAPPDATA%\CrashDumps` for 09-22 | only `taskkill.exe.69628.dmp` (17:24). **No python dump** |
| 3 | Resource-Exhaustion-Detector / Memory-Diagnostics events | **zero** today |
| 4 | Rollout child stderr (`logs/eval9_act_d24_3102_home_*.log`) | 38 bytes, ends after `Loading weights from local directory`. **No MemoryError, no traceback** |
| 5 | Per-episode cadence (memory pressure shows up as slowdown first) | cell 2 mean 8.81 s, median 10.40 s, **last 10 episodes 7.49 s — accelerating into the stop**; cell 1 mean 9.38 s |
| 6 | Same cell shape earlier in the same campaign | cell 1 completed all 100 episodes ~12 minutes before, same model family, same batch size |

Decisive structural point: supervisor 56988, coordinator 63064 and rollout child 70816 disappeared
**together**, leaving 0-byte logs, no `error` in `status.json`, and no `finally` output
(`elapsed.json` absent). Allocation failure kills one process and raises in Python; it cannot
simultaneously silence a three-process tree without a trace. The machine never rebooted (last boot
2026-09-19), so power loss is out as well.

### What the evidence does support

External termination of the tree, in a window where forced-kill tooling and a second GPU pipeline
were both active on this box:

- 17:24:32 — `taskkill.exe` itself crashed with an access violation (pid 69628), i.e. a force-kill
  tool was in use on this machine minutes before the stop.
- 17:32:33 — `extensions/manipulation_lab` dispatched a `collect` operation. Its own
  `runtime.py:64 preflight` **refused** with `Main project STOP/lock exists; exclusive render check
  refused` and exited 1 after 1.5 s. The second pipeline behaved correctly; it is not the killer.
- 17:33:12 / 17:33:20 — last heartbeat and last committed episode of cell 2.
- 17:38 — `.runtime/campaign.lock` was moved by hand to `.runtime/retired_locks/` recording pid 63064
  as "verified dead". No code reads that directory (`retired_locks` has zero matches in `scripts/`,
  `src/`, `tests/`), and `ProjectLock` already self-reclaims a dead lock — so this is evidence of
  manual state surgery, not of a mechanism.
- 17:48-17:49 — `manipulation_lab` ran its `evaluate`/`compare` stages, i.e. it had the machine once
  the main project's lock was gone.

**Not established:** who or what sent the termination at ~17:33. The PowerShell Operational log,
WMI-Activity log and Prefetch hold nothing for that window on this box, so no local record names it.
This is the single most important open item before a 52-hour unattended campaign.

## 3. Independent verification of commit `95fa737b5`

The second session installed the hardening prepared in the incident session. Checked from scratch:

| Claim | My check | Verdict |
|---|---|---|
| Tree equals the archived hardened files | sha256 of all four paths vs `.runtime/n9_hardening/scripts__*` and its `MANIFEST.json` | **True, 4/4 byte-identical** |
| Pre-fix bytes are recoverable without git | `.runtime/n9_hardening/prefix_backup/BACKUP_HASHES.json` vs `frozen_protocol.json` | **True, 2/2 match the freeze record** (`8804cc00…`, `2ae2ffa1…`), so Door A is genuinely reversible |
| `n9_monitor.py` needed no such care | it is absent from the 16-file runtime closure | **Confirmed** — it is only in `ensure_committed()`'s dirty list |
| Full suite green | I ran it myself: `Ran 506 tests in 479.032 s — OK (skipped=4)`, exit 0, project interpreter + `PYTHONPATH=src` | **True** (their report said 10 skips against my 4; not material) |
| The `test_n9_recovery_probe.py` change is legitimate | read the diff | **A strengthening, not a loosening**: the missing-receipt branch now points at absent paths instead of depending on the live reports tree, which had silently stopped exercising that branch once the real receipt landed |

### Boundary that applies to both doors

The hardening removes console-loss death, the idle budget drain, the stale `RUNNING` label and the
pause-marker landmine. It deliberately does **not** change the budget policy: `recover_dead_children`
still folds the whole unaccounted interval into `used_seconds` once at recovery. A 12-hour outage
still costs 12 hours of the 72-hour cap under either door. Changing that is a scientific budget
decision for the operator, not an implementation detail, and no flag in the tree loosens it.

## 4. Re-entry commands

### Door A — continue the existing run on the bytes it was frozen against

Restores the four files to the freeze-verified bytes, so `require_frozen` passes again and the 178
committed records plus the freeze identity are carried forward. Cost ≈ 0; the hardened runtime then
only takes effect at a later freeze.

```text
cd C:/Users/28389/Desktop/doastraforgpt
copy /Y .runtime\n9_hardening\prefix_backup\scripts__n9_spatial_eval.py scripts\n9_spatial_eval.py
copy /Y .runtime\n9_hardening\prefix_backup\scripts__n9_operations.py  scripts\n9_operations.py
copy /Y .runtime\n9_hardening\prefix_backup\scripts__n9_monitor.py     scripts\n9_monitor.py
copy /Y .runtime\n9_hardening\prefix_backup\tests__test_n9_operations.py tests\test_n9_operations.py
python -B -c "import hashlib,json;rec=[v for v in json.load(open('runs/n9_spatial_response_5703c375964a/frozen_protocol.json',encoding='utf-8')).values() if isinstance(v,dict) and v.get('schema')=='n9-source-manifest-v1'][0];print('drift:',[p for p,h in rec['runtime'].items() if hashlib.sha256(open(p,'rb').read()).hexdigest()!=h] or 'NONE')"
```

The drift line must print `NONE` before anything else. Then commit the restoration (dispatch requires
committed runtime sources) and press `恢复N9.bat` — it continues cell 2 at batch 79, needing only the
22 missing rollouts, about 3.5 minutes, then the remaining 76 cells.

Under Door A the tree is still console-attached, so start it in a session that will not be closed, or
launch it detached without touching code:

```text
powershell -NoProfile -Command "Start-Process -FilePath 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','operations\n9\entry.ps1','-Action','Resume' -WindowStyle Hidden"
```

### Door B — run the whole matrix on the hardened code

Keeps the installed runtime; requires re-earning the acceptance that is bound to it:

1. Re-run the development intra-cell recovery probe (real GPU, 80 episodes, ~26-35 minutes measured
   today, its own explicit authorisation): the sequence in
   [plans/20260922_n9_delivery/NEXT_ACTION.md](../20260922_n9_delivery/NEXT_ACTION.md). The existing
   `reports/n9_intracell_recovery/{ACCEPTANCE,PAUSED_SNAPSHOT}.json` are written once and must not be
   overwritten in place — a fresh run needs new receipt paths.
2. Move the interrupted run aside as immutable history, keeping its name discoverable to the seed
   audit (`runs/n9_spatial_response_5703c375964a` → an `_interrupted` suffix), deleting nothing.
3. Re-freeze under the same digest, then launch the full 7,800 episodes under the hardened chain.

Cost: the 0.27 h already accounted is re-done and this run path's continuity restarts. Benefit: the
remaining ~52 h survive a closed window, a lost session and a mis-pressed pause button.

## 5. Standing risks for whichever door is chosen

1. **Unknown killer.** Nothing proves the 17:33 termination was a window close; a force-kill tool was
   active nine minutes earlier. Until the source of that is identified, assume the campaign can be
   killed again, and prefer keeping other GPU pipelines and kill tooling off the box during the run.
2. **Disk headroom swings ~50 GB/day on this machine.** Free space was 55.87 GiB at freeze, ~0 bytes
   around 21:30 (the test battery hit `Errno 28`), and 69.2 GB at this audit. N9 itself needs 0.51 GiB,
   so this is a machine-level risk, not an N9 design defect — but a full disk mid-campaign will fail a
   record write. Re-check `shutil.disk_usage` before starting, and expect it to matter over 52 hours.
3. **Budget slack is thinner than it looks.** 53.06 h estimated work against a 72 h cap leaves about
   19 h for interruption charges, and outages count once at recovery (see the boundary above).
4. **`暂停N9.bat` is a footgun under Door A**: it writes the development-probe `STOP` that the
   launch-time acceptance then reads back as a permanent refusal. Under Door A, pause only by the
   project-root `STOP`, and if that marker ever appears in `.runtime/n9_intracell_control/`, resolve
   it explicitly rather than by editing any hash, gate or receipt.
5. **Do not let git re-smudge the closure.** With `core.autocrlf=true`, `checkout`/`switch`/`stash`
   rewrite these mixed-ending files and break the freeze gate by line endings alone; a fresh
   `git checkout-index` of the same commit reproduced only 1 of 9 sampled closure files. Restore from
   `.runtime/n9_hardening/prefix_backup/` and verify by hash.

## 6. Artifacts from this round (all outside the runtime closure)

- `.runtime/tmp/n9_resume_probe.py` — read-only launch-gate evaluator; safe to re-run.
- `.runtime/tmp/n9_stop_marker_experiment.py` — creates the probe `STOP`, calls the acceptance check,
  always removes the marker again.
- `.runtime/tmp/n9_forensics.ps1` / `n9_forensics2.ps1` + `.out` — event-log, dump, RAM and timing
  evidence behind section 2.
- `.runtime/tmp/n9_recover_eol.py`, `n9_find_frozen_bytes.py`, `n9_preserve_and_restore.py` — the
  line-ending investigation and the hash-verified archive/restore used in the incident session.
- `.runtime/tmp/my_full_suite.log` — my own 506-test run.
