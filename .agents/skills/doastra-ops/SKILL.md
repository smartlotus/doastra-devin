---
name: doastra-ops
description: Operating discipline for the doastraforgpt spatial-generalization project — pinned, pause-anywhere, lossless-resume runs; CPU-parallel and GPU-serial performance; and evidence rules aligned to OpsPipeline. Use when launching / resuming / pausing / recovering / optimizing the N-series campaigns, the student or expert pipelines, or a TUI session. Not a protocol for ordinary local edits, and it never authorizes a launch by itself.
---

# doastra operations

This skill restates the project's *own* rules so they do not have to be re-explained each session. It does not
override repository protocols, docs, or frozen manifests, and it never authorizes a launch, collection, real
motion, or remote publish on its own. The single source of truth is the repo
`C:\Users\28389\Desktop\doastraforgpt`; structure mirrors the `pipeline-ops` skill. Concrete file/command
mapping is in `references/project-map.md`; recovery worked cases are in `references/recovery-playbook.md`.

## On entry — fast triage (read-only first, every run / resume / recover task)
1. **Is a formal run alive?** `.\scripts\run.ps1 status`; N9: `--status --run <run>`. If a coordinator / GPU owner is alive → observe only: no second writer, no lock removal.
2. **Pin the exact `runs/<run_id>`** — never "latest"/a scan. Read its `manifest.json` (frozen identity), `status.json`/`heartbeat.json` (last attempt), `state.json` (N9 budget/children).
3. **Compare the recomputed identity to the manifest** (`verify --run`). Match → resume admissible; drift → refuse to pass it off as the same run.
4. **If a `STOP` is present**, removing it is a deliberate resume step, and only after the owner is provably dead.

**Rule precedence when things conflict:** user instruction/authorization > root `AGENTS` > current plan/run contract > code & raw evidence > **this skill**. This skill is a reference, never the top authority — the repository and the frozen `manifest.json` win.

## 0. Non-negotiables
- Only this project is writable: `C:\Users\28389\Desktop\doastraforgpt`. `C:\Users\28389\Desktop\doastra` is not read or modified; `lerobot` specified resources (and the interpreter `...\so101-workspace\envs\so101\python.exe`) are read-only.
- Run only through `scripts\run.ps1` (or the generated `*.bat`). `spatial.runtime.check_runtime()` hard-fails unless cwd is the project root, Python is `-B`, HF is offline, and every cache var lives inside `.runtime/`. Never hot-edit `src/`, `scripts/`, or `configs/` while a formal run is alive — pause first, then fix.
- Launch/collect require the **user's explicit instruction**. `LAUNCH` / `COLLECT` / `--confirm LAUNCH` / `--confirm-frozen` strings and TUI `F`/`E`/`R` are operators, not the authorization.
- One authorized state writer; monitors, TUI, and log viewers are read-only observers. **Do not add a competing `pipeline_state`, watchdog, timer, or state writer** — the repo already owns these and forbids a second one.

## 1. Run anywhere · pause anytime · resume lossless
- Create a **pinned run** (`runs/<name>`) and freeze its identity into `manifest.json`: config hash + resource hashes + code hash + backend + scope (+ expert_spec_hash when present). On resume the recomputed identity **must** equal the manifest, and every gate must re-pass (`campaign.verify_identity`, `n9.require_frozen`, frozen `batches.json`). A mismatch is rejected — never continue silently.
- The checkpointable unit (episode / batch / cell) commits **write-once and atomically**: record JSON raises `FileExistsError` on rewrite; traces are content-addressed `*_<sha256>.npz` via `atomic_bytes`; geometric invariants are re-checked (`workflow.check_arrays`). **Committed bytes survive a stop and are never duplicated** — resume skips already-committed units (`workflow.run_jobs`).
- Pause raises the project **`STOP`** marker (`.\scripts\run.ps1 stop`, N9 `--pause`, or TUI `P`). It is honored at the next work-unit / batch / cell boundary, and is **sticky**: remove it explicitly before resume. Per-stage / per-cell budget are reconciled from `state.json`; `Paused` exits code 3 and budget is never silently enlarged.
- The GPU is **serial**. A second coordinator never starts while another compute process is alive (`ProjectLock` + `require_idle`). **Never delete a lock whose owner might be alive** — an identity is retired only after `process_alive` is provably false.
- Resume through the designated entrypoint: `.\scripts\run.ps1 verify --run <absolute path>` rebuilds the expected jobs **from the frozen manifest** (not from whatever files exist) and re-runs each gate before reporting.
- Double-click wrappers are **generated** (`scripts\write_bat_launchers.py`): pure-ASCII + CRLF bodies (cmd.exe reads by byte offset), Chinese filenames. Every chain-startable stage has its own `暂停<label>.bat` that only calls the owning runner's `--pause`; a monitor never passes `--launch` / `--start-detached` / `--pause`. Regeneration leaves a byte-identical live file untouched so a running monitor window is not disrupted mid-line.
- N9 surface: `发车N9 / 恢复N9 / 暂停N9 / 监控N9.bat` → `operations\n9\entry.ps1 -Action Start|Resume|Pause|Monitor` → `n9_operations.py` (supervised coordinator) / `scripts\n9_spatial_eval.py`. Read-only first: `--preflight`, `--status --run ...`, `--audit-seeds/-support/-geometry`; then `--freeze`; `--start-detached` only with `--confirm-frozen`.

## 2. Performance (including parallelism)
- **Parallelize CPU/IO; keep the GPU serial.** Precedent: trace/data/record audits use `ThreadPoolExecutor(max_workers=cpu_workers)` (`n3/n4/n5/n6_*_pipeline.py`). Never run two GPU-owning processes; `require_idle` enforces this. Across independent *runs* you may overlap only after the first is terminal; GPU and rendering are always serial.
- **Batch rollouts deterministically inside one cell**: the Diffusion evaluator batches 10 (`n6c`/`n9` `BatchRollout`), ACT uses batch 1. N9 writes `batches.json` before the first rollout so a resumed/recomposed batch keeps its membership and slot assignment (stable RNG). Do **not** "pack whatever is pending at resume time."
- Preserve the stable seeded job order within a model (`workflow.jobs_for`) — it minimizes reloads and avoids temporal confounding. Do not reorder to "go faster."
- Prefer the offline local interpreter and in-project caches (avoid network stalls). A performance change that alters results must become a **new experiment**, never a silent re-run of a frozen one.

## 3. Structure alignment to OpsPipeline
- Keep OpsPipeline's mechanisms, which this repo already implements: explicit provenance, acceptance evidence, resumable state, bounded recovery, a single state writer, write-once products, rehearsal-budget ≠ formal-budget, GPU serial, bounded retries, acceptance tickets, and fault handoff.
- Do **not** mechanically adopt OpsPipeline's generic scaffolding: no per-step `git pull/push`, no per-stage re-confirmation of already-authorized work, no multi-agent coordination layer for single-agent tasks, no reinstall, no `nano` success-rate as a science gate (expert capability regression is a separate rule), no copying giant logs into handoff (give a summary + raw evidence path).
- Concept → implementation map (full table in `references/project-map.md`): execute = `run.ps1` + `spatial.__main__`; stage chaining = `campaign.py`; identity & recovery = `workflow.py` + `n9`; input/resource check & lock = `runtime.py`; formal products = `runs/<id>` + `gate.json` + `verify_complete`; expert collection = `expert_data.py` + receipts; TUI control = `control.py` / `control_worker.py` / `tui.py`; pause = project `STOP`.

## 4. Other rules (evidence口径 and general)
- Report the four claims separately: **code implemented ≠ execution accepted ≠ expert data qualified ≠ student learned ≠ hypothesis supported.** Do not call planned work done; a limited forward loss is not training success; code-pass + expert-pass + loss-down does **not** prove spatial generalization.
- `README` / `READINESS` / `reports` are indexes, not permanent fact sources — cross-check against the original CSV, trace, `manifest.json`, and `gate.json`.
- A negative result is still a result: do not tune thresholds, swap seeds, delete failures, or cherry-pick the best run.
- Never bypass a failure by deleting a lock, overwriting a gate, changing a hash, or enlarging a budget.
- On failure: stop downstream propagation, preserve the scene, classify (integration gap vs transient vs config/data), repair within scope, and resume through the designated entrypoint. The handoff must let a no-context agent act (`references/recovery-playbook.md`).
- Context discipline: locate once then read precisely; for long logs read the error neighborhood and the tail; do not re-read unchanged `AGENTS`/skill files; default to a single agent (parallelize only when the user asks; GPU/render always serial).

## 5. Completion and boundary
- Done = the authorized scope is actually completed and verified. There is no "the skill's flow finished = done." Launch / collect / training / real-robot are distinct scopes and are never merged in one claim.
- When leaving work unfinished, report the precise blocker, the retained results, and the exact re-entry (run path + command) — not a vague "environment problem."
- This skill never substitutes for the user's authorization to launch, collect, move hardware, or publish.

## 6. Anti-patterns → exact fix (so this does not get re-corrected)
| Don't | Do instead |
|---|---|
| Reuse an old run path for a new attempt | A new frozen experiment gets a new run directory; never write into an old run dir |
| "Pack whatever is pending" into a fresh batch at resume | Keep the frozen `batches.json` membership + slots (stable RNG); a recomposed batch is a different experiment |
| Delete a lock or `STOP` to restart | Prove the owner is dead (`process_alive` false) first; `STOP` removal is a resume step, not a bypass |
| Start a second coordinator / GPU process | GPU is serial (`ProjectLock` + `require_idle`); observe the live one |
| Apply launcher hardening to a frozen run | Hardening that changes identity is preserved but NOT applied to a frozen run (the N9 case) |
| Mutate thresholds/seeds or delete failures to "pass" | Keep the negative result; continue per the pre-registered step |
| Declare done because code ran or loss fell | Separate: implemented ≠ accepted ≠ qualified ≠ learned ≠ hypothesis supported |
| Hot-edit `src/` / `scripts/` / `configs/` mid-run | Pause (`STOP`), then fix, then resume the same pinned run |

## Quick commands (read-only first)
```powershell
.\scripts\run.ps1 status
.\scripts\run.ps1 stop                                   # raise project STOP (pause)
.\scripts\run.ps1 verify --run "<absolute run path>"
.\scripts\run.ps1 launch --confirm LAUNCH                # only after explicit user instruction
.\scripts\run.ps1 student-launch --confirm RELAUNCH
.\scripts\run.ps1 tui                                    # B/P/R/Q operator console (or Open_Monitor.bat)
```
N9 (separate supervised driver): double-click `发车N9.bat` / `恢复N9.bat` / `暂停N9.bat` / `监控N9.bat`, or
`operations\n9\entry.ps1 -Action Start|Resume|Pause|Monitor`. Read-only N9 audits run through the so101
interpreter: `python -B scripts\n9_spatial_eval.py --preflight` / `--status --run ...` / `--audit-*`.
