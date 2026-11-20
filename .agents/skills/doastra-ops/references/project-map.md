# doastra project map (facts)

The single source of truth is the repository. This file only points to it; it does not duplicate or replace it.
All paths are relative to `C:\Users\28389\Desktop\doastraforgpt` unless absolute.

## Interpreter & entrypoint
- Interpreter (read-only, from lerobot tree): `C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe`.
- Entrypoint: `scripts\run.ps1 <command>` sets offline HF + in-project `.runtime/` caches + `PYTHONPATH=src`, enforces `cwd=root`, `python -B`; then dispatches to `python -m spatial <command>` or a stage script (`n3..n6f`, `n6c-monitor`, ...). `runtime.check_runtime()` rejects anything run outside this contract.
- Generated double-click wrappers live in the project root (`发车N#.bat`, `暂停N#.bat`, `恢复N9.bat`, `监控N#.bat`, `查看*`, `分析PF*`). They are produced by `scripts\write_bat_launchers.py` (pure-ASCII, CRLF bodies; Chinese filenames). N9 wrappers call `operations\n9\entry.ps1`.

## Concept → implementation
| Concern | File / location |
|---|---|
| CLI + commands | `src/spatial/__main__.py` (init/status/stop/preflight/smoke/launch/verify/tui/expert-*/student-*/) |
| Runtime containment, lock, GPU-idle, input fingerprint | `src/spatial/runtime.py` (`check_runtime`, `ProjectLock`, `require_idle`, `code_fingerprint`, `resource_fingerprint`) |
| Job identity + durable commits + resume + validation | `src/spatial/workflow.py` (`jobs_for`, `run_jobs`, `verify_records`, `check_arrays`, `choose_confirmation`) |
| Stage chaining + freeze/verify of a full campaign | `src/spatial/campaign.py` (`execute_campaign`, `verify_identity`, `verify_complete`) |
| Write-once/atomic primitives | `src/spatial/core.py` (`write_json` -> `FileExistsError` unless `overwrite=True`, `atomic_bytes`, `file_hash`, `digest`, `inside`) |
| N9 spatial matrix coordinator | `scripts/n9_spatial_eval.py` (`freeze`, `require_frozen`, `status`, `start_detached`, `evaluate_cell`, `recover_dead_children`, `budget_used`, `matrix_digest`) |
| N9 supervised operator + pause/resume/recover | `scripts/n9_operations.py`; driver `operations/n9/entry.ps1` (`-Action Start|Resume|Pause|Monitor|Status`) |
| Batched evaluator (reused) | `scripts/n6c_batched_eval.py` (`BatchRollout`, batch 10); ACT through `spatial.backend.RealBackend` (batch 1) |
| CPU-parallel audit stages | `scripts/n3_pipeline.py`, `n4_pipeline.py`, `n5_pipeline.py`, `n6_pipeline.py` (`ThreadPoolExecutor(max_workers=cpu_workers)` over trace/data/record audit) |
| Expert collection & validation | `src/spatial/expert_data.py`, `expert_cli.py` (manifest `source=simulation_expert`, receipts, dataset, gate) |
| Human TUI control + observers | `src/spatial/control.py`, `control_worker.py`, `tui.py`; control log `.runtime/control/operations` |
| Launcher/monitor generation & invariants | `scripts/write_bat_launchers.py`; enforced by `tests/test_bat_launchers.py` |
| Configs | `configs/*.json` (research, student, n3..n9, expert_collection) |
| OpsPipeline project contract (authoritative) | `docs/OPS_PIPELINE_PROFILE.md`, `docs/AGENT_WORKFLOW.md`, root `AGENTS.md` |

## Run layout & verification artifacts (per `runs/<run_id>`)
- `manifest.json` — frozen identity (config + resources + code + backend + scope [+ expert_spec_hash]). Resume rejects any drift (`campaign.verify_identity`).
- `status.json` / `heartbeat.json` / `attempts/*.json` — current attempt state (RUNNING/PAUSED/FAILED/COMPLETE), stage, updated timestamps.
- `state.json` — coordinator budget (`used_seconds`, `active_since`, `children`, `coordinator` pid/created); N9 reconciles with `budget_used` and `recover_dead_children`.
- `episodes/<key>.json` — committed episode records (write-once); `traces/<key>_<sha256>.npz` — content-addressed arrays.
- N9: `frozen_protocol.json`, `batches.json`, per-cell `gate.json` + `elapsed.json`.
- `gate.json` per stage; `verify --run` (`campaign.verify_complete`) rebuilds expected jobs from the manifest and re-checks every gate and `FINAL_REPORT.md` before declaring PASS.

## Parallelization points (what is actually parallel)
- CPU/IO audits of many records/traces — threads (see `*_pipeline.py`).
- In-cell batched rollout — one cell, many resets packed into a frozen batch (Diffusion 10, ACT 1); determinism preserved by the frozen `batches.json`.
- Everything touching the GPU is serial; a second GPU-owning process is refused by `require_idle`.

## Task → first read / command (condensed from docs/AGENT_WORKFLOW.md)
| Task | Read first (precise) | Command |
|---|---|---|
| Launch research campaign | routing doc, run contract/admission report, student/parent manifest + gate, spawning history + source relation | `.\scripts\run.ps1 launch --confirm LAUNCH` |
| Relaunch student | compared manifest + changed resources + parent assets + smoke | `.\scripts\run.ps1 student-launch --confirm RELAUNCH` |
| Status / pause / resume | root `README`, routing doc, current run manifest + status/gate/error block | `.\scripts\run.ps1 status` · `stop` · monitor `.\scripts\run.ps1 tui` |
| N9 spatial experiment | N9 spec + std resources + prior gate + adaptation decision, current cell/attempt | `operations\n9\entry.ps1 -Action Start\|Resume\|Pause\|Monitor` |
| Write short/long research report | routing doc, code & raw evidence, acceptance/experiment gate; plans + papers | analysis; `run.ps1 n6d-report --run <run>` as needed |
| Daily technical trial | paper/baseline, adapter dependency, run history + expert gates + probe evidence | python trail via `pipeline_trail.py` then `verify` |
| Expert collection & transfer | code index + data protocol, running jobs + hardware targets + source labels | `.\scripts\run.ps1 expert-init\|plan\|transfer\|collect\|verify\|status` |
| Continue research/development | routing doc, research program + experiment code + current run relation/gate | as per plan |
| Full-machine anaconda env check | interpreter/env constraints + frozen run status | read-only audits over the so101 interpreter |

Authoritative version stays in `docs/AGENT_WORKFLOW.md`; this is a condensed pointer kept in sync with it.
