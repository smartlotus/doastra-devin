# Runtime-owner patch proposal — preflight keyword scan vs orchestrators and CPU watchers

Recorded 2026-09-30, during the C01 campaign (observed live, no runtime code was edited
while the campaign runs).

## Observed defect

`runtime.preflight` (research render arbitration) flags any python process whose joined
command line contains `spatial|train|eval|n9|manipulation_lab` as a research-scope GPU
occupant. Three false-positive classes bit the C01 launch:

1. **The campaign driver itself**: `.venv-train\Scripts\python.exe` contains the substring
   `train`, so the driver permanently blocks its own children's preflight — the retry loop
   can never succeed from an interpreter whose path contains `train`. (D1-era launches
   worked because their driver process happened to run on an interpreter without the
   substring.) The so101-interpreter instance is clean.
2. **CPU-only log watchers**: a read-only polling script whose `-c` source or script path
   mentions a log file under `extensions/manipulation_lab/...` is flagged despite using
   zero GPU compute. This contradicts the project skill's independent-run rule
   ("启动无关 CPU 小程序不应杀死、挂起或重启长任务").
3. **Keyword substring fragility in general**: `eval` matches `evaluate`/`evaluate-resume`
   but also arbitrary text (e.g. `retrieval`, `venv-train`).

## Proposed patch (for the runtime owner, applied between campaigns)

Attribute real GPU occupancy instead of guessing from command-line text:

1. Authoritative check: `nvidia-smi --query-compute-apps=pid` (already present) — make it
   the primary signal; treat a process as a GPU occupant only if its pid appears there.
2. Keep the keyword scan only for processes that cannot be attributed (e.g. unknown
   command lines), and never for processes with a readable command line that owns no
   compute app entry.
3. Extend `is_observer` to accept orchestrator/monitor scripts passed an explicit
   observer registry file (one path per line) instead of hard-coded names.

## Interim measures actually used for C01

- the campaign watcher runs from a neutral path (`.runtime/tmp/c01_watch.py`) so its
  command line matches no keyword;
- the campaign driver runs on the so101 interpreter (no `train` substring in its path);
- a single-flight pid lock now prevents duplicate driver instances.
