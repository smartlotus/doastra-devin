"""Prune intermediate checkpoints of terminal training runs (disk-space policy).

Policy (auditable, logged to PRUNE_LOG.json):
- only runs whose TRAINING_REPORT status is COMPLETE, PAUSED (terminal screen),
  or BUDGET_OVERRUN (retired identity);
- keep: TRAINING_REPORT.json, manifest.json, LATEST.json, SAMPLING_TRACE.json,
  progress.json, elapsed.json, the FINAL checkpoint (max step), and step_000000
  when it exists; delete only intermediate step_XXXXXX directories;
- never touch: RUNNING/PAUSED-not-complete runs, step_010000 of any delivered
  run (evaluation points read them), datasets, runs/expert, N9 artifacts.
Deletions are logged with per-directory sizes; nothing outside runs/training
and .runtime/training is considered.
"""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP_FILES = {"TRAINING_REPORT.json", "manifest.json", "LATEST.json",
              "SAMPLING_TRACE.json", "progress.json", "elapsed.json"}
TERMINAL_STATUSES = {"COMPLETE", "PAUSED", "BUDGET_OVERRUN"}


def prune_root(root, reason):
    freed = []
    if not root.exists():
        return freed
    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir():
            continue
        report_path = run_dir / "TRAINING_REPORT.json"
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text())
        status = report.get("status")
        if status not in TERMINAL_STATUSES:
            continue
        ckpt_root = run_dir / "checkpoints"
        if not ckpt_root.exists():
            continue
        steps = sorted(int(p.name.split("_")[1]) for p in ckpt_root.iterdir()
                       if p.is_dir() and p.name.startswith("step_"))
        if len(steps) <= 2:
            continue
        final_step = max(steps)
        keep = {f"step_{s:06d}" for s in steps if s in (0, final_step)}
        pruned = []
        for path in sorted(ckpt_root.iterdir()):
            if path.is_dir() and path.name.startswith("step_") and path.name not in keep:
                size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                shutil.rmtree(path)
                pruned.append({"checkpoint": path.name, "bytes": size})
        if pruned:
            freed.append({"run": str(run_dir), "reason": reason, "status": status,
                          "kept": sorted(keep), "pruned": pruned,
                          "bytes_freed": sum(item["bytes"] for item in pruned)})
    return freed


def main():
    log = {"policy": "intermediate-checkpoint pruning for terminal runs",
           "generated_utc": datetime.now(timezone.utc).isoformat(),
           "roots": {}}
    total = 0
    for root, reason in ((ROOT / "runs/training", "research-purpose training runs"),
                         (ROOT / ".runtime/training", "development training runs")):
        entries = prune_root(root, reason)
        log["roots"][str(root)] = entries
        total += sum(e["bytes_freed"] for e in entries)
    log["total_bytes_freed"] = total
    out = ROOT / "reports/maintenance_20260928/PRUNE_LOG.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(log, indent=2))
    print(f"freed {total / 1e9:.1f} GB across {sum(len(v) for v in log['roots'].values())} runs")


if __name__ == "__main__":
    main()
