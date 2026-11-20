"""Worker-owned, atomic progress snapshots. Observers never write them."""
import os
import time

from .storage import inside, read_json, write_json


def progress(run, stage, status, done, total, *, elapsed=0., budget=None, **details):
    import psutil
    row = {"schema": 1, "stage": stage, "status": status, "done": done, "total": total,
           "elapsed_seconds": elapsed, "budget_seconds": budget, "updated_at": time.time(),
           "pid": os.getpid(), "created": psutil.Process().create_time(), **details}
    write_json(inside(run) / "progress.json", row, replace=True)
    return row


def read_progress(run):
    path = inside(run) / "progress.json"
    try:
        return read_json(path) if path.exists() else None
    except (OSError, ValueError):
        return None


def durable_elapsed(run):
    run = inside(run)
    values = [0.]
    ledger = run / "BUDGET_LEDGER.json"
    if ledger.exists():
        row = read_json(ledger)
        if row.get("schema_version") != "training-budget-ledger-v2":
            raise ValueError("Unsupported training budget ledger")
        values.append(row["active_total_seconds"])
    if (run / "elapsed.json").exists():
        values.append(read_json(run / "elapsed.json")["seconds"])
    row = read_progress(run)
    if row:
        values.append(row["elapsed_seconds"])
    return max(values)
