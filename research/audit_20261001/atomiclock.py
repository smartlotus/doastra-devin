"""A03 support: an atomic single-writer lock with owner verification.

Reuses the pattern already present in the lab runtime (atomic create + owner check) rather than
inventing a new platform. A lock is only archivable when its owner is proven dead and belongs to
the run in question.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - an unreadable lock is a foreign lock, never ours
        return None


def acquire(lock_path, *, owner: str, pid: int, created: float | None = None,
            allow_dead_owner: bool = False, live_pid_check=None) -> bool:
    """Return True only if this call became the single writer."""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"owner": owner, "pid": int(pid),
               "created": float(created if created is not None else time.time())}
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        existing = _read(path)
        if existing is None:
            return False
        if existing.get("owner") != owner or int(existing.get("pid", -1)) != int(pid):
            if not allow_dead_owner or live_pid_check is None:
                return False
            try:
                alive = bool(live_pid_check(int(existing.get("pid", -1))))
            except Exception:  # noqa: BLE001
                return False
            if alive:
                return False
            path.unlink(missing_ok=True)
            return acquire(path, owner=owner, pid=pid, created=created)
        return True
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True))
    return True


def held_by(path, *, owner: str, pid: int) -> bool:
    existing = _read(Path(path))
    return bool(existing and existing.get("owner") == owner and int(existing.get("pid", -1)) == int(pid))


def release(path, *, owner: str, pid: int) -> bool:
    path = Path(path)
    if not path.is_file():
        return False
    if not held_by(path, owner=owner, pid=pid):
        return False
    path.unlink()
    return True


def archive_dead(path, *, owner: str, pid: int, live_pid_check) -> dict:
    """Only a proven-dead lock belonging to this run may be archived; anything else is refused."""
    path = Path(path)
    existing = _read(path)
    if existing is None:
        return {"action": "refused", "reason": "unreadable_or_absent_lock"}
    if int(existing.get("pid", -1)) != int(pid) or existing.get("owner") != owner:
        return {"action": "refused", "reason": "foreign_owner"}
    try:
        alive = bool(live_pid_check(int(existing["pid"])))
    except Exception as exc:  # noqa: BLE001
        return {"action": "refused", "reason": f"liveness_check_failed {type(exc).__name__}"}
    if alive:
        return {"action": "refused", "reason": "owner_process_alive"}
    target = path.with_name(f"{path.name}.dead_{int(time.time())}")
    path.rename(target)
    return {"action": "archived", "to": str(target)}
