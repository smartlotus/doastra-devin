"""Short account allocation mutex for the existing WSL Colab controllers.

Use only around fresh quota/cost checks, intent, allocation and reconciliation.
Leave the context before deployment, computation, synchronization or monitoring.
The caller supplies authorization, budget, endpoint ownership and bounded API I/O.
Acquisition is bounded; this helper neither allocates a VM nor limits parallel jobs.
"""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import time

PROJECT = next(p for p in Path(__file__).resolve().parents if (p / 'AGENTS.md').is_file())
DEFAULT_LOCK = PROJECT / '.runtime/colab_account_allocation.lock'


@contextmanager
def allocation_transaction(*, owner_thread, task_id, timeout_seconds=30,
                           _test_lock_path=None):
    """Serialize the allocation transaction; preserve the lock file on release.

    All production callers use DEFAULT_LOCK in WSL. _test_lock_path is reserved
    for isolated, zero-cloud checks inside this project's .runtime directory.
    File contents are diagnostic metadata, never a persistent ownership grant.
    """
    if sys.platform != 'linux':
        raise RuntimeError('Use the existing WSL allocation entry, not a separate Windows lock')
    if not isinstance(owner_thread, str) or not owner_thread.strip():
        raise ValueError('Named original owner required')
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError('Named task required')
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 120:
        raise ValueError('Finite acquisition timeout in (0,120] required')
    path = Path(_test_lock_path or DEFAULT_LOCK).resolve()
    path.relative_to((PROJECT / '.runtime').resolve())
    if path.suffix != '.lock':
        raise ValueError('Allocation lock must be a task-local .lock file')
    path.parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    stream = os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT, 0o600), 'r+', encoding='utf8')
    acquired = False
    deadline = time.monotonic() + timeout_seconds
    try:
        while True:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError('Another owner is completing its account allocation transaction')
                time.sleep(min(0.05, left))
        stream.seek(0)
        stream.truncate()
        json.dump(dict(owner_thread=owner_thread, task_id=task_id, pid=os.getpid(),
                       acquired_epoch=time.time(), scope='ALLOCATION_TRANSACTION_ONLY'), stream)
        stream.flush()
        yield dict(lock_path=str(path), owner_thread=owner_thread, task_id=task_id)
    finally:
        if acquired:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()
