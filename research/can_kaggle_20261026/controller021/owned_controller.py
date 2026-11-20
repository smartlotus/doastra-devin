"""Successor process-only controller derived from continuation014.

Not scientific admission: run_owned refuses until real storage, remote STOP
and exact-session release integrations exist. No provider imports.
"""
import ctypes
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def proc(pid):
    try:
        raw = Path('/proc', str(pid), 'stat').read_text()
        fields = raw[raw.rfind(')')+2:].split()
        return dict(pid=int(pid), ppid=int(fields[1]), start=int(fields[19]), state=fields[0])
    except (FileNotFoundError, ProcessLookupError):
        return None


def descendants(owner):
    rows = {}
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            row = proc(path.name)
            if row:
                rows[row['pid']] = row
    owned = {owner}
    while True:
        expanded = owned | {pid for pid, row in rows.items() if row['ppid'] in owned}
        if expanded == owned:
            break
        owned = expanded
    return {pid: rows[pid] for pid in owned if pid != owner and pid in rows}


def signal_owned(rows, sig):
    for pid, row in rows.items():
        current = proc(pid)
        if current and current['start'] == row['start']:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass


def propagate_stop(output):
    """Both existing worker guard locations; never creates the worker's dirs."""
    output = Path(output)
    for parent in (output, output/'restore'):
        if parent.is_dir():
            path = parent/'STOP'
            try:
                with path.open('x') as stream:
                    stream.write('CAN_SUCCESSOR_OWNED_PROCESS_STOP\n')
            except FileExistsError:
                pass


def _supervise_core(argv, output, evidence, work_deadline, exit_deadline, stop_requested, *, cwd, env, no_progress_seconds):
    """Linux subreaper retains even setsid grandchildren as owned descendants."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), 'Cannot establish child subreaper')
    owner = os.getpid()
    known = {}
    reason = None
    last_progress = time.monotonic()
    previous_markers = None
    term_at = None
    with (evidence/'WORKER.stdout.log').open('xb') as stdout, (evidence/'WORKER.stderr.log').open('xb') as stderr:
        child = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
        first = proc(child.pid)
        if first is None:
            raise RuntimeError('Worker identity unavailable')
        save(evidence/'WORKER_IDENTITY.json', first)
        while True:
            known.update(descendants(owner))
            now = time.monotonic()
            markers = [evidence/'WORKER.stdout.log', evidence/'WORKER.stderr.log', output/'run/CURRENT_UNIT.json', output/'run/native_calls/calls.db', output/'run/native_calls/calls.db-wal']
            current_markers = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in markers if p.exists()]
            if current_markers != previous_markers:
                last_progress, previous_markers = now, current_markers
            stalled = now - last_progress >= no_progress_seconds
            stop = stop_requested() or (output/'STOP').exists() or (output/'restore/STOP').exists()
            if reason is None and (stop or now >= work_deadline or stalled):
                reason = 'STOP_REQUESTED' if stop else ('NO_PROGRESS' if stalled else 'WORK_DEADLINE_FINALIZE_RESERVE')
                term_at = now
            if reason:
                propagate_stop(output)
                # Cooperative STOP first, then SIGTERM to every verified owned
                # descendant, including nested subprocesses with new sessions.
                signal_owned(known, signal.SIGTERM if now < term_at+5 else signal.SIGKILL)
            rc = child.poll()
            # Reap adopted children after the main Popen child has been polled.
            for pid in known:
                if pid == child.pid:
                    continue
                try:
                    os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    pass
            living = {pid: row for pid, row in descendants(owner).items() if row['state'] != 'Z'}
            if rc is not None and not living:
                break
            if rc is not None and reason is None:
                reason = 'WORKER_EXITED_WITH_OWNED_DESCENDANTS'
                term_at = now
            if now >= exit_deadline:
                signal_owned(known, signal.SIGKILL)
                raise TimeoutError('Owned process exit unconfirmed; no snapshot of mutable tree')
            time.sleep(.1)
    result = dict(returncode=rc, reason=reason or 'WORKER_EXITED', owned_exit_confirmed=True,
        observed_processes=list(known.values()), worker_identity=first)
    save(evidence/'WORKER_EXIT.json', result)
    return result


def supervise(argv, output, evidence, work_deadline, exit_deadline, stop_requested, *, cwd, env, no_progress_seconds):
    # This process is a dedicated supervisor, never embedded in another worker
    # that already owns independent children. The finally path handles even an
    # unexpected logging/procfs exception without abandoning owned descendants.
    if descendants(os.getpid()):
        raise RuntimeError('Dedicated supervisor must start without existing children')
    try:
        return _supervise_core(argv, output, evidence, work_deadline, exit_deadline, stop_requested, cwd=cwd, env=env, no_progress_seconds=no_progress_seconds)
    finally:
        until = min(exit_deadline, time.monotonic()+5)
        while True:
            rows = descendants(os.getpid())
            if not rows:
                break
            signal_owned(rows, signal.SIGKILL)
            for pid in rows:
                try:
                    os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    pass
            if time.monotonic() >= until:
                raise TimeoutError('Owned process cleanup unconfirmed; preserve mutable outputs')
            time.sleep(.05)


def run_process(*, argv, base, env, deadline_epoch, exit_deadline_epoch,
                no_progress_seconds=605):
    """Dedicated Linux supervisor; epoch inputs converted once to monotonic."""
    if sys.platform != 'linux':
        raise RuntimeError('Actual Linux process ownership required')
    for value in (deadline_epoch, exit_deadline_epoch, no_progress_seconds):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('Finite numeric bounds required')
    epoch, mono = time.time(), time.monotonic()
    if deadline_epoch <= epoch:
        raise TimeoutError('Native deadline already expired; no child launched')
    if not deadline_epoch < exit_deadline_epoch or not 0 < no_progress_seconds <= 605:
        raise ValueError('Bounded shutdown and no-progress window required')
    if deadline_epoch - epoch > 605:
        raise ValueError('Native window cannot exceed successor 605-second cap')
    base = Path(base).resolve(strict=True)
    if not base.is_dir() or not isinstance(env, dict):
        raise ValueError('Existing base and explicit environment required')
    if (base/'STOP').exists() or (base/'OWNER_EXIT.json').exists():
        raise RuntimeError('Stopped or closed base; no child launched')
    if not argv or not Path(argv[0]).is_absolute():
        raise ValueError('Explicit interpreter required')
    evidence = base/'owned_process021'
    evidence.mkdir(exist_ok=False)
    def stopped():
        return (base/'STOP').exists()
    if stopped() or time.time() >= deadline_epoch:
        raise RuntimeError('STOP or deadline before child launch')
    result = supervise(argv, base, evidence, mono+deadline_epoch-epoch,
        mono+exit_deadline_epoch-epoch, stopped, cwd=base, env=dict(env),
        no_progress_seconds=no_progress_seconds)
    return dict(result, status='OWNED_PROCESS_EXIT_ONLY',
        persistence_verified=False, remote_stop_transport_verified=False,
        resource_release_verified=False, scientific_admission=False)


def run_owned(*, argv, base, env, deadline_epoch, no_progress_seconds,
              collect_and_finalize):
    """Exact dispatch signature; fail closed before launching."""
    raise RuntimeError(
        'CAN_LIFECYCLE_NOT_CONNECTED: real storage readback, remote STOP '
        'delivery and exact-session release are required; run_process '
        'is only for separately authorized process-level verification')