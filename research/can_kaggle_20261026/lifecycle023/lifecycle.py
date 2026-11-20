"""Linux process composition; Root injects authentic DriveAPI/PublicDrive.

This is a lifecycle primitive, NOT scientific/provider admission. Call only in
a dedicated single-threaded Linux owner with no other children. Epoch deadlines
come from the existing frozen budget; this module never allocates 605 new seconds.
"""
import ctypes
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time

from research.can_kaggle_20261026.controller021 import owned_controller as c
from research.can_kaggle_20261026.lifecycle022 import transport as t


def _fork(action, result_path):
    pid = os.fork()
    if pid == 0:
        exit_code = 1
        try:
            os.setsid()
            value = action()
            c.save(result_path, dict(ok=True, value=value))
            exit_code = 0
        except BaseException as exc:
            # Never persist an exception message which might contain credentials.
            c.save(result_path, dict(ok=False, error_type=type(exc).__name__))
        finally:
            os._exit(exit_code)
    identity = c.proc(pid)
    if identity is None:
        raise RuntimeError('Child identity unavailable')
    return identity


def _exited(identity):
    try:
        pid, _ = os.waitpid(identity['pid'], os.WNOHANG)
        return bool(pid)
    except ChildProcessError:
        current = c.proc(identity['pid'])
        return current is None or current['start'] != identity['start']


def _stop_tree(identity, until):
    """Signal only verified descendants of this particular child, then reap."""
    known = {identity['pid']: identity}
    while True:
        current = c.proc(identity['pid'])
        if current and current['start'] == identity['start']:
            known.update(c.descendants(identity['pid']))
        c.signal_owned(known, signal.SIGKILL)
        for pid in known:
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass
        live = {pid: row for pid, row in known.items()
                if (now := c.proc(pid)) and now['start'] == row['start']}
        if not live:
            return
        if time.monotonic() >= until:
            raise TimeoutError('Process tree exit unconfirmed')
        time.sleep(.02)


def run_lifecycle(*, argv, base, env, deadline_epoch, exit_deadline_epoch,
                  finalize_deadline_epoch, api, drive, parent_id, contract_sha,
                  archive, poll_seconds=2, network_timeout_seconds=15,
                  no_progress_seconds=605, cleanup_reserve_seconds=.5):
    """Run controller021 + isolated transport022 STOP + exit-ordered finalize.

    An initial successful STOP poll is required before spawning the worker. Any
    lost control, error, dead poller or timeout writes local STOP. Poller is killed
    and reaped before finalize. Finalize also runs separately and is bounded.
    Returned flags never grant scientific admission or certify provider release.
    """
    if sys.platform != 'linux' or threading.active_count() != 1:
        raise RuntimeError('Dedicated single-threaded Linux owner required')
    if c.descendants(os.getpid()):
        raise RuntimeError('Dedicated owner must have no existing children')
    values = (deadline_epoch, exit_deadline_epoch, finalize_deadline_epoch,
              poll_seconds, network_timeout_seconds, no_progress_seconds,
              cleanup_reserve_seconds)
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError('Finite bounds required')
    epoch, mono = time.time(), time.monotonic()
    if deadline_epoch <= epoch:
        raise TimeoutError('Original work deadline expired')
    if not (deadline_epoch-epoch <= 605 and deadline_epoch < exit_deadline_epoch
            < finalize_deadline_epoch-cleanup_reserve_seconds
            and cleanup_reserve_seconds > 0 and poll_seconds > 0
            and network_timeout_seconds > 0 and 0 < no_progress_seconds <= 605):
        raise ValueError('Original bounded windows required')
    base = Path(base).resolve(strict=True)
    if (base/'STOP').exists() or (base/'OWNER_EXIT.json').exists():
        raise RuntimeError('Stopped or closed base')
    if t.sha(base/'NATIVE_CONTRACT.json') != contract_sha:
        raise ValueError('Contract identity differs')
    if drive.parent_id != parent_id:
        raise ValueError('Transport namespaces differ')
    evidence = base/'lifecycle023'
    evidence.mkdir(exist_ok=False)
    deadlines = [mono+x-epoch for x in
                 (deadline_epoch, exit_deadline_epoch, finalize_deadline_epoch)]
    work_end, exit_end, final_end = deadlines
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), 'Cannot establish owner subreaper')
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    reason = None
    supervisor = None
    poller = None
    last_poll = mono
    initial = False
    buffer = b''

    def polling():
        os.close(read_fd)
        while True:
            stopped = t.poll_stop(api, parent_id, contract_sha, base)
            os.write(write_fd, b'STOP\n' if stopped else b'OK\n')
            if stopped:
                return dict(remote_stop=True)
            time.sleep(poll_seconds)

    def compute():
        return c.run_process(argv=argv, base=base, env=env,
            deadline_epoch=deadline_epoch, exit_deadline_epoch=exit_deadline_epoch,
            no_progress_seconds=no_progress_seconds)

    try:
        poller = _fork(polling, evidence/'POLLER_RESULT.json')
        os.close(write_fd)
        write_fd = None
        c.save(evidence/'POLLER_IDENTITY.json', poller)
        while True:
            now = time.monotonic()
            try:
                buffer += os.read(read_fd, 4096)
            except BlockingIOError:
                pass
            while b'\n' in buffer:
                event, buffer = buffer.split(b'\n', 1)
                last_poll = now
                if event == b'OK':
                    initial = True
                elif event == b'STOP':
                    reason = reason or 'REMOTE_STOP'
                else:
                    reason = reason or 'CONTROL_PROTOCOL_ERROR'
            if _exited(poller):
                reason = reason or 'CONTROL_PROCESS_EXIT'
            if now-last_poll >= network_timeout_seconds + (poll_seconds if initial else 0):
                reason = reason or 'CONTROL_NETWORK_TIMEOUT'
            if (base/'STOP').exists() or (base/'restore/STOP').exists():
                reason = reason or 'LOCAL_STOP'
            if now >= work_end:
                reason = reason or 'ORIGINAL_WORK_DEADLINE'
            if reason:
                c.propagate_stop(base)
                _stop_tree(poller, exit_end)
            if supervisor is None:
                if reason:
                    raise RuntimeError('Control unavailable before worker launch: '+reason)
                if initial:
                    supervisor = _fork(compute, evidence/'SUPERVISOR_RESULT.json')
                    c.save(evidence/'SUPERVISOR_IDENTITY.json', supervisor)
            if supervisor is not None and _exited(supervisor):
                break
            if now >= exit_end:
                raise TimeoutError('Supervisor exit deadline exceeded')
            time.sleep(.02)
        _stop_tree(poller, exit_end)
        # A dead supervisor is insufficient: all adopted descendants must be gone.
        if c.descendants(os.getpid()):
            raise RuntimeError('Owned descendants remain; finalization forbidden')
        worker = json.loads((evidence/'SUPERVISOR_RESULT.json').read_text())
        if not worker.get('ok') or not worker['value'].get('owned_exit_confirmed'):
            raise RuntimeError('Worker exit not confirmed; finalization forbidden')
        c.save(evidence/'EXIT_BARRIER.json', dict(worker_exit_confirmed=True,
            poller_exit_confirmed=True, observed_epoch=time.time(), reason=reason,
            original_deadline_epoch=deadline_epoch))
        final_operation_end = final_end-cleanup_reserve_seconds
        if time.monotonic() >= final_operation_end:
            raise TimeoutError('Finalization deadline expired')
        finalizer = _fork(lambda: t.finalize(drive, base, contract_sha, archive,
                                           finalize_deadline_epoch-cleanup_reserve_seconds),
                          evidence/'FINALIZER_RESULT.json')
        c.save(evidence/'FINALIZER_IDENTITY.json', finalizer)
        while not _exited(finalizer):
            if time.monotonic() >= final_operation_end:
                raise TimeoutError('Finalization timed out; persistence UNKNOWN')
            time.sleep(.02)
        if c.descendants(os.getpid()):
            raise RuntimeError('Finalizer descendants remain; completion forbidden')
        final = json.loads((evidence/'FINALIZER_RESULT.json').read_text())
        if not final.get('ok'):
            raise RuntimeError('Finalization failed: '+final.get('error_type', 'UNKNOWN'))
        result = dict(status='PROCESS_AND_TRANSPORT_COMPLETED', reason=reason,
            worker=worker['value'], finalization=final['value'],
            resource_release_verified=False, scientific_admission=False)
        c.save(evidence/'RESULT.json', result)
        return result
    finally:
        os.close(read_fd)
        if write_fd is not None:
            os.close(write_fd)
        # Even unexpected I/O failure cannot leave known children running.
        if c.descendants(os.getpid()):
            c.propagate_stop(base)
        # Cleanup consumes the caller's existing absolute window, never a new
        # scientific or finalization budget. Expiry is reported as unconfirmed.
        cleanup_end = min(final_end, time.monotonic()+5)
        while (rows := c.descendants(os.getpid())):
            c.signal_owned(rows, signal.SIGKILL)
            for pid in rows:
                try:
                    os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    pass
            if time.monotonic() >= cleanup_end:
                raise TimeoutError('Owner cleanup unconfirmed; preserve raw evidence')
            time.sleep(.02)
