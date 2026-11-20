"""Bound one Linux MX preparation tree, including reparented installer descendants."""
import ctypes
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def record(path, value):
    pending = path.with_suffix(path.suffix + '.pending')
    with pending.open('x', encoding='utf8') as stream:
        json.dump(value, stream);stream.flush();os.fsync(stream.fileno())
    os.link(pending, path)
    pending.unlink()


def process(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=pid, state=fields[0], parent=int(fields[1]), group=int(fields[2]),
                    session=int(fields[3]), start_ticks=int(fields[19]))
    except (FileNotFoundError, ProcessLookupError):
        return None


def identity(pid):
    value = process(pid)
    if value is None:
        return None
    return {k: value[k] for k in ('pid', 'group', 'session', 'start_ticks')}


def owned_processes(group):
    snapshot = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        value = process(int(path.name))
        if value:
            snapshot[value['pid']] = value
    owned = {group}
    while True:
        found = {pid for pid, value in snapshot.items()
                 if value['parent'] in owned or value['session'] == group}
        if found <= owned:
            break
        owned.update(found)
    return [snapshot[pid] for pid in owned if pid in snapshot and snapshot[pid]['state'] != 'Z']


def members(group):
    return [value['pid'] for value in owned_processes(group)]


def signal_descendants(owner, sig):
    if identity(owner['pid']) != owner:
        raise RuntimeError('Owned anchor identity changed before descendant signal')
    for value in owned_processes(owner['pid']):
        pid = value['pid']
        if pid == owner['pid']:
            continue
        before = {k: value[k] for k in ('pid', 'group', 'session', 'start_ticks')}
        if identity(pid) == before:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass


def self_deadline(root):
    """The anchor also expires if its controlling process disappears."""
    owner = identity(os.getpid())
    try:
        record(root / 'ANCHOR_DEADLINE.json', dict(reason='hard_deadline', automatic_replay=False))
    finally:
        until = time.monotonic() + 5
        while any(pid != os.getpid() for pid in members(os.getpid())):
            signal_descendants(owner, signal.SIGKILL)
            if time.monotonic() >= until:
                break
            time.sleep(.05)
        os.kill(os.getpid(), signal.SIGKILL)


def anchor(root):
    """Retain session identity until the supervisor closes all owned descendants."""
    root = Path(root)
    # Adopt orphaned descendants even when an installer creates another session.
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), 'Cannot retain installer descendants')
    # Caught handlers reset to default across exec; installers do not inherit IGN.
    signal.signal(signal.SIGTERM, lambda *_: None)
    signal.signal(signal.SIGINT, lambda *_: None)
    record(root / 'ANCHOR_READY.json', dict(pid=os.getpid()))
    cfg = json.loads((root / 'COMMAND.json').read_bytes())
    try:
        child = subprocess.Popen(cfg['argv'], cwd=cfg['cwd'])
        try:
            code = child.wait(timeout=max(.001, cfg['anchor_deadline'] - time.monotonic()))
        except subprocess.TimeoutExpired:
            self_deadline(root)
        result = dict(returncode=code, error_type=None)
    except BaseException as error:
        result = dict(returncode=None, error_type=type(error).__name__)
    record(root / 'EXECUTED.json', result)
    while not (root / 'CLOSE_ANCHOR').exists():
        if time.monotonic() >= cfg['anchor_deadline']:
            self_deadline(root)
        time.sleep(.05)


def close_group(child, owner, root, grace):
    if identity(child.pid) != owner or owner['group'] != child.pid or owner['session'] != child.pid:
        raise RuntimeError('Owned preparation anchor identity lost; no signal')
    if not (root / 'ANCHOR_READY.json').exists():
        # No command can start before READY; kill is atomic for the new session.
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=5)
        if members(child.pid):
            raise RuntimeError('Unready preparation group did not close')
        return True
    signal_descendants(owner, signal.SIGTERM)
    until = time.monotonic() + grace
    forced = False
    while True:
        if identity(child.pid) != owner:
            raise RuntimeError('Owned preparation anchor exited before group closeout')
        others = [pid for pid in members(child.pid) if pid != child.pid]
        if not others:
            (root / 'CLOSE_ANCHOR').touch(exist_ok=False)
            child.wait(timeout=5)
            if members(child.pid):
                raise RuntimeError('Preparation group still has a live process')
            return forced
        if time.monotonic() >= until:
            forced = True
            signal_descendants(owner, signal.SIGKILL)
            if time.monotonic() >= until + 5:
                raise RuntimeError('Preparation descendants remain after SIGKILL')
        time.sleep(.05)


def run(argv, root, *, cwd, env, seconds, stop, grace=5):
    if sys.platform != 'linux':
        raise ValueError('MX preparation process-group controller requires Linux')
    if (type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= 1800
            or type(grace) not in (int, float) or not math.isfinite(grace) or not 0 < grace <= 10):
        raise ValueError('Finite preparation limit <=1800s and grace <=10s required')
    root, stop = Path(root).resolve(), Path(stop).resolve()
    if stop.exists():
        raise RuntimeError('STOP before preparation dispatch')
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    record(root / 'COMMAND.json', dict(argv=list(map(str, argv)), cwd=str(Path(cwd).resolve()),
        anchor_deadline=started + seconds + grace + 5))
    record(root / 'INTENT.json', dict(seconds=seconds, grace=grace, automatic_replay=False,
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))
    timed_out = stopped = False
    owner = None
    result = None
    orphaned = False
    with (root / 'CHILD.log').open('xb') as log:
        child = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--anchor', str(root)],
            cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            owner = identity(child.pid)
            if owner is None:
                raise RuntimeError('Preparation anchor exited before identity capture')
            record(root / 'OWNER.json', owner)
            while True:
                stopped = stop.exists()
                timed_out = time.monotonic() - started >= seconds
                if stopped or timed_out:
                    break
                if (root / 'EXECUTED.json').exists():
                    result = json.loads((root / 'EXECUTED.json').read_bytes())
                    orphaned = any(pid != child.pid for pid in members(child.pid))
                    break
                if child.poll() is not None:
                    raise RuntimeError('Preparation anchor ended without command receipt')
                time.sleep(min(.1, seconds))
        finally:
            if owner is not None:
                forced = close_group(child, owner, root, grace)
                log.flush();os.fsync(log.fileno())
                record(root / 'GROUP_CLOSED.json', dict(owner=owner, forced=forced,
                    anchor_returncode=child.returncode, live_group_members=members(child.pid)))
    # Recheck STOP after closeout; a late request must not admit a next phase.
    stopped = stopped or stop.exists()
    if result is None and (root / 'EXECUTED.json').exists():
        result = json.loads((root / 'EXECUTED.json').read_bytes())
    code = result.get('returncode') if result else None
    success = code == 0 and not stopped and not timed_out and not forced and not orphaned
    status = dict(status='PREPARATION_EXITED' if success else 'PREPARATION_FAILED_OR_STOPPED',
        returncode=code, stopped=stopped, timed_out=timed_out, forced=forced, orphaned_descendants=orphaned,
        elapsed_seconds=time.monotonic()-started, group_closed=True, automatic_replay=False)
    record(root / 'EXIT.json', status)
    return status


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--anchor':
        raise SystemExit('Internal owned preparation anchor only')
    anchor(sys.argv[2])
