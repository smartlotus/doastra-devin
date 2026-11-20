"""Linux CPU012 engineering wrapper; no provider or scientific operations.

Runs the byte-identical original worker, then archives its entire output tree.
Local STOP is supported; Internet-off host STOP transport is NOT implemented.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tarfile
import time

TOTAL_SECONDS = 2400
FINALIZE_RESERVE = 360
EXIT_RESERVE = 30
PROVIDER_RESERVE = 30
HEADROOM = 3 * 1024**3
SOURCE_SHA = 'd51892053bd1b79836ae2a6f1fda4418191edbc07be61260e3b916b4e99032e5'
CONFIG_SHA = '48662f61f509507978e0a8df43f0d64667d32ead5f12cf2626a6ed461625af3e'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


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
                    stream.write('CAN_CPU_RESTORE_ONLY_012\n')
            except FileExistsError:
                pass


def _supervise_core(argv, output, evidence, work_deadline, exit_deadline, stop_requested):
    """Linux subreaper retains even setsid grandchildren as owned descendants."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), 'Cannot establish child subreaper')
    owner = os.getpid()
    known = {}
    reason = None
    term_at = None
    with (evidence/'WORKER.stdout.log').open('xb') as stdout, (evidence/'WORKER.stderr.log').open('xb') as stderr:
        child = subprocess.Popen(argv, stdout=stdout, stderr=stderr, start_new_session=True)
        first = proc(child.pid)
        if first is None:
            raise RuntimeError('Worker identity unavailable')
        save(evidence/'WORKER_IDENTITY.json', first)
        while True:
            known.update(descendants(owner))
            now = time.monotonic()
            stop = stop_requested() or (output/'STOP').exists() or (output/'restore/STOP').exists()
            if reason is None and (stop or now >= work_deadline):
                reason = 'STOP_REQUESTED' if stop else 'WORK_DEADLINE_FINALIZE_RESERVE'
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


def supervise(argv, output, evidence, work_deadline, exit_deadline, stop_requested):
    # This process is a dedicated supervisor, never embedded in another worker
    # that already owns independent children. The finally path handles even an
    # unexpected logging/procfs exception without abandoning owned descendants.
    if descendants(os.getpid()):
        raise RuntimeError('Dedicated supervisor must start without existing children')
    try:
        return _supervise_core(argv, output, evidence, work_deadline, exit_deadline, stop_requested)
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


class BoundedReader:
    def __init__(self, stream, deadline):
        self.stream, self.deadline = stream, deadline
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        if time.monotonic() >= self.deadline:
            raise TimeoutError('Finalization deadline; retain partial archive')
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def archive_tree(output, evidence, allowed_external, deadline):
    """Full output, logs and sources. Materialize only verified input file links.

    Internal symlinks are retained exactly; restore to the recorded original
    absolute output path, with identical Linux/glibc. No relocation is promised.
    """
    output, evidence = Path(output), Path(evidence)
    entries = []
    for root, prefix in ((output, output.name), (evidence, 'engineering014')):
        if root.exists():
            for path in sorted(root.rglob('*')):
                if root == evidence and path.name.startswith('RECOVERY.tar'):
                    continue
                entries.append((path, prefix+'/'+path.relative_to(root).as_posix()))
    total = 0
    for path, name in entries:
        if path.is_symlink():
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(output.resolve()):
                if str(resolved) not in allowed_external or not resolved.is_file():
                    raise ValueError('Unbound external symlink: '+str(path))
                row = allowed_external[str(resolved)]
                if resolved.stat().st_size != row['bytes'] or sha(resolved) != row['sha256']:
                    raise ValueError('External mounted bytes changed')
                total += resolved.stat().st_size
        elif path.is_file():
            total += path.stat().st_size
        elif not path.is_dir():
            raise ValueError('Unsupported special file in recovery tree')
    estimate = total + len(entries)*2048 + 10240
    if shutil.disk_usage(evidence).free < estimate + HEADROOM:
        raise OSError('Full recovery tar plus original3GiB headroom unavailable')
    temporary = evidence/'RECOVERY.tar.partial'
    manifest = {}
    with tarfile.open(temporary, 'x', format=tarfile.PAX_FORMAT) as tar:
        for path, name in entries:
            if time.monotonic() >= deadline:
                raise TimeoutError('Finalization deadline')
            external = path.is_symlink() and not path.resolve().is_relative_to(output.resolve())
            source = path.resolve() if external else path
            info = tar.gettarinfo(str(source), arcname=name)
            if info.isfile():
                with source.open('rb') as stream:
                    bounded = BoundedReader(stream, deadline)
                    tar.addfile(info, bounded)
                manifest[name] = dict(type='file', bytes=info.size, sha256=bounded.digest.hexdigest(),
                    materialized_external_link=external)
            else:
                tar.addfile(info)
                manifest[name] = dict(type='link' if info.issym() or info.islnk() else 'directory', target=info.linkname)
    # Independent tar-member readback before atomic promotion. Retain a failed
    # partial on timeout or mismatch; never publish it as reusable.
    seen = set()
    with tarfile.open(temporary, 'r:') as tar:
        for member in tar:
            if member.name in seen or member.name not in manifest:
                raise ValueError('Duplicate/unexpected recovery member')
            seen.add(member.name)
            row = manifest[member.name]
            if row['type'] == 'file':
                if not member.isfile():
                    raise ValueError('Recovery file type changed')
                with tar.extractfile(member) as stream:
                    reader = BoundedReader(stream, deadline)
                    while reader.read(1024**2):
                        pass
                if member.size != row['bytes'] or reader.digest.hexdigest() != row['sha256']:
                    raise ValueError('Recovery member readback mismatch')
            elif member.linkname != row['target']:
                raise ValueError('Recovery link target changed')
    if seen != set(manifest):
        raise ValueError('Recovery membership differs')
    with temporary.open('rb') as stream:
        reader = BoundedReader(stream, deadline)
        while reader.read(1024**2):
            pass
    target = evidence/'RECOVERY.tar'
    temporary.rename(target)
    result = dict(status='FULL_TREE_ARCHIVED_AND_READBACK_VERIFIED', bytes=target.stat().st_size,
        sha256=reader.digest.hexdigest(), members=manifest, restore_absolute_path=str(output),
        installed_environment_present=(output/'restore/work/venv').is_dir(),
        resource_release_verified=False)
    save(evidence/'RECOVERY.json', result)
    return result


def verify_inputs(bundle, config):
    if sha(bundle/'SOURCE_SHA256.json') != SOURCE_SHA or sha(config) != CONFIG_SHA:
        raise ValueError('Original CPU012 source/config binding changed')
    source = json.loads((bundle/'SOURCE_SHA256.json').read_text())
    for row in source['files']:
        path = bundle/row['path']
        if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Frozen source changed')
    c = json.loads(config.read_text())
    if c['output'] != '/kaggle/working/can_runtime012' or c['cpu_only'] is not True or c['execute'] is not True:
        raise ValueError('Original CPU012 scope required')
    assets = json.loads((bundle/'ASSETS.json').read_text())
    allowed = {str(Path(path).resolve()): assets['libraries'][original]
        for original, path in c['external_library_paths'].items()}
    return c, allowed, source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--wrapper-sha256', required=True)
    args = parser.parse_args()
    started = time.monotonic()
    if sys.platform != 'linux' or sha(__file__) != args.wrapper_sha256:
        raise ValueError('Pinned Linux engineering wrapper required')
    bundle, config = Path(args.bundle).resolve(), Path(args.config).resolve()
    if bundle != Path('/kaggle/working/can_cpu012_engineering014_bundle') or config != bundle/'CONFIG.json':
        raise ValueError('Original read-only input mount required')
    c, allowed, source = verify_inputs(bundle, config)
    output = Path(c['output'])
    evidence = Path('/kaggle/working/can_cpu012_engineering014')
    if output.exists() or evidence.exists():
        raise FileExistsError('Existing attempt retained; never replay')
    evidence.mkdir()
    stop = [False]
    def request_stop(signum, frame):
        stop[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    save(evidence/'BINDING.json', dict(wrapper_sha256=args.wrapper_sha256,
        source_manifest_sha256=SOURCE_SHA, config_sha256=CONFIG_SHA,
        provider_seconds=TOTAL_SECONDS, work_seconds=TOTAL_SECONDS-FINALIZE_RESERVE,
        finalize_reserve_seconds=FINALIZE_RESERVE, exit_reserve_seconds=EXIT_RESERVE,
        provider_persistence_reserve_seconds=PROVIDER_RESERVE,
        model_calls=0, simulator_calls=0, qualification_calls=0, gpu_calls=0,
        remote_stop_transport=False, automatic_replay=False))
    sources = evidence/'source'; sources.mkdir()
    for row in source['files']:
        shutil.copyfile(bundle/row['path'], sources/row['path'])
    for path in (bundle/'SOURCE_SHA256.json', config, Path(__file__)):
        shutil.copyfile(path, sources/path.name)
    result = None
    failure = None
    try:
        result = supervise([sys.executable, '-B', str(bundle/'worker.py'), '--config', str(config),
            '--config-sha256', CONFIG_SHA], output, evidence,
            started+TOTAL_SECONDS-FINALIZE_RESERVE,
            started+TOTAL_SECONDS-FINALIZE_RESERVE+EXIT_RESERVE,
            lambda: stop[0] or (evidence/'STOP').exists())
    except BaseException as exc:
        failure = dict(error_type=type(exc).__name__, message=str(exc))
        save(evidence/'SUPERVISION_FAILURE.json', failure)
        if not descendants(os.getpid()):
            result = dict(returncode=None, reason='SUPERVISION_FAILED_OWNED_TREE_EXITED',
                owned_exit_confirmed=True)
            save(evidence/'WORKER_EXIT_AFTER_FAILURE.json', result)
    # No archive while processes may mutate output. Failure evidence stays.
    if result is None:
        return 2
    try:
        archive = archive_tree(output, evidence, allowed, started+TOTAL_SECONDS-PROVIDER_RESERVE)
        complete = output/'reports/COMPLETE.json'
        acceptance = output/'reports/ACCEPTANCE.json'
        success = (result['returncode'] == 0 and complete.is_file() and acceptance.is_file()
            and json.loads(complete.read_text())['acceptance_sha256'] == sha(acceptance))
        save(evidence/'FINAL.json', dict(status='CPU_RESTORED_FULL_ARCHIVE_NOT_SCIENCE' if success else 'PARTIAL_FULL_TREE_PRESERVED',
            recovery_sha256=archive['sha256'], elapsed_seconds=time.monotonic()-started,
            resource_release_verified=False, remote_stop_transport=False))
        return 0 if success else 2
    except BaseException as exc:
        save(evidence/'FINALIZE_FAILURE.json', dict(error_type=type(exc).__name__,
            message=str(exc), partial_retained=True, resource_release_verified=False))
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
