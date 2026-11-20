"""Root-admitted cloud execution of unchanged forward090; no implicit authorization."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import tarfile

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / 'reports/b2_kaggle_20261026/student_forward073/revision006/final001'
HELPERS = ROOT / 'research/b2_kaggle_20261026/student_forward093'
SCOPE = 'reports/b2_kaggle_20261026/student_forward090/SCOPE_PREPARED_007.json'
SCOPE_SHA = 'a57f4d11d213a55f16c16ac3ddf131b08b1ee440f2206be24e23950f232b675a'
ENV_SHA = '008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c'
SOURCE_COPY_BYTES = 50203915
MIN_RETAINED_FLOOR = 1024**3
# worker090 enforces its own 900 s lifetime; this is the outer wall-clock allowance.
FORWARD_WINDOW_SECONDS = 950
# worker090 enforces its own 900 s lifetime; this is the outer wall-clock allowance.
BOOTSTRAP_PROBE = (
    'import os,sys,importlib.util,json;'
    'assert sys.platform=="linux" and sys.implementation.name=="cpython";'
    'assert sys.version_info[:2]==(3,13);'
    'assert importlib.util.find_spec("pip") is not None;'
    'assert os.path.realpath(sys.executable)==os.path.realpath(sys.argv[1]);'
    'print(json.dumps(dict(python=sys.version,executable=sys.executable,'
    'implementation=sys.implementation.name,pip=True)))')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def validate_sources():
    binding = read(Path(__file__).with_name('SOURCE_BINDING.json'))
    for name, expected in binding.items():
        require(sha(ROOT / name) == expected, 'Deployment source drift: ' + name)
    return binding


def validate_receipt(receipt, work, mounts, now=None):
    """Root claim, not cryptographic proof of its author; never generated here."""
    now = time.time() if now is None else now
    require(receipt.get('issuer') == 'Root' and receipt.get('authorized') is True,
            'Root-issued resource receipt required')
    require(receipt.get('scope_sha256') == SCOPE_SHA and receipt.get('device') == 'cuda', 'Wrong scope/device')
    require(receipt.get('worker_seconds') == 900 and receipt.get('max_chunks') == 300
            and receipt.get('retries') == 0, 'Frozen budget differs')
    require(receipt.get('single_writer_confirmed') is True and receipt.get('quota_confirmed') is True,
            'Root resource/single-writer admission missing')
    require(receipt.get('setup_allocation_authorized') is True and receipt.get('execution_mode') in ('setup_only', 'setup_then_forward')
            and (receipt['execution_mode'] == 'setup_only' or receipt.get('conditional_forward_authorized') is True),
            'Root must admit setup allocation and conditional forward separately')
    peak, retained = receipt.get('installed_peak_bytes'), receipt.get('retained_floor_bytes')
    require(type(peak) is int and peak > 0, 'Root must budget the installed peak footprint')
    require(type(retained) is int and retained >= MIN_RETAINED_FLOOR,
            'Root must budget a retained free-space floor of at least 1 GiB')
    require(receipt.get('setup_min_free_bytes', 0) >= peak + retained + SOURCE_COPY_BYTES,
            'Setup reserve must cover installed peak, source copy and retained floor')
    require(receipt.get('provider_task_identity') and receipt.get('release_owner') == 'Root'
            and receipt.get('output_retrieval_plan') and receipt.get('lifecycle_control_verified') is True
            and receipt.get('lifecycle_evidence_sha256'), 'Provider lifecycle binding required')
    for key in ('issued_epoch', 'expires_epoch', 'setup_seconds', 'setup_min_free_bytes'):
        value = receipt.get(key)
        require(type(value) in (int, float) and math.isfinite(value), 'Finite ' + key + ' required')
    require(receipt['issued_epoch'] <= now < receipt['expires_epoch'], 'Stale/future admission')
    require(0 < receipt['setup_seconds'] <= 1800 and receipt['setup_min_free_bytes'] >= 1024**3,
            'Explicit bounded setup time/space required')
    require(receipt.get('work_root') == str(work) and receipt.get('mounts_sha256') == sha(mounts),
            'Root receipt path/mount binding differs')
    require(receipt.get('execution_wrapper_sha256') == sha(__file__), 'Wrapper not admitted')
    require(receipt.get('source_binding_sha256') == sha(Path(__file__).with_name('SOURCE_BINDING.json')),
            'Bundle/helper source binding not admitted')


def kill_owned(proc):
    # Linux children inherit the new session/group, including frozen066's child
    # and environment_restore's pip subprocess. Never discover/kill by name.
    if os.name == 'posix':
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif proc.poll() is None:
        # Windows path is only for harmless local fixture verification.
        subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
    if proc.poll() is None:
        proc.wait(timeout=10)


def run_owned(command, cwd, evidence, name, deadline, stop, floor=0):
    """One launch, bounded lifetime, durable evidence, and owned group cleanup."""
    start = time.monotonic()
    require(deadline > start, 'Phase budget exhausted before launch')
    require(not stop.exists(), 'STOP before launch')
    record = dict(command=list(map(str, command)), started_epoch=time.time(), retry_allowed=False)
    write(evidence / (name + '_INTENT.json'), record)
    proc = None
    reason = 'FAILED_TO_START'
    try:
        with (evidence / (name + '.log')).open('xb') as log:
            proc = subprocess.Popen(record['command'], cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=os.name == 'posix',
                creationflags=0 if os.name == 'posix' else subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW,
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
                         TRANSFORMERS_OFFLINE='1', PIP_NO_INDEX='1', PIP_NO_CACHE_DIR='1'))
            write(evidence / (name + '_PROCESS.json'), dict(pid=proc.pid, created_epoch=time.time(),
                  group_id=proc.pid, ownership='new Popen process group', command=record['command']))
            reason = 'EXITED'
            while proc.poll() is None:
                if stop.exists():
                    reason = 'STOP'
                    break
                if time.monotonic() >= deadline:
                    reason = 'TIMEOUT'
                    break
                if floor and shutil.disk_usage(evidence).free < floor:
                    reason = 'DISK_FLOOR'
                    break
                time.sleep(min(.1, max(0, deadline-time.monotonic())))
    except BaseException as exc:
        record.update(error_type=type(exc).__name__, error=str(exc))
        reason = 'SUPERVISION_ERROR'
        raise
    finally:
        if proc is not None:
            kill_owned(proc)
        record.update(reason=reason, returncode=None if proc is None else proc.returncode,
                      elapsed_seconds=time.monotonic()-start)
        write(evidence / (name + '_EXIT.json'), record)
    if reason == 'TIMEOUT':
        return 124
    if reason != 'EXITED':
        return 125
    return proc.returncode if proc.returncode >= 0 else 128-proc.returncode


def setup_floor(receipt):
    """Free space to keep while children run, never the pre-install reserve."""
    return receipt['retained_floor_bytes']


def bootstrap_probe_command(python):
    """Probe identity, implementation and pip; the path itself is not trusted by name."""
    return [str(python), '-B', '-c', BOOTSTRAP_PROBE, str(python)]


def verify_bootstrap_python(python):
    """Reject anything that is not the observed Linux CPython 3.13 + pip interpreter."""
    try:
        result = subprocess.run(bootstrap_probe_command(python), capture_output=True,
                                text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError('Bootstrap interpreter unusable: ' + type(exc).__name__)
    require(result.returncode == 0,
            'Bootstrap interpreter must be Linux CPython 3.13 with pip: ' + result.stderr.strip()[-400:])
    return json.loads(result.stdout)


def forward_status(output, process_code):
    if process_code:
        return process_code
    # Frozen066 main() returns zero even when its child fails. Inspect its receipt.
    supervisor = read(output / 'SUPERVISOR.json')
    require(supervisor['scope_sha256'] == SCOPE_SHA, 'Supervisor scope differs')
    if supervisor['reason'] == 'TIMEOUT':
        return 124
    if supervisor['reason'] != 'EXITED':
        return 125
    if supervisor['returncode'] != 0:
        return supervisor['returncode'] if supervisor['returncode'] > 0 else 128-supervisor['returncode']
    receipt = read(output / 'MODEL_EXECUTION_RECEIPT.json')
    require(receipt['status'] == 'COMPLETE_ACTUAL_FORWARD' and receipt['scope_sha256'] == SCOPE_SHA
            and receipt['confirmed_queries'] == receipt['confirmed_chunks'] == 300,
            'Incomplete actual forward receipt')
    require(receipt['prediction_sha256'] == sha(output / 'PREDICTIONS.json'), 'Prediction hash differs')
    require(receipt['environment_sha256'] == sha(output / 'ENVIRONMENT.json'), 'Runtime evidence hash differs')
    return 0


def persist_evidence(work):
    """Small write-once provider-output capsule; excludes installed runtime/input assets."""
    work = Path(work)
    rows = {}
    selected = []
    for folder in (work, work/'runtime', work/'forward090'):
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.is_file() and not path.is_symlink() and path.suffix in ('.json', '.log'):
                    selected.append(path)
    require(sum(p.stat().st_size for p in selected) <= 64*1024**2, 'Evidence capsule exceeds 64MiB; retain original work')
    for path in selected:
        rows[path.relative_to(work).as_posix()] = dict(bytes=path.stat().st_size, sha256=sha(path))
    write(work/'OUTPUT_INDEX.json', dict(files=rows, provider_release_verified=False, readback_required=True))
    archive = work.parent/(work.name+'-evidence.tar')
    with tarfile.open(archive, 'x') as stream:
        for path in selected+[work/'OUTPUT_INDEX.json']:
            stream.add(path, arcname=path.relative_to(work).as_posix(), recursive=False)
    write(work.parent/(work.name+'-evidence.json'), dict(archive=archive.name, bytes=archive.stat().st_size,
          sha256=sha(archive), provider_release_verified=False, output_readback_verified=False))
    return archive


def execute(resource, mounts, work, environment_root, bootstrap_python):
    work = Path(work).resolve()
    resource, mounts = Path(resource).resolve(), Path(mounts).resolve()
    receipt = read(resource)
    validate_receipt(receipt, work, mounts)
    validate_sources()
    require(sys.platform == 'linux', 'Cloud Linux execution only; no local model fallback')
    work.relative_to('/kaggle/working')
    require(work != Path('/kaggle/working') and not work.exists(), 'Fresh scoped work root required')
    environment_root = Path(environment_root).resolve()
    environment_root.relative_to('/kaggle/input')
    require(receipt.get('environment_root') == str(environment_root)
            and receipt.get('bootstrap_python') == str(bootstrap_python), 'Bootstrap path not admitted')
    require(Path(bootstrap_python).is_absolute(), 'Absolute bootstrap interpreter path required')
    verify_bootstrap_python(bootstrap_python)
    require(receipt.get('environment_dataset') == 'lotus30/doastra-original-cp313-environment-20261024-v2/1',
            'Pinned environment dataset required')
    require(shutil.disk_usage(work.parent).free >= receipt['setup_min_free_bytes'], 'Setup reserve unavailable')
    work.mkdir()
    with (work / 'ROOT_RESOURCE_RECEIPT.json').open('xb') as stream:
        stream.write(resource.read_bytes())
    with (work / 'ROOT_MOUNTS.json').open('xb') as stream:
        stream.write(mounts.read_bytes())
    resource, mounts = work/'ROOT_RESOURCE_RECEIPT.json', work/'ROOT_MOUNTS.json'
    setup_deadline = time.monotonic()+receipt['setup_seconds']
    stop = work/'STOP'
    phase = 'materialize'
    code = 125
    try:
        material = read(BUNDLE/'MATERIALIZATION.json')
        commands = [
            ('bootstrap_probe', bootstrap_probe_command(bootstrap_python)),
            ('materialize', [bootstrap_python, '-B', HELPERS/'cloud_materialize.py', 'materialize-cloud',
                '--bundle', BUNDLE, '--mounts', mounts, '--destination', work/'staged',
                '--archive-mode', 'symlink', '--max-copy-bytes', str(material['copy_bytes']['symlink'])]),
            ('restore', [bootstrap_python, '-B', '-c',
                'import sys,json;sys.path.insert(0,sys.argv[1]);from environment_restore import prepare;'
                'prepare(sys.argv[2],sys.argv[3],sys.argv[4],json.load(open(sys.argv[1]+"/RUNTIME_SPEC.json")))',
                BUNDLE, environment_root, work/'runtime', ENV_SHA]),
            ('runtime_probe', [work/'runtime/venv/bin/python', '-B', HELPERS/'overlay.py', 'check-runtime',
                '--bundle', BUNDLE, '--output', work/'RUNTIME_PROBE.json'])]
        for phase, command in commands:
            # setup_min_free_bytes is the pre-install reserve (checked above); the
            # running floor is the smaller retained floor the reserve already covers.
            code = run_owned(command, ROOT, work, phase, setup_deadline, stop, setup_floor(receipt))
            if code:
                return code
        # Recheck expiration and exact receipt after setup; never issue a receipt ourselves.
        validate_receipt(read(resource), work, mounts)
        if receipt['execution_mode'] == 'setup_only':
            phase = 'setup_qualified_no_forward'
            code = 0
            return code
        phase = 'forward090'
        staged = work/'staged'
        code = run_owned([work/'runtime/venv/bin/python', '-B',
            staged/'research/b2_kaggle_20261026/student_forward090/worker.py', '--run', staged/SCOPE,
            '--resource-receipt', resource, '--output', work/'forward090'], staged, work, phase,
            time.monotonic()+FORWARD_WINDOW_SECONDS, stop, setup_floor(receipt))
        code = forward_status(work/'forward090', code)
        return code
    except BaseException as exc:
        code = 125
        write(work/'FAILED.json', dict(phase=phase, error_type=type(exc).__name__, error=str(exc), retry_allowed=False))
        raise
    finally:
        write(work/'EXECUTION091.json', dict(phase=phase, returncode=code,
              status=('SETUP_QUALIFIED_NO_FORWARD' if phase == 'setup_qualified_no_forward' else 'FORWARD_COMPLETE_PENDING_SCIENTIFIC_RECEIVE') if code == 0 else 'FAILED_NO_RETRY',
              scope_sha256=SCOPE_SHA, training_success_claim=False, provider_release_verified=False))
        persist_evidence(work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('resource-receipt', 'mounts', 'work-root', 'environment-root', 'bootstrap-python'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    try:
        return execute(args.resource_receipt, args.mounts, args.work_root, args.environment_root, args.bootstrap_python)
    except Exception as exc:
        print(json.dumps(dict(status='REFUSED_OR_FAILED', error_type=type(exc).__name__, error=str(exc))), file=sys.stderr)
        return 125


if __name__ == '__main__':
    sys.exit(main())
