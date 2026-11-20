"""New M1 supervisor: original native worker, API storage, one bounded CPU lease."""
from pathlib import Path
import ctypes.util
import json
import os
import signal
import shutil
import subprocess
import sys
import time

from scripts.colab_cli_20261020.cloud_saved_timing import unpack, stop_owned_child
from scripts.colab_cli_20261020.m1_transport import (
    Provider, evidence_archive, load_transport, read, require, sha, verify_short_lease)
from scripts.colab_cli_20261020.saved_timing_control import write

ROOT = Path('/content/pusht_m1_transport_v2_20261021')


def main(config_path=None):
    config_path = Path(config_path or sys.argv[1])
    config = read(config_path)
    require(sha(config_path) == os.environ['M1_CONFIG_SHA256'], 'Deployment config drift')
    require(sys.platform == 'linux' and sys.version_info[:2] == (3, 13),
            'Original Linux CPython3.13 required')
    require(not ROOT.exists(), 'Immutable M1 attempt; no automatic replay')
    ROOT.mkdir()
    auth = read(config['authorization_path'])
    hard_deadline = auth['hard_deadline']
    require(auth['maximum_cpu_assignments'] == 1 and auth['maximum_gpu_assignments'] == 0
            and auth['maximum_lease_seconds'] == 900 and auth['native_seconds'] == 180
            and auth['maximum_shared_account_decrease_cu'] == .5,
            'Only M1 finite diagnostic scope is permitted')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError()))
    signal.setitimer(signal.ITIMER_REAL, max(.001, hard_deadline - 150 - time.time()))
    provider = None
    child = None
    forced = None
    error = None
    provider_error = None
    started = time.time()
    dispatched = False
    stage = 'STORAGE_PROBE'

    def guard(reserve=210):
        now = time.time()
        control = read(config['control_path'])
        require(now < hard_deadline - reserve and control['valid_until'] >= now
                and control['continue_work'] is True
                and control['contract_id'] == auth['contract_id']
                and control['endpoint'] == auth['endpoint'],
                'M1 stop, stale cost control, or finite lease exhausted')

    def command(args, name, seconds):
        guard()
        require(shutil.disk_usage(ROOT).free >= 8 * 1024**3, '8GiB VM reserve required')
        with (ROOT / (name + '.log')).open('x') as log:
            process = subprocess.Popen(list(map(str, args)), stdout=log, stderr=subprocess.STDOUT)
            until = min(time.time() + seconds, hard_deadline - 210)
            try:
                while process.poll() is None:
                    guard()
                    require(time.time() < until, 'Preparation stage timeout: ' + name)
                    time.sleep(.25)
            finally:
                if process.poll() is None:
                    stop_owned_child(process)
        require(process.returncode == 0, 'Exact environment preparation failed: ' + name)

    def phase(name):
        nonlocal stage
        stage = name
        write(ROOT / 'STATE.json', dict(task='M1', stage=stage, endpoint=auth['endpoint'],
              wall=time.time(), formal_updates=0, scientific_roots=0), replace=True)

    try:
        phase('STORAGE_PROBE')
        guard()
        require(shutil.disk_usage(ROOT).free >= 8 * 1024**3, '8GiB VM reserve required')
        Path(config['access_path']).chmod(0o600)
        require(sha(config['access_path']) == config['access_sha256'], 'Private access publication drift')
        verify_short_lease(config['access_path'], hard_deadline)
        write(ROOT / 'ACCESS_PUBLICATION.json', dict(endpoint=auth['endpoint'],
              sha256=config['access_sha256'], vm_readback_verified=True, mode='0600',
              contains_refresh_token=False))
        module = load_transport(config['transport_path'], config['transport_sha256'])
        provider = Provider(module, config['access_path'], config['namespace_path'],
                            config['namespace_sha256'], ROOT / 'private', hard_deadline)
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        write(ROOT / 'PROBE.json', dict(task='M1', endpoint=auth['endpoint'], boot_id=boot,
                                       contract_id=auth['contract_id']))
        probe = provider.put(ROOT / 'PROBE.json', config['generation'] + '-probe', 4096)
        write(ROOT / 'PROVIDER_PROBE_RECEIPT.json', probe)
        guard()
        phase('SOURCE_PERSISTENCE')
        archive = ROOT / 'science.tar'
        source_receipt = provider.get(config['science_ref'], archive)
        require(sha(archive) == config['bundle_sha256'], 'Original science bundle drift')
        source_receipt['file_id'] = config['science_ref']['file_id']
        write(ROOT / 'SOURCE_RECEIPT.json', source_receipt)
        bundle = ROOT / 'bundle'
        unpack(archive, bundle, 32 * 1024**2)
        manifest = read(bundle / 'BUNDLE_MANIFEST.json')
        require(manifest['contract_id'] == auth['contract_id'], 'Original diagnostic ID differs')
        for asset in manifest['assets']:
            path = bundle / asset['path']
            path.resolve().relative_to(bundle.resolve())
            require(path.stat().st_size == asset['bytes'] and sha(path) == asset['sha256'],
                    'Frozen science bundle member drift')
        env = read(bundle / 'NATIVE_ENVIRONMENT_ARCHIVE.json')
        phase('ENVIRONMENT_PROVIDER_RESTORE')
        reference = config['environment_ref']
        require(reference['sha256'] == env['sha256'] and reference['bytes'] == env['bytes'],
                'Resolved input is not the original environment')
        environment = ROOT / 'environment.tar'
        restore = provider.get(reference, environment)
        wheels = ROOT / 'wheels'
        unpack(environment, wheels, 128 * 1024**2)
        require(sha(wheels / 'manifest.json') == env['manifest_sha256'],
                'Exact environment manifest drift')
        for asset in read(wheels / 'manifest.json')['assets']:
            path = wheels / asset['path']
            path.resolve().relative_to(wheels.resolve())
            require(path.stat().st_size == asset['bytes'] and sha(path) == asset['sha256'],
                    'Frozen environment wheel drift')
        phase('ENVIRONMENT_INSTALL')
        command([sys.executable, '-m', 'venv', '--without-pip', ROOT / 'venv'], 'venv', 30)
        python = ROOT / 'venv/bin/python'
        command([sys.executable, '-m', 'pip', '--python', python, 'install', '--no-index',
                 '--require-hashes', '--find-links', wheels, '-r', wheels / 'requirements.lock'],
                'restore_exact_wheels', 90)
        command([sys.executable, '-m', 'pip', '--python', python, 'check'], 'pip_check', 20)
        if ctypes.util.find_library('OSMesa') is None:
            command(['apt-get', 'update', '-qq'], 'apt_index', 45)
            command(['apt-get', 'install', '-y', '--no-install-recommends', 'libosmesa6'],
                    'osmesa', 45)
        write(ROOT / 'ENVIRONMENT_RESTORED.json', dict(
            status='PROVIDER_BYTES_RESTORED_NOT_NATIVE_QUALIFIED', input=restore, native_calls=0))
        provider.put(ROOT / 'ENVIRONMENT_RESTORED.json', config['generation'] + '-environment', 8192)
        guard(reserve=400)
        write(ROOT / 'NATIVE_ATTEMPT.json', dict(status='OPENED_BEFORE_NATIVE_DISPATCH',
              contract_id=auth['contract_id'], endpoint=auth['endpoint'], scientific_roots=0))
        provider.put(ROOT / 'NATIVE_ATTEMPT.json', config['generation'] + '-opened', 8192)
        guard(reserve=400)
        phase('NATIVE_TIMING_DIAGNOSTIC')
        process_env = dict(os.environ, PYTHONPATH=str(bundle), MUJOCO_GL='osmesa',
                           PYOPENGL_PLATFORM='osmesa', PYTHONDONTWRITEBYTECODE='1',
                           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        with (ROOT / 'worker_stdout.log').open('x') as log:
            child = subprocess.Popen([str(python), '-B', '-m',
                'scripts.colab_cli_20261020.saved_timing_native', 'run',
                '--package', str(bundle / 'fixture_package'),
                '--contract', str(bundle / 'DIAGNOSTIC_CONTRACT.json'),
                '--authorization', config['authorization_path'], '--output', str(ROOT / 'run')],
                cwd=bundle, env=process_env, stdout=log, stderr=subprocess.STDOUT)
            dispatched = True
            native_until = time.time() + 180
            write(ROOT / 'WORKER_DISPATCH.json', dict(pid=child.pid, boot_id=boot,
                  endpoint=auth['endpoint'], started_wall=time.time(), native_until=native_until))
            while child.poll() is None:
                guard()
                if time.time() >= native_until:
                    forced = 'EXTERNAL180S_LIMIT'
                    stop_owned_child(child)
                    break
                time.sleep(.25)
    except BaseException as exc:
        # Do not serialize network messages, OAuth URIs, headers or short credentials.
        error = type(exc).__name__
    finally:
        if child is not None and child.poll() is None:
            forced = forced or 'SUPERVISOR_ERROR'
            stop_owned_child(child)
        result = dict(status='NATIVE_OPENED_CHECK_RAW_RESULT' if dispatched else 'NO_NATIVE_DISPATCH',
            task='M1', contract_id=auth['contract_id'], endpoint=auth['endpoint'],
            started_wall=started, exited_wall=time.time(), worker_started=dispatched,
            worker_returncode=child.poll() if child else None, forced_stop=forced,
            error_type=error, last_stage=stage, formal_updates=0, scientific_roots=0,
            old_gate='FAIL_UNCHANGED', storage='LOCAL_UNTIL_PROVIDER_COMMIT')
        write(ROOT / 'CLOUD_EXIT.json', result)
        if provider is not None:
            try:
                # A whole supervisor alarm bounds hanging provider I/O; original owner releases VM.
                require(time.time() < hard_deadline - 120, 'Closeout window exhausted')
                signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError()))
                signal.setitimer(signal.ITIMER_REAL, min(60, hard_deadline - 120 - time.time()))
                archive = ROOT / 'EVIDENCE.tar'
                evidence_archive(ROOT, archive)
                receipt = provider.put(archive, config['generation'] + '-evidence', 4 * 1024**2)
                write(ROOT / 'PROVIDER_FINAL_RECEIPT.json', receipt)
            except BaseException as exc:
                provider_error = type(exc).__name__
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        print(json.dumps(dict(result, provider_closeout_error_type=provider_error)), flush=True)
    if error or forced or provider_error or child is None or child.returncode:
        raise SystemExit(1)


if __name__ == '__main__':
    # This process owns only preparation/native child and bounded persistence.
    # VM release still requires the existing local Windows/WSL controller.
    main()
