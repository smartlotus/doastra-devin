"""New IO revision: provider-staged science, small deployment, startup journal."""
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
import traceback

from scripts.colab_cli_20261020 import m1_control as base
from scripts.colab_cli_20261020.m1_transport import read, require, sha

ROOT = base.ROOT
BASE = base.BASE
PLAN = ROOT / 'plans/pusht_pool_a160_20261021_v1/m1_transport_v2'
LOCAL = ROOT / '.runtime/pusht_m1_transport_v2_20261021'
REPORT = ROOT / 'reports/pusht_pool_a160_20261021_v1/attempt002/m1_transport_v2'
SESSION = 'pusht-mainline-m1-api-v2-cpu-20261021'
REMOTE = '/content/pusht_m1_transport_v2_20261021/'
DEPLOY = '/content/m1_v2_deployment/'
original_cli = base.old.cli


def tracked_cli(*args, **kwargs):
    """Record operation/timing/error class, never payloads, URLs or credentials."""
    start = time.time()
    error = None
    try:
        return original_cli(*args, **kwargs)
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        REPORT.mkdir(parents=True, exist_ok=True)
        record = dict(op=args[0], started_wall=start, ended_wall=time.time(),
                      configured_timeout=kwargs.get('timeout', 30), error_type=error)
        if args[0] in ('upload', 'download'):
            record['object_basename'] = str(args[-1]).replace('\\', '/').rsplit('/', 1)[-1]
        with (REPORT / 'CLI_OPERATIONS.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(record) + '\n')
            stream.flush()


def configure():
    base.PLAN, base.LOCAL, base.REPORT, base.SESSION = PLAN, LOCAL, REPORT, SESSION
    base.ENTRY = BASE / 'M1_V2_CLI.ps1'
    base.bind_legacy_helpers()
    base.old.cli = tracked_cli


def prepare():
    parent = read(ROOT / 'plans/pusht_pool_a160_20261021_v1/m1_transport/PLAN.json')
    staged = read(PLAN / 'STAGED_SCIENCE.json')
    require(staged['tier'] == 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            and staged['sha256'] == parent['bundle_sha256'] and staged['bytes'] == 16926720,
            'Exact science package must be staged before renting')
    names = ['m1_cloud_v2.py', 'm1_transport.py', 'cloud_saved_timing.py', 'saved_timing_control.py']
    members = {(BASE / name).relative_to(ROOT).as_posix(): sha(BASE / name) for name in names}
    LOCAL.mkdir(parents=True, exist_ok=True)
    with tarfile.open(LOCAL / 'm1_overlay.tar', 'x') as archive:
        for name in members:
            archive.add(ROOT / name, arcname=name, recursive=False)
    source = dict(parent['source_sha256'])
    for name in ['m1_cloud_v2.py', 'm1_control_v2.py', 'm1_cli_v2.py', 'm1_entry_v2.py',
                 'm1_bootstrap_v2.py', 'M1_V2_CLI.ps1', 'Launch_M1_V2.ps1']:
        source[(BASE / name).relative_to(ROOT).as_posix()] = sha(BASE / name)
    plan = dict(parent, version='M1_IO_V2', source_sha256=source, overlay_members=members,
                overlay_sha256=sha(LOCAL / 'm1_overlay.tar'), staged_science=staged,
                upload_maximum_bytes=256 * 1024, upload_timeout_seconds=60,
                deployment='One nonsecret payload + separate access-only file + live control',
                startup_log='Actual stdout/stderr redirected at controller entry',
                previous_attempt='CLOSED_DEPLOYMENT_TRANSFER_TIMEOUT; costs/claim preserved')
    previous = ROOT / 'reports/pusht_pool_a160_20261021_v1/attempt002/m1_transport/CLOSEOUT.json'
    plan['prior_closeout'] = dict(path=previous.relative_to(ROOT).as_posix(), sha256=sha(previous),
        lease_seconds=read(previous)['allocated_to_release_verified_seconds'], own_exact_fee='UNKNOWN_SHARED_ACCOUNT')
    plan.pop('plan_id')
    plan['plan_id'] = base.old.digest(plan)
    base.write(PLAN / 'PLAN.json', plan)
    print(json.dumps(plan))


def build_payload(plan, allocation):
    """No token or live-control content is packed into an immutable archive."""
    t0 = read(PLAN / 'T0.json')
    files = {name: (ROOT / name).read_bytes() for name in plan['overlay_members']}
    files.update({'AUTHORIZATION.json': (LOCAL / 'AUTHORIZATION.json').read_bytes(),
                  'NAMESPACE.json': (PLAN / 'NAMESPACE.json').read_bytes(),
                  'drive_transport.py': (base.PUBLIC / 'drive_transport.py').read_bytes()})
    config = dict(authorization_path=DEPLOY + 'AUTHORIZATION.json', control_path='/content/m1_v2_control.json',
        access_path='/content/m1_v2_access.json', access_sha256=sha(LOCAL / 'private/access.json'),
        namespace_path=DEPLOY + 'NAMESPACE.json', namespace_sha256=sha(PLAN / 'NAMESPACE.json'),
        transport_path=DEPLOY + 'drive_transport.py', transport_sha256=sha(base.PUBLIC / 'drive_transport.py'),
        bundle_sha256=plan['bundle_sha256'], science_ref=plan['staged_science'],
        environment_ref=t0['existing_input_receipt'], generation='M1-IO2-' + plan['plan_id'][:16],
        deployment_members={name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    raw = json.dumps(config, indent=2).encode()
    files['CONFIG.json'] = raw
    payload = LOCAL / 'deployment.tar'
    require(sum(map(len, files.values())) <= 256 * 1024, 'Small deployment cap exceeded')
    with tarfile.open(payload, 'x') as archive:
        for name, data in files.items():
            item = tarfile.TarInfo(name)
            item.size = len(data)
            archive.addfile(item, io.BytesIO(data))
    require(payload.stat().st_size <= 256 * 1024, 'Deployment with headers exceeds cap')
    base.write(LOCAL / 'CONFIG.json', config)
    return payload, hashlib.sha256(raw).hexdigest()


def serve():
    allocation = read(LOCAL / 'ALLOCATION.json')
    # A duplicate fails before entering any cleanup of an active owner's VM.
    base.write(LOCAL / 'CONTROLLER_OWNER.json', dict(pid=os.getpid(), wall=time.time(),
                                                   endpoint=allocation['endpoint']))
    error = None
    child = None
    log = None
    try:
        plan = read(PLAN / 'PLAN.json')
        base.verify_plan(plan)
        base.old.exact_owner(allocation)
        payload, config_sha = build_payload(plan, allocation)
        for source, remote, timeout in [(payload, '/content/m1_v2_payload.tar', 60),
                (LOCAL / 'private/access.json', '/content/m1_v2_access.json', 30)]:
            require(time.time() < allocation['hard_deadline'] - 450, 'Deployment/native reserve exhausted')
            control = base.old.cost_control(allocation, *base.old.usage(base.old.cli('usage')), time.time())
            require(control['continue_work'], 'Cost stopped deployment')
            base.old.cli('upload', '-s', SESSION, source.relative_to(ROOT).as_posix(), remote, timeout=timeout)
        control = base.old.cost_control(allocation, *base.old.usage(base.old.cli('usage')), time.time())
        require(control['continue_work'], 'Cost stopped remote dispatch')
        base.write(LOCAL / 'CONTROL.json', control, replace=True)
        base.old.cli('upload', '-s', SESSION, (LOCAL / 'CONTROL.json').relative_to(ROOT).as_posix(),
                     '/content/m1_v2_control.json', timeout=25)
        require(time.time() < allocation['hard_deadline'] - 450, 'Not enough native/closeout reserve')
        log = (LOCAL / 'execution.log').open('x')
        child = subprocess.Popen(base.old.cmd('exec', '-s', SESSION, '--timeout',
            str(max(1, int(allocation['hard_deadline'] - time.time() - 150))),
            '--env', 'M1_CONFIG_SHA256=' + config_sha, '-f',
            'scripts/colab_cli_20261020/m1_entry_v2.py'), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        base.write(REPORT / 'DISPATCH.json', dict(cli_pid=child.pid, endpoint=allocation['endpoint'],
                                                plan_id=plan['plan_id'], wall=time.time()))
        while child.poll() is None and time.time() < allocation['hard_deadline'] - 150:
            base.old.exact_owner(allocation)
            control = base.old.cost_control(allocation, *base.old.usage(base.old.cli('usage')), time.time())
            if (LOCAL / 'STOP_REQUEST').exists():
                control['continue_work'] = False
            base.write(LOCAL / 'CONTROL.json', control, replace=True)
            base.write(REPORT / 'ACCOUNT_GUARD.json', control, replace=True)
            base.old.cli('upload', '-s', SESSION, (LOCAL / 'CONTROL.json').relative_to(ROOT).as_posix(),
                         '/content/m1_v2_control.json', timeout=25)
            try:
                base.old.cli('download', '-s', SESSION, REMOTE + 'STATE.json',
                             (REPORT / 'STATE.json').relative_to(ROOT).as_posix(), timeout=10)
            except Exception:
                pass
            if not control['continue_work']:
                break
            for _ in range(30):
                if child.poll() is not None or (LOCAL / 'STOP_REQUEST').exists():
                    break
                time.sleep(1)
    except BaseException as exc:
        error = type(exc).__name__
        traceback.print_exc()
    finally:
        # Final release outcome is recorded even if the release helper raises.
        try:
            base.write(LOCAL / 'CONTROL_STOP.json', dict(contract_id=allocation['contract_id'],
                endpoint=allocation['endpoint'], valid_until=allocation['hard_deadline'],
                continue_work=False), replace=True)
            base.old.cli('upload', '-s', SESSION, (LOCAL / 'CONTROL_STOP.json').relative_to(ROOT).as_posix(),
                         '/content/m1_v2_control.json', timeout=15)
        except Exception:
            traceback.print_exc()
        if child is not None and child.poll() is None:
            try:
                child.wait(timeout=max(.01, min(30, allocation['hard_deadline'] - 120 - time.time())))
            except subprocess.TimeoutExpired:
                pass
        for name in ['CLOUD_EXIT.json', 'PROVIDER_FINAL_RECEIPT.json', 'PROVIDER_PROBE_RECEIPT.json',
                     'ENVIRONMENT_RESTORED.json', 'SOURCE_RECEIPT.json', 'WORKER_DISPATCH.json',
                     'run/RESULT.json', 'run/OWNER_EXIT.json', 'run/NATIVE_LEDGER.json', 'run/OPENED.json']:
            if time.time() >= allocation['hard_deadline'] - 60:
                break
            target = REPORT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                base.old.cli('download', '-s', SESSION, REMOTE + name, target.relative_to(ROOT).as_posix(),
                    timeout=max(.01, min(10, allocation['hard_deadline'] - 60 - time.time())))
            except Exception:
                pass
        try:
            release = base.old.release_owned(allocation)
        except BaseException as exc:
            release = dict(status='RELEASE_UNKNOWN', endpoint=allocation['endpoint'],
                           error_type=type(exc).__name__, observed_wall=time.time())
            traceback.print_exc()
        base.write(REPORT / 'CONTROLLER_EXIT.json', dict(release=release, error_type=error,
            plan_id=allocation['plan_id'], formal_updates=0, scientific_roots=0,
            native_result='Inspect raw RESULT/OWNER_EXIT; absent terminal remains UNKNOWN',
            cloud_self_release='NOT_VERIFIED_LOCAL_CONTROLLER_REQUIRED'))
        if log:
            log.close()


def with_startup_log(callback, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ('controller-' + str(os.getpid()) + '.log')
    with path.open('x', buffering=1, encoding='utf8') as stream, redirect_stdout(stream), redirect_stderr(stream):
        print('M1_IO_V2_CONTROLLER_START', time.time(), os.getpid(), flush=True)
        try:
            return callback()
        except BaseException:
            traceback.print_exc()
            raise


def main():
    configure()
    if sys.argv[1:] == ['prepare']:
        prepare()
    elif sys.argv[1:2] == ['startup-probe']:
        path = Path(sys.argv[2]).resolve()
        path.relative_to((ROOT / '.runtime').resolve())
        def fail():
            raise RuntimeError('INTENTIONAL_REAL_STARTUP_PROBE_NO_CLOUD')
        if os.environ.get('M1_BOOTSTRAP_LOGGED') == '1':
            fail()
        else:
            with_startup_log(fail, path)
    elif sys.argv[1:] == ['serve']:
        if os.environ.get('M1_BOOTSTRAP_LOGGED') == '1':
            serve()
        else:
            with_startup_log(serve, LOCAL)
    else:
        base.main()


if __name__ == '__main__':
    main()
