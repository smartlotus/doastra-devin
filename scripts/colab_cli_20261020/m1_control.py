"""M1 transport adaptation; absent T0/new ticket refuses before any paid operation."""
from pathlib import Path
import argparse
import json
import math
import os
import subprocess
import sys
import tarfile
import time

from scripts.colab_cli_20261020 import saved_timing_control as old
from scripts.colab_cli_20261020.m1_transport import TIER, read, require, sha, verify_short_lease

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'scripts/colab_cli_20261020'
PLAN = ROOT / 'plans/pusht_pool_a160_20261021_v1/m1_transport'
REPORT = ROOT / 'reports/pusht_pool_a160_20261021_v1/attempt002/m1_transport'
LOCAL = ROOT / '.runtime/pusht_m1_transport_20261021'
PUBLIC = ROOT / ('webhelp/doastraforgpt_round2_colab_20261020/'
                 'doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021')
SESSION = 'pusht-mainline-m1-api-cpu-20261021'
OWNER = '01a1425a-d16e-7612-a366-4d9ce6d6d060'
ENTRY = BASE / 'M1_CLI.ps1'


def bind_legacy_helpers():
    # New interpreter only. Old files/contracts/runs are not changed.
    old.SESSION, old.ENTRY = SESSION, ENTRY


def write(path, value, replace=False):
    old.write(path, value, replace=replace)


def admission(ticket, t0, plan, now):
    """Consume the actual doastra.drive.t0.v1 producer, never an offline PASS."""
    require(ticket['status'] == 'LAUNCH_ADMITTED_TO_ORIGINAL_OWNER'
            and ticket['task_id'] == 'M1' and ticket['owner_thread'] == OWNER,
            'New M1 public resource ticket is not admitted')
    for key, limit in {'maximum_cpu_assignments': 1, 'maximum_gpu_assignments': 0,
                       'maximum_lease_seconds': 900, 'maximum_shared_account_decrease_cu': .5,
                       'native_seconds': 180}.items():
        require(ticket.get(key) == limit, 'New M1 resource scope differs: ' + key)
    expiry = ticket['allocation_authorization_expires_wall']
    require(type(expiry) in (int, float) and math.isfinite(expiry) and now < expiry,
            'M1 ticket expired')
    require(ticket['m1_plan_id'] == plan['plan_id'], 'Ticket does not bind this M1 source')
    require(t0['schema'] == 'doastra.drive.t0.v1' and t0['status'] == 'T0_PASS'
            and t0['login_result']['saved_real_login'] is True
            and t0['independent_process_refresh_result'] == dict(
                exit_code=0, status='DRIVE_API_ACCESS_OK', separate_process=True),
            'Actual T0 login and independent refresh required')
    probe = t0['probe_receipt']
    require(probe['tier'] == TIER and type(probe['bytes']) is int and 0 < probe['bytes'] <= 4096
            and probe['file_id'] and len(probe['sha256']) == 64,
            'Actual full-byte provider probe required')
    require(ticket['t0_sha256'] == old.digest(t0), 'Ticket T0 binding differs')
    require(t0['source_sha256']['drive_transport.py'] == plan['source_sha256'][PUBLIC.relative_to(ROOT).as_posix() + '/drive_transport.py'],
            'T0 validated a different public transport')
    reference = t0['existing_input_receipt']
    require(reference['sha256'] == plan['environment_sha256']
            and reference['bytes'] == plan['environment_bytes'] and reference['file_id']
            and reference['tier'] == TIER and reference['content_verification_required'] is False,
            'T0 old environment reference differs')
    return True


def verify_plan(plan):
    require(plan['plan_id'] == old.digest({k: v for k, v in plan.items() if k != 'plan_id'}),
            'M1 plan content drift')
    for relative, checksum in plan['source_sha256'].items():
        require(sha(ROOT / relative) == checksum, 'Frozen source drift: ' + relative)
    require(sha(ROOT / plan['bundle_relative_path']) == plan['bundle_sha256'],
            'Original source/fixture bundle drift')
    require(sha(LOCAL / 'm1_overlay.tar') == plan['overlay_sha256'], 'M1 overlay drift')


def verify_namespace(ticket):
    path = PLAN / 'NAMESPACE.json'
    require(sha(path) == ticket['mainline_namespace_sha256'], 'Namespace binding drift')
    manifest = read(path)
    require(manifest['schema'] == 'doastra.drive.namespace.v1' and manifest['line'] == 'mainline'
            and manifest['app_property_key'] == 'doastra_line'
            and manifest['app_property_value'] == 'mainline' and manifest['parent_id'],
            'Actual mainline namespace manifest required')


def prepare():
    # This copies <128KiB of source only; the 17MiB science bundle is reused.
    scientific = read(ROOT / 'plans/pusht_pool_a160_20261021_v1/SAVED_TIMING_DIAGNOSTIC_CONTRACT_REVISION003.json')
    bundle = read(ROOT / 'reports/pusht_pool_a160_20261021_v1/attempt002/SAVED_TIMING_BUNDLE_REVISION003.json')
    names = ['m1_cloud.py', 'm1_transport.py', 'cloud_saved_timing.py', 'saved_timing_control.py']
    sources = [BASE / name for name in names]
    sources += [BASE / name for name in ['m1_control.py', 'm1_cli.py', 'm1_remote_entry.py',
                                        'M1_CLI.ps1', 'Launch_M1.ps1']]
    sources += [PUBLIC / 'drive_transport.py', BASE / 'cli.py', BASE / 'saved_timing_native.py']
    members = {str((BASE / name).relative_to(ROOT)).replace('\\', '/'): sha(BASE / name) for name in names}
    LOCAL.mkdir(parents=True, exist_ok=True)
    archive = LOCAL / 'm1_overlay.tar'
    with tarfile.open(archive, 'x') as output:
        for relative in members:
            output.add(ROOT / relative, arcname=relative, recursive=False)
    plan = dict(task_id='M1', status='PREPARED_NOT_CLOUD_TESTED',
        diagnostic_contract_id=scientific['contract_id'], bundle_relative_path=bundle['archive'],
        bundle_sha256=bundle['sha256'], overlay_sha256=sha(archive), overlay_members=members,
        source_sha256={str(path.relative_to(ROOT)).replace('\\', '/'): sha(path) for path in sources},
        environment_sha256='6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378',
        environment_bytes=34088960, scientific_roots=0, formal_updates=0,
        lease_seconds=900, stage_cap_cu=.5, native_seconds=180,
        next='Actual T0 and exact new public ticket; no old condition ticket replay',
        release='Local Windows/WSL controller required; cloud self-release NOT_VERIFIED')
    plan['plan_id'] = old.digest(plan)
    write(PLAN / 'PLAN.json', plan)
    print(json.dumps(plan))


def allocate():
    plan = read(PLAN / 'PLAN.json')
    verify_plan(plan)
    ticket, t0 = read(PLAN / 'PUBLIC_TICKET.json'), read(PLAN / 'T0.json')
    admission(ticket, t0, plan, time.time())
    # Exported access and namespace are separately supplied by the public owner.
    verify_short_lease(LOCAL / 'private/access.json', time.time() + 900 + 60)
    verify_namespace(ticket)
    inventory = old.cli('sessions')
    require(SESSION not in read(old.PRIVATE / 'sessions.json') and SESSION not in inventory,
            'Existing/uncertain assignment; do not allocate twice')
    balance, rate = old.usage(old.cli('usage'))
    require(balance > 176 and max(0, 195 - balance) < 19
            and (rate + .1) * 900 / 3600 <= .45, 'Actual shared cost/rate does not fit M1')
    began = time.time()
    write(LOCAL / 'ALLOCATION_REQUEST.json', dict(plan_id=plan['plan_id'], started_wall=began))
    allocation = None
    try:
        old.cli('new', '-s', SESSION, timeout=60)
        candidate = read(old.PRIVATE / 'sessions.json').get(SESSION)
        require(candidate and candidate['name'] == SESSION and candidate['endpoint'] not in inventory,
                'New M1 endpoint ownership unknown')
        allocation = dict(session=SESSION, endpoint=candidate['endpoint'], allocated_wall=began,
            hard_deadline=began + 900, balance_before=balance,
            contract_id=plan['diagnostic_contract_id'], plan_id=plan['plan_id'])
        write(LOCAL / 'ALLOCATION.json', allocation)
        write(REPORT / 'ALLOCATION.json', allocation)
        status = old.cli('status', '-s', SESSION)
        require(candidate.get('accelerator') == 'NONE' and 'Hardware: CPU' in status
                and candidate['endpoint'] in status, 'Actual owned CPU not verified')
        verify_short_lease(LOCAL / 'private/access.json', allocation['hard_deadline'])
        authority = dict(status='USER_AUTHORIZED', contract_id=allocation['contract_id'],
            endpoint=allocation['endpoint'], hard_deadline=allocation['hard_deadline'],
            direct_human_authorization_reference='CURRENT_DISPATCH M1; human01a15d32-e4d6-7003-9a17-a92f41b8c323',
            maximum_cpu_assignments=1, maximum_gpu_assignments=0, maximum_lease_seconds=900,
            maximum_shared_account_decrease_cu=.5, native_seconds=180)
        write(LOCAL / 'AUTHORIZATION.json', authority)
        print(json.dumps(dict(status='M1_CPU_ALLOCATED_START_CONTROLLER', **allocation)))
    except BaseException:
        if allocation is None:
            candidate = read(old.PRIVATE / 'sessions.json').get(SESSION)
            if candidate and candidate.get('name') == SESSION and candidate['endpoint'] not in inventory:
                allocation = dict(endpoint=candidate['endpoint'])
        cleanup = old.release_owned(allocation) if allocation else {'status': 'OWNERSHIP_UNKNOWN_NO_GUESSED_STOP'}
        write(REPORT / 'ALLOCATION_FAILURE.json', cleanup)
        raise


def serve():
    allocation = read(LOCAL / 'ALLOCATION.json')
    # Exclusive claim precedes try: a duplicate must never release the first owner's VM.
    write(LOCAL / 'CONTROLLER_OWNER.json', dict(pid=os.getpid(), wall=time.time(),
                                              endpoint=allocation['endpoint']))
    child = log = None
    error = None
    final_receipt = None
    try:
        plan = read(PLAN / 'PLAN.json')
        verify_plan(plan)
        old.exact_owner(allocation)
        t0 = read(PLAN / 'T0.json')
        control = old.cost_control(allocation, *old.usage(old.cli('usage')), time.time())
        require(control['continue_work'], 'M1 cost guard stopped before deployment')
        write(LOCAL / 'CONTROL.json', control, replace=True)
        config = dict(authorization_path='/content/m1_authorization.json', control_path='/content/m1_control.json',
            access_path='/content/m1_access.json', access_sha256=sha(LOCAL / 'private/access.json'),
            namespace_path='/content/m1_namespace.json',
            namespace_sha256=sha(PLAN / 'NAMESPACE.json'), transport_path='/content/m1_drive_transport.py',
            transport_sha256=sha(PUBLIC / 'drive_transport.py'), bundle_path='/content/m1_science.tar',
            bundle_sha256=plan['bundle_sha256'], overlay_sha256=plan['overlay_sha256'],
            overlay_members=plan['overlay_members'], environment_ref=t0['existing_input_receipt'],
            generation='M1-' + plan['plan_id'][:16])
        write(LOCAL / 'CONFIG.json', config)
        uploads = [(LOCAL / 'CONFIG.json', 'config'), (LOCAL / 'AUTHORIZATION.json', 'authorization'),
                   (LOCAL / 'CONTROL.json', 'control'), (PLAN / 'NAMESPACE.json', 'namespace'),
                   (LOCAL / 'private/access.json', 'access')]
        uploads = [(path, '/content/m1_' + name + '.json') for path, name in uploads]
        uploads += [(LOCAL / 'm1_overlay.tar', '/content/m1_overlay.tar'),
                    (ROOT / plan['bundle_relative_path'], '/content/m1_science.tar'),
                    (PUBLIC / 'drive_transport.py', '/content/m1_drive_transport.py')]
        last_cost = time.time()
        for source, destination in uploads:
            old.exact_owner(allocation)
            require(time.time() < allocation['hard_deadline'] - 450, 'M1 deployment reserve exhausted')
            if time.time() - last_cost >= 30:
                current = old.cost_control(allocation, *old.usage(old.cli('usage')), time.time())
                require(current['continue_work'], 'M1 cost stop during deployment')
                last_cost = time.time()
            old.cli('upload', '-s', SESSION, source.relative_to(ROOT).as_posix(), destination, timeout=30)
        control = old.cost_control(allocation, *old.usage(old.cli('usage')), time.time())
        require(control['continue_work'], 'M1 cost stop before remote entry')
        write(LOCAL / 'CONTROL.json', control, replace=True)
        old.cli('upload', '-s', SESSION, (LOCAL / 'CONTROL.json').relative_to(ROOT).as_posix(),
                '/content/m1_control.json', timeout=25)
        log = (LOCAL / 'execution.log').open('x')
        child = subprocess.Popen(old.cmd('exec', '-s', SESSION, '--timeout',
            str(max(1, int(allocation['hard_deadline'] - time.time() - 150))),
            '--env', 'M1_CONFIG_SHA256=' + sha(LOCAL / 'CONFIG.json'),
            '-f', 'scripts/colab_cli_20261020/m1_remote_entry.py'), cwd=ROOT,
            stdout=log, stderr=subprocess.STDOUT)
        write(REPORT / 'DISPATCH.json', dict(endpoint=allocation['endpoint'], cli_pid=child.pid,
                                             wall=time.time(), plan_id=plan['plan_id']))
        while child.poll() is None and time.time() < allocation['hard_deadline'] - 150:
            old.exact_owner(allocation)
            balance, rate = old.usage(old.cli('usage', timeout=20))
            control = old.cost_control(allocation, balance, rate, time.time())
            if (LOCAL / 'STOP_REQUEST').exists():
                control['continue_work'] = False
            write(LOCAL / 'CONTROL.json', control, replace=True)
            write(REPORT / 'ACCOUNT_GUARD.json', control, replace=True)
            old.cli('upload', '-s', SESSION, (LOCAL / 'CONTROL.json').relative_to(ROOT).as_posix(),
                    '/content/m1_control.json', timeout=25)
            try:
                old.cli('download', '-s', SESSION, '/content/pusht_m1_transport_20261021/STATE.json',
                        (REPORT / 'STATE.json').relative_to(ROOT).as_posix(), timeout=10)
            except Exception:
                pass  # Observation failure never triggers an exec or a second VM.
            if not control['continue_work']:
                break
            for _ in range(30):
                if child.poll() is not None or (LOCAL / 'STOP_REQUEST').exists():
                    break
                time.sleep(1)
    except BaseException as exc:
        error = type(exc).__name__
    finally:
        # Send stop even after a network fault; do not execute a second native job.
        stop = dict(contract_id=allocation['contract_id'], endpoint=allocation['endpoint'],
                    valid_until=allocation['hard_deadline'], continue_work=False)
        try:
            write(LOCAL / 'CONTROL_STOP.json', stop, replace=True)
            old.cli('upload', '-s', SESSION, (LOCAL / 'CONTROL_STOP.json').relative_to(ROOT).as_posix(),
                    '/content/m1_control.json', timeout=15)
        except Exception:
            pass
        if child is not None and child.poll() is None:
            try:
                child.wait(timeout=max(.01, min(30, allocation['hard_deadline'] - 120 - time.time())))
            except subprocess.TimeoutExpired:
                pass
        # A failed observation is UNKNOWN, not permission to exec/retry native.
        for name in ['CLOUD_EXIT.json', 'PROVIDER_FINAL_RECEIPT.json', 'PROVIDER_PROBE_RECEIPT.json',
                     'ENVIRONMENT_RESTORED.json', 'WORKER_DISPATCH.json', 'run/RESULT.json',
                     'run/OWNER_EXIT.json', 'run/NATIVE_LEDGER.json', 'run/OPENED.json']:
            if time.time() >= allocation['hard_deadline'] - 60:
                break
            destination = REPORT / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                old.cli('download', '-s', SESSION, '/content/pusht_m1_transport_20261021/' + name,
                        destination.relative_to(ROOT).as_posix(),
                        timeout=max(.01, min(10, allocation['hard_deadline'] - 60 - time.time())))
                if name == 'PROVIDER_FINAL_RECEIPT.json':
                    final_receipt = read(destination)
            except Exception:
                pass
        release = old.release_owned(allocation)
        write(REPORT / 'CONTROLLER_EXIT.json', dict(release=release, error_type=error,
            local_final_receipt_observed=final_receipt is not None,
            native_result='Inspect bound raw RESULT/OWNER_EXIT; missing remains UNKNOWN',
            plan_id=allocation['plan_id'], formal_updates=0, scientific_roots=0,
            cloud_self_release='NOT_VERIFIED_LOCAL_CONTROLLER_REQUIRED'))
        if log:
            log.close()


def main():
    bind_legacy_helpers()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'preflight', 'allocate', 'serve', 'status', 'stop', 'monitor', 'release-unstarted'])
    mode = parser.parse_args().mode
    if mode == 'prepare':
        prepare()
    elif mode == 'preflight':
        plan = read(PLAN / 'PLAN.json')
        verify_plan(plan)
        needed = [PLAN / name for name in ['PUBLIC_TICKET.json', 'T0.json', 'NAMESPACE.json']]
        needed.append(LOCAL / 'private/access.json')
        missing = [path.name for path in needed if not path.exists()]
        if missing:
            print(json.dumps(dict(status='M1_WAIT_PUBLIC_T0_AND_NEW_TICKET', missing=missing,
                                  paid_operations=0, native_calls=0)))
            raise SystemExit(2)
        admission(read(needed[0]), read(needed[1]), plan, time.time())
        verify_namespace(read(needed[0]))
        verify_short_lease(needed[3], time.time() + 960)
        print('M1 local bindings verified; public inventory/resource ownership still checked at allocation')
    elif mode == 'allocate':
        allocate()
    elif mode == 'serve':
        serve()
    elif mode == 'stop':
        require((LOCAL / 'ALLOCATION.json').exists(), 'No M1 allocation')
        (LOCAL / 'STOP_REQUEST').touch(exist_ok=True)
        print('M1 scoped stop requested; never replay an opened diagnostic')
    elif mode == 'release-unstarted':
        require(not (LOCAL / 'CONTROLLER_OWNER.json').exists(), 'Controller claimed; use scoped stop')
        print(json.dumps(old.release_owned(read(LOCAL / 'ALLOCATION.json'))))
    elif mode == 'monitor':
        import msvcrt
        print('READ ONLY: Q/Esc closes this window; controller continues. Stop uses Stop_M1.bat.')
        last = None
        while True:
            values = {name: read(REPORT / name) for name in
                      ['ALLOCATION.json', 'DISPATCH.json', 'STATE.json', 'ACCOUNT_GUARD.json', 'CONTROLLER_EXIT.json']
                      if (REPORT / name).exists()}
            if values != last:
                print(json.dumps(values, indent=2))
                last = values
            for _ in range(20):
                if msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in ('\x00', '\xe0'):
                        msvcrt.getwch()
                    elif key.lower() == 'q' or key == '\x1b':
                        return
                time.sleep(.1)
    else:
        if not (REPORT / 'ALLOCATION.json').exists():
            print('M1 NOT_ALLOCATED. See preflight for actual external dependencies; prepared code is not execution.')
        for name in ['ALLOCATION.json', 'DISPATCH.json', 'STATE.json', 'ACCOUNT_GUARD.json', 'CONTROLLER_EXIT.json']:
            if (REPORT / name).exists():
                print(json.dumps(dict(file=name, **read(REPORT / name))))


if __name__ == '__main__':
    main()
