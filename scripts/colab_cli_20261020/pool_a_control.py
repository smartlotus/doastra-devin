"""Finite mainline-only CPU controller; no models and no other VM controls."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
NAME = 'pusht_pool_a160_20261021_v1'
SESSION = 'pusht-mainline-pool-a160-cpu-20261021'
PLAN = ROOT/'plans'/NAME
REPORT = ROOT/'reports'/NAME
LOCAL = ROOT/'.runtime'/NAME/'control'
ENTRY = ROOT/'scripts/colab_cli_20261020/Colab_CLI.ps1'
PRIVATE = ROOT/'.runtime/colab_cli_20261020/private'
ATTEMPT = 1


def configure_attempt(attempt):
    global ATTEMPT, SESSION, LOCAL, REPORT
    if attempt == 2:
        ATTEMPT = 2
        SESSION = 'pusht-mainline-pool-a160-recovery-cpu-20261021'
        LOCAL = ROOT/'.runtime'/NAME/'control_attempt002'
        REPORT = ROOT/'reports'/NAME/'attempt002'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n', encoding='utf8')
    os.replace(temporary, path)


def cmd(*args):
    return ['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(ENTRY), *map(str, args)]


def cli(*args, timeout=120):
    p = subprocess.run(cmd(*args), cwd=ROOT, capture_output=True, text=True,
                       encoding='utf8', errors='replace', timeout=timeout)
    if p.returncode:
        text = re.sub(r'(?i)(colab-runtime-proxy-token|access_token|refresh_token|authorization_code)=([^&\s\"\'<>]+)',
                      r'\1=[REDACTED]', p.stdout+p.stderr)
        raise RuntimeError(text[-1500:])
    return p.stdout


def usage(text):
    balance = re.search(r'Current balance:\s*([0-9.]+)', text)
    rate = re.search(r'Usage rate:\s*([0-9.]+)/hr', text)
    if not balance or not rate:
        raise ValueError('No actual account balance/rate; no assumed free resources')
    return float(balance.group(1)), float(rate.group(1))


def budget_receipt(c, allocation, balance, rate, now):
    decrease = allocation['balance_before']-balance
    remaining = c['conservative_global_cu_decrease']-max(0., decrease)
    lease_left = allocation['lease_deadline']-now
    margin = max(.05, rate*240/3600)
    return dict(contract_id=c['contract_id'], observed_wall=now,
        valid_until=min(now+300, allocation['lease_deadline']-120),
        continue_work=remaining > margin and lease_left > 240,
        allow_native=remaining > margin+rate*c['unit_wall_s']/3600 and lease_left > c['unit_wall_s']+300,
        global_balance=balance, global_rate=rate, conservative_global_decrease=decrease,
        own_rate_attribution='UNKNOWN_SHARED_ACCOUNT', original_lease_deadline=allocation['lease_deadline'])


def own_endpoint(allocation):
    data = read(PRIVATE/'sessions.json')
    current = data.get(SESSION)
    if current is None or current['endpoint'] != allocation['endpoint']:
        raise RuntimeError('Exact owned alias/endpoint absent or changed; no control')
    return current['endpoint']


def project_path(value):
    """Windows manifests cross a Linux CLI boundary using repo-relative POSIX."""
    path = Path(str(value).replace('\\', '/'))
    if not path.is_absolute():
        path = ROOT/path
    path = path.resolve()
    relative = path.relative_to(ROOT.resolve())
    if not path.is_file():
        raise FileNotFoundError('Local deployment input missing: '+relative.as_posix())
    return relative.as_posix()


def deployment_paths():
    package = read(REPORT/'PACKAGE.json')
    archive = project_path(package['archive'])
    bootstrap = project_path('scripts/colab_cli_20261020/cloud_pool_a_entry.py')
    if hashlib.sha256((ROOT/archive).read_bytes()).hexdigest() != package['sha256']:
        raise ValueError('Local deployment archive SHA differs')
    return dict(archive_local_posix=archive, bootstrap_local_posix=bootstrap,
                archive_sha256=package['sha256'])


def allocate():
    # This runs BEFORE even the irreversible allocation request marker.
    deployment_paths()
    c = read(PLAN/'CONTRACT.json')
    extension = None
    if ATTEMPT == 2:
        extension = read(PLAN/'AUTHORIZATION_EXTENSION_002.json')
        if extension['status'] != 'USER_AUTHORIZED' or extension['maximum_total_assignments'] != 2:
            raise RuntimeError('One additional allocation not authorized')
        old_exit = read(ROOT/'reports'/NAME/'CONTROLLER_EXIT.json')
        if old_exit['status'] != 'CLOSED_RELEASE_CONFIRMED':
            raise RuntimeError('Original owned endpoint release not confirmed')
    review = read(REPORT/'WEB_ADMISSION.json')
    if review['status'] != 'ACCEPTED_FOR_BOUNDED_EXECUTION' or review['contract_id'] != c['contract_id']:
        raise RuntimeError('Concrete new scope/code review not accepted yet')
    if review.get('local_controller_sha256') != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise RuntimeError('Exact accepted local controller source changed')
    LOCAL.mkdir(parents=True, exist_ok=True)
    claim = LOCAL/'ALLOCATION_REQUEST.json'
    with claim.open('x', encoding='utf8') as out:
        json.dump(dict(contract_id=c['contract_id'], requested_wall=time.time(), maximum_new_assignments=1), out)
    inventory = cli('sessions')
    if extension and extension['original_endpoint'] in inventory:
        raise RuntimeError('Original endpoint still allocated; no replacement')
    before_config = read(PRIVATE/'sessions.json')
    if SESSION in inventory or SESSION in before_config:
        raise RuntimeError('Existing session; never allocate a duplicate')
    balance, rate = usage(cli('usage'))
    # Conservative admission reserves the observed shared rate plus a CPU
    # allowance; actual rate is checked again immediately after allocation.
    began = time.time()
    hard_deadline = extension['original_hard_deadline'] if extension else began+c['total_lease_s']
    reference = extension['original_account_reference'] if extension else balance
    remaining_cu = c['conservative_global_cu_decrease']-max(0., reference-balance)
    if hard_deadline-began < 3600 or balance < 1.5 or (rate+.10)*(hard_deadline-began)/3600 > remaining_cu:
        raise RuntimeError('Conservative four-hour account capacity not available')
    try:
        response = cli('new', '-s', SESSION)
        current = read(PRIVATE/'sessions.json')[SESSION]
        if current.get('name') != SESSION or current['endpoint'] in inventory:
            raise RuntimeError('New assignment ownership cannot be established')
        allocation = dict(status='ALLOCATED_HARDWARE_NOT_YET_VERIFIED', session=SESSION, endpoint=current['endpoint'],
            contract_id=c['contract_id'], allocated_request_wall=began, lease_deadline=hard_deadline,
            balance_before=reference, actual_balance_at_allocation=balance, attempt=ATTEMPT,
            account_rate_before=rate, original_inventory=inventory,
            accelerator=current.get('accelerator'), hardware_verified_from_official_status=False,
            maximum_assignments=2 if extension else 1, response=response.strip())
        # Persist ownership/lease BEFORE a fallible post-allocation query.
        write(LOCAL/'ALLOCATION.json', allocation)
        write(REPORT/'RUNTIME.json', allocation)
        official_status = cli('status', '-s', SESSION)
        cpu_verified = current.get('accelerator') == 'NONE' and 'Hardware: CPU' in official_status and current['endpoint'] in official_status
        if not cpu_verified:
            raise RuntimeError('Official CPU-only hardware identity not established; no execution')
        allocation.update(status='ALLOCATED_WAITING_DRIVE', hardware_verified_from_official_status=True,
                          official_status=official_status.strip())
        write(LOCAL/'ALLOCATION.json', allocation)
        write(REPORT/'RUNTIME.json', allocation)
    except BaseException as failure:
        # A new() error can follow successful provider allocation. Reconcile the
        # exact newly registered owned alias without another new() request.
        current = None
        try:
            candidate = read(PRIVATE/'sessions.json').get(SESSION)
            if candidate and candidate.get('name') == SESSION and candidate['endpoint'] not in inventory:
                current = candidate
        except Exception:
            pass
        cleanup = dict(status='RELEASE_UNKNOWN', session=SESSION, contract_id=c['contract_id'],
            endpoint=current['endpoint'] if current else None, allocation_error=type(failure).__name__,
            new_requests=1, worker_dispatched=False, other_owner_vms_controlled=False)
        if current is not None:
            try:
                cleanup['release_response'] = cli('stop', '-s', SESSION, timeout=60).strip()
                after = cli('sessions', timeout=60)
                if current['endpoint'] not in after:
                    cleanup['status'] = 'RELEASE_CONFIRMED'
            except Exception as release_error:
                cleanup['release_error'] = type(release_error).__name__
        else:
            cleanup['reason'] = 'Ownership unresolved; no guessed endpoint was stopped'
        write(REPORT/'ALLOCATION_CLEANUP.json', cleanup)
        raise
    print(json.dumps({k: allocation[k] for k in ('status', 'session', 'endpoint', 'lease_deadline')}))


def mounted():
    path = PRIVATE/'history'/(SESSION+'.jsonl')
    if not path.exists():
        return False
    result = None
    for line in path.read_text(encoding='utf8').splitlines():
        d = json.loads(line)
        allocation = read(LOCAL/'ALLOCATION.json')
        if (d.get('event_type') == 'automation_result' and d.get('op') == 'drivemount' and
                __import__('datetime').datetime.fromisoformat(d['timestamp']).timestamp() >= allocation['allocated_request_wall']):
            result = d
    if result is None:
        return False
    outputs = result.get('outputs', [])
    return not any(x.get('output_type') == 'error' for x in outputs) and any(
        'Mounted at /content/drive' in x.get('text', '') or 'Drive already mounted' in x.get('text', '') for x in outputs)


def fetch(name, durable, io_deadline=None):
    path = REPORT/name
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        timeout = 60 if io_deadline is None else min(60, io_deadline-time.time())
        if timeout <= 0:
            return None
        cli('download', '-s', SESSION, durable+'/'+name, path.relative_to(ROOT).as_posix(), timeout=timeout)
        return read(path)
    except (RuntimeError, subprocess.TimeoutExpired, ValueError, FileNotFoundError):
        return None


def serve():
    c = read(PLAN/'CONTRACT.json')
    package = read(REPORT/'PACKAGE.json')
    paths = deployment_paths()
    allocation = read(LOCAL/'ALLOCATION.json')
    if not allocation.get('hardware_verified_from_official_status') or allocation['contract_id'] != c['contract_id']:
        raise RuntimeError('No verified CPU ownership; worker dispatch forbidden')
    own_endpoint(allocation)
    owner = LOCAL/'CONTROLLER_OWNER.json'
    with owner.open('x', encoding='utf8') as out:
        json.dump(dict(pid=os.getpid(), started_wall=time.time(), endpoint=allocation['endpoint'],
                       contract_id=c['contract_id']), out)
    durable = '/content/drive/MyDrive/doastra_round2/mainline_pusht/pool_'+c['contract_id'][:16]
    child = None
    last_check = 0.
    result = None
    error = None
    log = None
    paused = False
    dispatched = False
    io_deadline = allocation['lease_deadline']-180
    def operation(*args, timeout=120):
        remaining = io_deadline-time.time()
        if remaining <= 0:
            raise TimeoutError('Lease cleanup reservation reached')
        return cli(*args, timeout=min(timeout, remaining))
    def spawn(resume=False):
        nonlocal log
        own_endpoint(allocation)
        remaining = int(allocation['lease_deadline']-time.time()-120)
        if remaining <= 0:
            raise TimeoutError('Original allocation lease exhausted')
        log = (LOCAL/('execution_'+str(time.time_ns())+'.log')).open('x', encoding='utf8')
        return subprocess.Popen(cmd('exec', '-s', SESSION, '--timeout', str(remaining),
            '--env', 'PUSHT_POOL_A_PACKAGE_SHA='+package['sha256'],
            '--env', 'PUSHT_POOL_A_CONTRACT_ID='+c['contract_id'],
            '--env', 'PUSHT_POOL_A_LEASE_DEADLINE='+str(allocation['lease_deadline']),
            '--env', 'PUSHT_POOL_A_RESUME='+('1' if resume else '0'),
            '--env', 'PUSHT_POOL_A_ENDPOINT='+allocation['endpoint'],
            '-f', paths['bootstrap_local_posix']), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    try:
        while time.time() < io_deadline:
            now = time.time()
            if now-last_check >= 120:
                own_endpoint(allocation)
                try:
                    balance, rate = usage(operation('usage', timeout=45))
                except (RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
                    write(REPORT/'OBSERVATION_ERROR.json', dict(observed_wall=time.time(),
                        type=type(exc).__name__, scientific_terminal=False,
                        disposition='No relaunch; current receipt expires and worker stops at safe boundary'))
                    last_check = time.time()-90
                    time.sleep(5)
                    continue
                control = budget_receipt(c, allocation, balance, rate, time.time())
                write(LOCAL/'COST_CONTROL.json', control)
                write(REPORT/'ACCOUNT_GUARD.json', control)
                if not control['continue_work']:
                    raise RuntimeError('Conservative global-account/lease stop boundary reached')
                if mounted():
                    operation('upload', '-s', SESSION, (LOCAL/'COST_CONTROL.json').relative_to(ROOT).as_posix(),
                        '/content/pusht_pool_a160_control.json', timeout=60)
                    if dispatched:
                        state = fetch('STATE.json', durable, io_deadline)
                        if state is not None:
                            write(LOCAL/'STATUS_VIEW.json', state)
                last_check = time.time()
            if not dispatched and mounted():
                operation('upload', '-s', SESSION, paths['archive_local_posix'], '/content/pool_a160_package.tar', timeout=120)
                operation('upload', '-s', SESSION, (LOCAL/'COST_CONTROL.json').relative_to(ROOT).as_posix(),
                    '/content/pusht_pool_a160_control.json', timeout=60)
                child = spawn()
                dispatched = True
                write(REPORT/'DISPATCH.json', dict(contract_id=c['contract_id'], endpoint=allocation['endpoint'],
                    client_pid=child.pid, dispatched_wall=time.time(), new_root_count=32,
                    original_root_replays=0, lease_deadline=allocation['lease_deadline']))
            if dispatched and child.poll() is not None:
                # Transport exit alone is not a worker result. Read durable
                # terminal receipts; never rerun on a missing/failed observation.
                candidate = fetch('RESULT.json', durable, io_deadline)
                exit_receipt = fetch('OWNER_EXIT.json', durable, io_deadline)
                if candidate is not None and exit_receipt is not None:
                    if candidate['contract_id'] != c['contract_id'] or exit_receipt['contract_id'] != c['contract_id']:
                        raise ValueError('Terminal result belongs to another contract')
                    if candidate['status'] != exit_receipt['status']:
                        raise ValueError('Terminal result/owner exit mismatch')
                    paused = candidate['status'] == 'PAUSED_AT_BOUNDARY'
                    if not paused:
                        result = candidate
                        break
                if candidate is None:
                    prepared = fetch('pool_a160_bootstrap_exit.json', '/content', io_deadline)
                    if (prepared and prepared['contract_id'] == c['contract_id'] and
                            prepared['status'] == 'BOOTSTRAP_FAILED_KNOWN' and
                            prepared['own_worker_alive'] is False):
                        error = dict(type='KnownBootstrapFailure', message=prepared.get('error'))
                        break
                if paused and (LOCAL/'RESUME_REQUEST').exists():
                    (LOCAL/'RESUME_REQUEST').rename(LOCAL/('RESUME_HANDLED_'+str(time.time_ns())))
                    child = spawn(True)
                    paused = False
                else:
                    # No AI token polling. This local controller only keeps a
                    # bounded lease/cost guard while the human can resume.
                    time.sleep(30)
            else:
                time.sleep(5)
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        if dispatched:
            for name in ('RESULT.json', 'OWNER_EXIT.json', 'OLD_RAW_ADMISSION.json',
                         'SOURCE_COMPATIBILITY.json', 'PHASE_TIMES.json'):
                fetch(name, durable, allocation['lease_deadline']-150)
            if result and result['status'] == 'DATA_ADMITTED_CONDITIONAL_DRIVE_MOUNT_READBACK':
                for name in ('DATA_QUALITY_REPORT.json', 'DATASET_DIGEST.json', 'BASE24_STATS.json',
                             'SELECTION_24_96.json', 'EPISODES.json'):
                    fetch('dataset/'+name, durable, allocation['lease_deadline']-150)
        released = False
        release_response = None
        try:
            own_endpoint(allocation)
            release_response = cli('stop', '-s', SESSION, timeout=60)
            inventory = cli('sessions', timeout=60)
            released = allocation['endpoint'] not in inventory
        except Exception as exc:
            release_response = str(exc)
        final = dict(status='CLOSED_RELEASE_CONFIRMED' if released else 'RELEASE_UNKNOWN',
            session=SESSION, endpoint=allocation['endpoint'], contract_id=c['contract_id'],
            error=error, worker_result_status=result['status'] if result else 'UNKNOWN_OR_PAUSED',
            release_response=release_response, observed_wall=time.time(), formal_updates=0,
            other_owner_vms_controlled=False, durable=durable)
        write(REPORT/'CONTROLLER_EXIT.json', final)
        if log is not None:
            log.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['allocate', 'serve', 'status', 'monitor', 'pause', 'resume'])
    p.add_argument('--attempt', type=int, choices=[1, 2], default=1)
    args = p.parse_args()
    configure_attempt(args.attempt)
    mode = args.mode
    if mode == 'allocate':
        allocate()
    elif mode == 'serve':
        serve()
    elif mode in ('status', 'monitor'):
        if mode == 'monitor':
            import msvcrt
            print('READ ONLY. Q/Esc closes this monitor only; all other keys are ignored.')
            last = None
            while True:
                view = read(LOCAL/'STATUS_VIEW.json') if (LOCAL/'STATUS_VIEW.json').exists() else dict(stage='WAITING_FOR_FIRST_CLOUD_STATE')
                if view != last:
                    print(json.dumps(view, ensure_ascii=False, indent=2))
                    last = view
                until = time.monotonic()+5
                while time.monotonic() < until:
                    if msvcrt.kbhit():
                        key = msvcrt.getwch()
                        if key in ('\x00', '\xe0'):
                            msvcrt.getwch()
                        elif key.lower() == 'q' or key == '\x1b':
                            return
                    time.sleep(.1)
            return
        for name in ('RUNTIME.json', 'STATE.json', 'ACCOUNT_GUARD.json', 'RESULT.json', 'CONTROLLER_EXIT.json'):
            if (REPORT/name).exists():
                d = read(REPORT/name)
                print(json.dumps(dict(file=name, **{k: v for k, v in d.items() if k not in ('units', 'audits')})))
    else:
        allocation = read(LOCAL/'ALLOCATION.json')
        own_endpoint(allocation)
        if time.time() >= allocation['lease_deadline']-300:
            raise RuntimeError('Original lease cannot be reset or extended')
        if mode == 'pause':
            marker = LOCAL/'SCOPED_STOP'
            marker.write_bytes(b'')
            c = read(PLAN/'CONTRACT.json')
            cli('upload', '-s', SESSION, marker.relative_to(ROOT).as_posix(),
                '/content/drive/MyDrive/doastra_round2/mainline_pusht/pool_'+c['contract_id'][:16]+'/STOP')
            print('Pause requested at next audit/complete-episode boundary; not yet PAUSED.')
        else:
            result = read(REPORT/'RESULT.json')
            if result['status'] != 'PAUSED_AT_BOUNDARY':
                raise RuntimeError('Only actual clean PAUSED owner may resume on the same VM')
            with (LOCAL/'RESUME_REQUEST').open('x') as out:
                out.write('USER_MANUAL_RESUME_SAME_VM_AND_ORIGINAL_LEASE\n')
            print('Resume requested; no allocation or original-root replay.')


if __name__ == '__main__':
    main()
