"""Named B2 operator controls. Preparing or monitoring never launches native work."""
import argparse
import json
import os
import subprocess
import sys
import time

from .common import ROOT, LAB, RUN, REPORT, OP, GLOBAL_LOCK, read, write, alive, contract, stopped, sha, digest


def status():
    result = {'run': str(RUN), 'status': 'NOT_PREPARED'}
    for name in ('STATUS.json', 'BUDGET.json', 'RESULT.json', 'NATIVE_QUALIFICATION.json'):
        if (RUN / name).exists():
            result[name] = read(RUN / name)
    if (RUN / 'owner.json').exists():
        owner = read(RUN / 'owner.json')
        result.update(owner=owner, owner_alive=alive(owner))
    if (RUN / 'RESULT.json').exists():
        result['status'] = result['RESULT.json']['status']
    elif 'STATUS.json' in result:
        result['status'] = result['STATUS.json']['status']
    elif (RUN / 'CONTRACT.json').exists():
        result['status'] = 'PREPARED_NOT_NATIVE_QUALIFIED'
    result['pause_requested'] = (RUN / 'STOP').exists()
    child = read(RUN / 'CHILD.json') if (RUN / 'CHILD.json').exists() else None
    if child:
        result['child'] = {**child, 'alive': alive(child)}
    current = result.get('STATUS.json', {})
    if current.get('child_progress'):
        from pathlib import Path
        progress_path = Path(current['child_progress'])
        if progress_path.is_relative_to(LAB) and progress_path.exists():
            result['child_progress'] = read(progress_path)
    heartbeat = result.get('child_progress', current).get('updated_at')
    result['heartbeat_age_seconds'] = max(0, time.time() - heartbeat) if heartbeat else 'UNKNOWN'
    import shutil
    import psutil
    result['resources'] = {'disk_free_bytes': shutil.disk_usage(ROOT).free, 'available_ram_bytes': psutil.virtual_memory().available,
                           'gpu_available': 'Not sampled by read-only monitor; see saved admission evidence',
                           'eta_seconds': 'UNKNOWN until native throughput measured'}
    return result


def admission(owner=None):
    if stopped():
        raise RuntimeError('B2/project/lab STOP is active')
    if GLOBAL_LOCK.exists() and (owner is None or read(GLOBAL_LOCK) != owner):
        raise RuntimeError('Another project GPU/render lease owns the resource')
    lab_lock = LAB / '.runtime/worker.lock'
    if lab_lock.exists():
        # The running engine may call preflight under its own exact lock.
        token = read(lab_lock)
        if token.get('pid') != os.getpid():
            raise RuntimeError('Another lab worker owns the resource')
    if str(LAB / 'src') not in sys.path:
        sys.path.insert(0, str(LAB / 'src'))
    from manipulation_lab.cubeplace_resources import policy_from_measurement, probe_capacity
    from manipulation_lab.runtime import process_inventory
    source = read(LAB / '.runtime/control/operations/20261010_163715_ablation_b46149b3/request.json')['plan']['gpu_capacity']
    measured = LAB / source['measurement_path']
    assert sha(measured) == source['measurement_sha256']
    policy = policy_from_measurement(read(measured), measurement_path=source['measurement_path'],
                                    measurement_sha256=source['measurement_sha256'],
                                    desktop_reserve_mib=source['desktop_reserve_mib'],
                                    pressure_limit_percent=source['pressure_limit_percent'])
    return probe_capacity(policy, inventory=process_inventory())


def dispatch(mode):
    c = contract()
    if stopped():
        raise RuntimeError('STOP is active')
    s = status()
    if s.get('owner_alive'):
        raise RuntimeError('B2 worker already alive; duplicate launch refused')
    if (RUN / 'owner.json').exists():
        raise RuntimeError('Ended owner requires an evidence-based recovery, never silent lock deletion')
    if (RUN / 'RESULT.json').exists():
        raise RuntimeError('B2 terminal result cannot be replayed')
    if mode == 'formal':
        q = read(RUN / 'NATIVE_QUALIFICATION.json')
        if q['status'] != 'PASS' or q['contract_digest'] != c['digest']:
            raise RuntimeError('Native equivalence is not qualified for this contract')
        if (RUN / 'FORMAL_ATTEMPT.json').exists():
            raise RuntimeError('Use named resume for a paused formal worker')
    elif mode == 'qualification' and (RUN / 'QUALIFICATION_ATTEMPT.json').exists():
        raise RuntimeError('One bounded native qualification attempt already registered')
    admission()
    action_id = str(time.time_ns())
    request = OP / ('request_' + action_id + '.json')
    write(request, {'module': 'research.branch2_cubelift.control', 'args': ['worker', '--mode', mode],
                    'log': str(OP / ('worker_' + action_id + '.log')), 'contract_digest': c['digest']})
    write(RUN / ('FORMAL_ATTEMPT.json' if mode == 'formal' else 'QUALIFICATION_ATTEMPT.json'),
          {'request': str(request), 'contract_digest': c['digest'], 'status': 'RESERVED_BEFORE_WMI'})
    proc = subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                           str(ROOT / 'scripts/fte_detach.ps1'), '-Request', str(request)],
                          capture_output=True, text=True, timeout=30)
    if proc.returncode:
        raise RuntimeError('WMI dispatch failed/unknown; preserve request and inspect: ' + proc.stderr)
    return {'status': 'DISPATCHED_NOT_COMPLETION', 'reply': proc.stdout.strip(), 'request': str(request)}


def pause():
    s = status()
    if not s.get('owner_alive'):
        raise RuntimeError('No verified live B2 owner to pause')
    write(RUN / 'STOP', {'scope': 'B2_ONLY', 'boundary': 'after accepted control; uncommitted episode may replay'}, replace=True)
    return {'status': 'PAUSE_REQUESTED_NOT_PAUSED'}


def resume():
    c = contract()
    s = status()
    if s.get('owner_alive') or (RUN / 'owner.json').exists():
        raise RuntimeError('Owner still exists; inspect before resuming')
    if s['status'] != 'PAUSED':
        raise RuntimeError('Only an actually PAUSED B2 run is resumable')
    if (ROOT / 'STOP').exists() or (LAB / '.runtime/STOP').exists():
        raise RuntimeError('Broader user STOP remains active')
    generation = digest(s['STATUS.json'])
    claim = RUN / 'resume_claims' / (generation + '.json')
    # Exclusive write precedes STOP removal, admission and WMI. An uncertain
    # dispatch is retained for reconciliation, never silently retried.
    write(claim, {'status': 'PENDING_BEFORE_DISPATCH', 'generation': generation,
                  'contract_digest': c['digest'], 'paused_state': s['STATUS.json'], 'created_at': time.time()})
    # The original attempt receipt is retained; a distinct resume request is recorded.
    write(OP / ('resume_' + str(time.time_ns()) + '.json'), {'contract_digest': c['digest'], 'from': s['STATUS.json']})
    if (RUN / 'STOP').exists():
        original_stop = (RUN / 'STOP').read_bytes()
        (RUN / 'STOP').unlink()
    else:
        original_stop = None
    try:
        admission()
    except Exception:
        if original_stop is not None and not (RUN / 'STOP').exists():
            with (RUN / 'STOP').open('xb') as f: f.write(original_stop)
        raise
    request = OP / ('request_resume_' + str(time.time_ns()) + '.json')
    write(request, {'module': 'research.branch2_cubelift.control', 'args': ['worker', '--mode', 'formal'],
                    'log': str(OP / ('resume_worker_' + str(time.time_ns()) + '.log')), 'contract_digest': c['digest']})
    write(claim, {'status': 'PENDING_WMI_RESULT', 'generation': generation, 'contract_digest': c['digest'],
                  'request': str(request), 'created_at': time.time()}, replace=True)
    p = subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                        str(ROOT / 'scripts/fte_detach.ps1'), '-Request', str(request)], capture_output=True, text=True, timeout=30)
    if p.returncode:
        raise RuntimeError('Resume dispatch unknown; inspect the retained request')
    write(claim, {'status': 'DISPATCHED_AWAITING_OWNER', 'generation': generation, 'contract_digest': c['digest'],
                  'request': str(request), 'reply': p.stdout.strip(), 'created_at': time.time()}, replace=True)
    return {'status': 'RESUME_DISPATCHED_NOT_COMPLETION', 'request': str(request), 'reply': p.stdout.strip()}


def worker(mode):
    import psutil
    c = contract()
    if mode not in ('qualification', 'formal') or not c.get('native_engineering_review_accepted'):
        raise RuntimeError('B2 worker scope is not accepted/frozen')
    attempt = RUN / ('QUALIFICATION_ATTEMPT.json' if mode == 'qualification' else 'FORMAL_ATTEMPT.json')
    ticket = read(attempt)
    if ticket['contract_digest'] != c['digest']:
        raise RuntimeError('B2 worker attempt is for a different contract')
    if (RUN / 'RESULT.json').exists() or stopped():
        raise RuntimeError('B2 worker cannot bypass terminal state or STOP')
    previous = read(RUN / 'STATUS.json').get('status') if (RUN / 'STATUS.json').exists() else 'PREPARED'
    eligible = ('QUALIFIED_PENDING_FORMAL', 'PAUSED') if mode == 'formal' else ('PREPARED',)
    if previous not in eligible:
        raise RuntimeError('B2 worker refuses terminal, running or unqualified lifecycle: ' + str(previous))
    if mode == 'formal':
        q = read(RUN / 'NATIVE_QUALIFICATION.json')
        if q['status'] != 'PASS' or q['contract_digest'] != c['digest']:
            raise RuntimeError('B2 worker requires actual native qualification')
    elif (RUN / 'NATIVE_QUALIFICATION.json').exists():
        raise RuntimeError('Native qualification already attempted/completed; do not replay')
    owner = {'pid': os.getpid(), 'created': psutil.Process().create_time(), 'run': str(RUN), 'contract_digest': c['digest'], 'mode': mode}
    write(RUN / 'owner.json', owner)
    leased = False
    started = time.monotonic()
    used_before = read(RUN / 'BUDGET.json').get('active_wall_seconds', 0) if (RUN / 'BUDGET.json').exists() else 0
    try:
        admission()
        write(GLOBAL_LOCK, owner)
        leased = True
        admission(owner)
        write(RUN / 'STATUS.json', {'status': 'RUNNING', 'mode': mode, 'updated_at': time.time(), 'owner': owner}, replace=True)
        if mode == 'qualification':
            log_path = OP / ('native_qualification_' + str(time.time_ns()) + '.log')
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open('xb') as f:
                child = subprocess.Popen([sys.executable, '-u', '-B', '-m', 'research.branch2_cubelift.native_qualification'],
                                         cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
                child_identity = {'pid': child.pid, 'created': psutil.Process(child.pid).create_time(),
                                  'run': str(RUN), 'contract_digest': c['digest'], 'log': str(log_path)}
                write(RUN / 'CHILD.json', child_identity, replace=True)
                try: code = child.wait(timeout=c['qualification_wall_seconds'])
                except subprocess.TimeoutExpired:
                    child.kill()
                    code = child.wait()
                    write(RUN / 'QUALIFICATION_DEADLINE.json', {'child': child_identity, 'exit_code': code})
                    raise RuntimeError('Native qualification hard cap reached; one attempt preserved, no replay')
                if code: raise RuntimeError('Native qualification child failed; inspect ' + str(log_path))
            q = read(RUN / 'NATIVE_QUALIFICATION.json')
            if q['status'] != 'PASS' or q['contract_digest'] != c['digest']:
                raise RuntimeError('Native qualification receipt is not qualified')
            state = 'QUALIFIED_PENDING_FORMAL'
        else:
            from .engine import execute_registered_units
            complete = execute_registered_units(owner)
            state = 'COMPLETE_AWAITING_ANALYSIS' if complete else 'PAUSED' if stopped() else 'INCOMPLETE_BUDGET'
            if complete:
                write(RUN / 'RESULT.json', {'status': state, 'contract_digest': c['digest'], 'completed_units': 16,
                                           'claim': 'Development diagnostic execution only; scientific audit/decision still required'})
        write(RUN / 'STATUS.json', {'status': state, 'mode': mode, 'updated_at': time.time(), 'owner': owner}, replace=True)
    except Exception as exc:
        write(RUN / 'STATUS.json', {'status': 'FAILED', 'mode': mode, 'error': str(exc), 'updated_at': time.time()}, replace=True)
        raise
    finally:
        budget = read(RUN / 'BUDGET.json') if (RUN / 'BUDGET.json').exists() else {}
        budget['active_wall_seconds'] = used_before + time.monotonic() - started
        write(RUN / 'BUDGET.json', budget, replace=True)
        if leased and GLOBAL_LOCK.exists() and read(GLOBAL_LOCK) == owner:
            GLOBAL_LOCK.unlink()
        if (RUN / 'owner.json').exists() and read(RUN / 'owner.json') == owner:
            (RUN / 'owner.json').unlink()


def monitor(once):
    while True:
        print(json.dumps(status(), ensure_ascii=False), flush=True)
        if once:
            return
        import msvcrt
        end = time.monotonic() + 2
        while time.monotonic() < end:
            if msvcrt.kbhit():
                key = msvcrt.getwch()
                if key in ('\x00', '\xe0'):
                    msvcrt.getwch()
                elif key in ('q', 'Q', '\x1b'):
                    return
            time.sleep(.05)


def cpu_probe(probe_id):
    """Short non-native lifecycle probe through the actual detached entry path."""
    import re
    import psutil
    if not re.fullmatch(r'cpu_[0-9]{10,24}', probe_id):
        raise ValueError('Exact generated CPU probe identity required')
    out = OP / probe_id
    write(out / 'OWNER.json', {'pid': os.getpid(), 'created': psutil.Process().create_time(), 'probe': probe_id})
    for step in range(20):
        write(out / 'STATUS.json', {'status': 'RUNNING', 'step': step, 'updated_at': time.time()}, replace=True)
        time.sleep(1)
    write(out / 'RESULT.json', {'status': 'COMPLETE_CPU_ONLY', 'steps': 20, 'native_controls': 0, 'model_calls': 0,
                               'module': 'research.branch2_cubelift.control', 'pid': os.getpid()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('status', 'monitor', 'launch', 'qualify-native', 'pause', 'resume', 'worker', 'cpu-probe'))
    p.add_argument('--mode', choices=('qualification', 'formal'))
    p.add_argument('--once', action='store_true')
    p.add_argument('--probe-id')
    a = p.parse_args()
    if a.action == 'cpu-probe':
        cpu_probe(a.probe_id)
        return
    if a.action == 'status': r = status()
    elif a.action == 'monitor': return monitor(a.once)
    elif a.action == 'launch': r = dispatch('formal')
    elif a.action == 'qualify-native': r = dispatch('qualification')
    elif a.action == 'pause': r = pause()
    elif a.action == 'resume': r = resume()
    else:
        if a.mode is None: p.error('--mode required for worker')
        worker(a.mode)
        r = status()
    print(json.dumps(r, ensure_ascii=False))


if __name__ == '__main__': main()
