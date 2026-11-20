"""Exact-run controls; observers cannot launch, pause or resume."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from research.skill_recovery import common, cycle_control
from research.p1_closeout.runtime import Paused
from research.followup_suite.resources import wait_for_lab
from . import config, runner


def dispatch_alive(run):
    import psutil
    path = Path(run) / 'DISPATCH.json'
    if not path.exists(): return False
    token = common.read_json(path)
    try:
        return abs(psutil.Process(token['pid']).create_time() - token['created']) < .01
    except psutil.NoSuchProcess:
        return False


def launcher_alive(state):
    import psutil
    token = state.get('pending_launcher')
    if not token: return False
    try:
        return abs(psutil.Process(token['pid']).create_time() - token['created']) < .01
    except psutil.NoSuchProcess:
        return False


def status(run):
    path = Path(run) / 'PIPELINE_STATE.json'
    state = common.read_json(path) if path.exists() else {'status': 'PREPARED_NOT_LAUNCHED'}
    return dict(state, owner_alive=common.owner_alive(run), dispatch_alive=dispatch_alive(run),
                launcher_alive=launcher_alive(state))


def write_state(run, state):
    state.update(current_stage='diagnostic', current_run=str(run))
    stage = {'status': state['status'], 'run': str(run)}
    dispatch_path = Path(run) / 'DISPATCH.json'
    if dispatch_path.exists(): stage['log'] = common.read_json(dispatch_path)['log']
    if state.get('result_sha256'): stage['sha256'] = state['result_sha256']
    state['stages'] = {'diagnostic': stage}
    common.write_json(Path(run) / 'PIPELINE_STATE.json', state)


def start(cfg, run, command, note):
    """Reserve the run once before detached dispatch; resume never resets its ledger."""
    run = Path(run)
    if common.owner_alive(run) or dispatch_alive(run):
        raise ValueError('diagnostic owner or dispatcher still alive')
    path = run / 'PIPELINE_STATE.json'
    if path.exists() and launcher_alive(common.read_json(path)):
        raise ValueError('launcher is still dispatching; do not duplicate the request')
    import os
    import psutil
    launcher = {'pid': os.getpid(), 'created': psutil.Process().create_time()}
    if command == 'launch':
        run.mkdir(parents=True, exist_ok=True)
        state = {'status': 'READY', 'contract_digest': cfg['digest'], 'stages': {},
                 'user_authorization': note, 'created_utc': common.now_utc(), 'pending_launcher': launcher}
        # Exclusive creation rejects two launch clicks before either obtains the worker lock.
        with path.open('x', encoding='utf-8') as f:
            json.dump(state, f)
    else:
        if not path.exists(): raise ValueError('resume cannot create a new run')
        state = common.read_json(path)
        if state['status'] == 'COMPLETE': raise ValueError('completed run cannot be resumed')
        if state['contract_digest'] != cfg['digest']: raise ValueError('resume contract drift')
        if (run / 'BUDGET_EXHAUSTED.json').exists(): raise ValueError('budget exhausted; exact run retained, no implicit extension')
        if (run / 'STOP').exists() or (run / 'PAUSE_REQUEST.json').exists():
            cycle_control.resume(run, note=note)
        state.update(status='READY', resume_authorization=note, pending_launcher=launcher)
        write_state(run, state)
    return state


def dispatch(run, note):
    import psutil
    run = Path(run)
    request = run / f'DISPATCH_REQUEST_{time.time_ns()}.json'
    log = run / 'logs' / f'dispatch-{time.time_ns()}.log'; log.parent.mkdir(exist_ok=True)
    common.write_json(request, {'run': str(run), 'user_note': note, 'log': str(log)})
    worker = config.ROOT / 'operations/g2_diagnostic/dispatch.ps1'
    completed = subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
                                '-File', str(worker), '-Request', str(request)], cwd=config.ROOT,
                               capture_output=True, text=True, check=True)
    pid = int(completed.stdout.strip().splitlines()[-1])
    try: created = psutil.Process(pid).create_time()
    except psutil.NoSuchProcess: created = 0.
    common.write_json(run / 'DISPATCH.json', {'pid': pid, 'created': created, 'log': str(log),
                                             'request': str(request), 'utc': common.now_utc()})
    print(json.dumps({'status': 'DISPATCHED', 'pid': pid, 'run': str(run), 'log': str(log)}))


def run_worker(cfg, run, note):
    path = Path(run) / 'PIPELINE_STATE.json'
    state = common.read_json(path)
    if state['contract_digest'] != cfg['digest'] or state['status'] == 'COMPLETE':
        raise ValueError('worker has no matching unfinished dispatch')
    # wait_for_lab never kills the native-lab owner and observes scoped STOP.
    try:
        config.validate(cfg)
        with common.worker_session(run, stage='G2 diagnostic resource admission'):
            state.update(status='WAITING_RESOURCE'); write_state(run, state)
            try:
                wait_for_lab(run)
            except Paused:
                state.update(status='PAUSED'); write_state(run, state)
                return
        with common.worker_session(run, stage='G2 replay diagnostic', device='cuda'):
            state.update(status='RUNNING'); write_state(run, state)
            result = runner.execute(cfg, run)
            state.update(status='COMPLETE' if result else
                         'BUDGET_EXHAUSTED' if (Path(run) / 'BUDGET_EXHAUSTED.json').exists() else 'PAUSED')
            if result:
                state.update(completed_utc=common.now_utc(), result_sha256=common.sha256_file(Path(run) / 'RESULT.json'))
            write_state(run, state)
    except Paused:
        state.update(status='PAUSED'); write_state(run, state)
    except BaseException as exc:
        if isinstance(exc, SystemExit) and str(exc).startswith('STOP present:'):
            common.write_json(Path(run) / 'PAUSE_REQUEST.json', {'boundary': 'before resource admission',
                                                              'updated_utc': common.now_utc()})
            heartbeat = common.read_json(Path(run) / 'heartbeat.json')
            heartbeat.update(status='PAUSED', last_error=None)
            common.write_json(Path(run) / 'heartbeat.json', heartbeat)
            state.update(status='PAUSED'); write_state(run, state)
            return
        state.update(status='FAILED', last_error=f'{type(exc).__name__}: {exc}')
        write_state(run, state)
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'launch', 'resume', 'pause', 'status', 'monitor', 'run'])
    p.add_argument('--run', default=str(config.RUN)); p.add_argument('--user-note'); p.add_argument('--once', action='store_true')
    args = p.parse_args(argv)
    run = Path(args.run).resolve()
    if run != config.RUN.resolve(): raise ValueError('controls bind only the registered diagnostic run')
    if args.command == 'prepare':
        cfg = config.prepare(); print(json.dumps({'status': 'PREPARED_NOT_LAUNCHED', 'digest': cfg['digest']})); return 0
    if args.command == 'status': print(json.dumps(status(run))); return 0
    if args.command == 'monitor':
        from research.p1_closeout import monitor
        original = monitor.snapshot
        monitor.snapshot = lambda path: original(path).replace('P1 research and paper closeout', 'G2 replay diagnostic')
        return monitor.main(['--run', str(run)] + (['--once'] if args.once else []))
    if args.command == 'pause':
        state = status(run)
        if state['status'] in ('COMPLETE', 'PREPARED_NOT_LAUNCHED'):
            raise ValueError('no unfinished diagnostic to pause')
        print(json.dumps(cycle_control.request_pause(run, note='User requested G2 diagnostic pause'))); return 0
    if not args.user_note: raise ValueError('explicit manual run instruction required')
    cfg = config.load()
    if args.command in ('launch', 'resume'):
        config.validate(cfg)
        # Reuse the existing atomic owner implementation to serialize simultaneous control clicks.
        with common.worker_session(run / 'control', stage='G2 diagnostic dispatch control'):
            start(cfg, run, args.command, args.user_note)
            try:
                dispatch(run, args.user_note)
            except BaseException as exc:
                state = common.read_json(run / 'PIPELINE_STATE.json')
                state.update(status='FAILED_DISPATCH', last_error=f'{type(exc).__name__}: {exc}')
                write_state(run, state)
                raise
    else:
        run_worker(cfg, run, args.user_note)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
