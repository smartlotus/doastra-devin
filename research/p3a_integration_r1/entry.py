"""Explicit start/resume routing. No default contract or implicit latest run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
from . import campaign, io, terminal


def supervise(contract, run, resume=False):
    run = Path(run).resolve()
    c = campaign.load(contract, run)
    campaign.validate_entry(run, c, resume)
    session = terminal.read(run/'BUDGET.json')['sessions']+1 if resume else 1
    store = io.Store(run, c['storage'])
    guard = run/'supervisor.lock'
    token = dict(pid=os.getpid(), created=psutil.Process().create_time(), session=session, contract_digest=c['digest'])
    store.write(guard, token)
    child = None
    try:
        args = [sys.executable, '-u', '-B', '-m', 'research.p3a_integration_r1.entry',
                'worker', '--contract', str(Path(contract).resolve()), '--run', str(run)]
        if resume:
            args.append('--resume')
        spent = sum(terminal.read(run/'BUDGET.json')['spent_s'].values()) if resume else max(0, time.time()-c['start_wall'])+c['inherited_preparation_s']
        remaining = c['total_s']-spent
        if remaining <= 0:
            raise RuntimeError('Cumulative budget already exhausted')
        started = time.monotonic()
        child = subprocess.Popen(args, cwd=campaign.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        created = psutil.Process(child.pid).create_time()
        expired = False
        try:
            code = child.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            expired = True
            child.kill()  # This Popen process handle belongs to this supervisor.
            code = child.wait()
        supervision = dict(pid=child.pid, created=created, exit_code=code, expired=expired,
                           worker_exited=True, session=session, run=str(run), contract_digest=c['digest'],
                           elapsed_s=time.monotonic()-started)
        # The worker has closed: transfer file inventory ownership to supervisor.
        store = io.bind(run, c['storage'])
        store.write(run/('SUPERVISION_'+str(session)+'.json'), supervision)
        store.remove(guard, expected_sha256=io.sha(guard))
        guard = None
        state = terminal.read(run/'BUDGET.json') if (run/'BUDGET.json').exists() else {}
        if code == 0 and state.get('status') == 'FINALIZING':
            terminal.publish(store, c, supervision)
            return dict(status='COMPLETE', receipt=str(run/'COMPLETE_RECEIPT.json'))
        return dict(status=state.get('status', 'FAILED_BEFORE_BUDGET'), exit_code=code, expired=expired)
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait()
        if guard is not None:
            store = io.Store(run, c['storage'])
            if terminal.read(guard) != token:
                raise RuntimeError('Supervisor ownership changed')
            store.remove(guard, expected_sha256=io.sha(guard))


def status(run, c):
    path = Path(run)/'BUDGET.json'
    state = terminal.read(path) if path.exists() else dict(status='PREPARED')
    complete = False
    if (Path(run)/'COMPLETE_RECEIPT.json').exists():
        complete = terminal.completion(run, c)
    return dict(run=str(run), budget=state, completion_verified=complete,
                status='COMPLETE' if complete else ('FINALIZATION_UNVERIFIED' if state.get('status')=='COMPLETE' else state['status']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['start','resume','supervise','worker','status','check','stop','monitor'])
    parser.add_argument('--contract', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    c = campaign.load(args.contract, args.run)
    if args.action in ('start','resume','supervise'):
        result = supervise(args.contract, args.run, args.action=='resume' or args.resume)
    elif args.action == 'worker':
        try:
            result = dict(status=campaign.execute(args.contract, args.run, args.resume))
        except BaseException as exc:
            store = io.Store(args.run, c['storage'])
            store.write(Path(args.run)/('BOOTSTRAP_ERROR_'+str(os.getpid())+'.json'),
                        dict(type=type(exc).__name__, error=repr(exc), contract_digest=c['digest']))
            raise
    elif args.action == 'check':
        result = dict(completion_verified=terminal.completion(args.run, c))
    elif args.action == 'stop':
        state = terminal.read(Path(args.run)/'BUDGET.json')
        if state['status'] != 'RUNNING':
            raise RuntimeError('Pause request only for an active named run')
        store = io.Store(args.run, c['storage'])
        store.write(Path(args.run)/'STOP', dict(scope=str(Path(args.run).resolve()), request='clean_boundary_pause'), replace=True)
        result = dict(status='PAUSE_REQUESTED')
    elif args.action == 'monitor':
        import msvcrt
        while True:
            print(json.dumps(status(args.run, c)), flush=True)
            until = time.monotonic()+2
            while time.monotonic() < until:
                if msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in ('\x00','\xe0'):
                        msvcrt.getwch()
                    elif key in ('q','Q','\x1b'):
                        return
                time.sleep(.05)
    else:
        result = status(args.run, c)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
