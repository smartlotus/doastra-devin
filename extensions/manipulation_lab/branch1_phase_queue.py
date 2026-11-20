"""One-shot exact-contract queue -> qualify -> four-episode pilot.

Not a service, scheduler or experiment-state writer. Native phase CLI owns all
scientific state. Queue receipts live separately, and user STOP always wins.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

LAB = Path(__file__).resolve().parent
PROJECT = LAB.parents[1]
PILOT = LAB / '.runtime/branch1_phase_20261020_v1'
OUTPUT = LAB / '.runtime/branch1_phase_queue_20261020_v2'
ENTRY = LAB / 'branch1_phase.py'
QUEUE_ENTRY = PROJECT / 'reports/branch1_cubeplace_20261019/phase_queue_entry.py'
CONTRACT = '27d1531fed080a1ff1f57fddfbc5212c80373ef7808d6c534265dd1d97326c53'
sys.path[:0] = [str(LAB), str(LAB / 'src')]
from manipulation_lab.storage import read_json, file_hash, write_json


def event(token):
    spec = importlib.util.spec_from_file_location('native_process_wait', PROJECT / 'tools/research_wait/observe.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.ProcessEvent(token)


def checked():
    envelope = read_json(PILOT / 'CONTRACT.json')
    if envelope['sha256'] != CONTRACT:
        raise ValueError('Queue targets exactly one immutable pilot contract')
    if file_hash(ENTRY) != envelope['payload']['source_files'][ENTRY.relative_to(PROJECT).as_posix()]:
        raise ValueError('Pilot source drift')
    return envelope


def stop():
    return any(p.exists() for p in (PROJECT / 'STOP', LAB / '.runtime/STOP', PILOT / 'STOP', OUTPUT / 'STOP'))


def note(stage, **extra):
    write_json(OUTPUT / 'STATUS.json', {'stage': stage, 'at': time.time(), 'contract_digest': CONTRACT,
                                      'writes_native_run_state': False, **extra}, replace=True)


def invoke(action):
    checked()
    if stop(): raise InterruptedError('User STOP before native control')
    result = subprocess.run([psutil.Process().exe(), '-B', str(ENTRY), action], cwd=LAB,
        capture_output=True, text=True, encoding='utf-8', timeout=120,
        env=dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1'))
    if result.returncode:
        raise RuntimeError('Native entry refused ' + action + ': ' + result.stderr[-2000:])
    receipt = json.loads(result.stdout)
    if receipt.get('status') != 'DISPATCHED' or receipt.get('contract_digest') != CONTRACT:
        raise ValueError('Unknown dispatch receipt; never retry or duplicate')
    write_json(OUTPUT / f'DISPATCH_{action}.json', receipt)
    return receipt


def wait_native(token, deadline):
    handle = event(token)
    try:
        while not handle.wait(min(30, max(0, deadline - time.monotonic()))):
            # The native worker observes its own scoped/global STOP. Queue never erases it.
            if time.monotonic() >= deadline:
                raise TimeoutError('Queue observation deadline, native worker is not stopped or replayed')
        return handle.code
    finally:
        handle.close()


def worker():
    checked()
    owner = {'pid': os.getpid(), 'created': psutil.Process().create_time(),
             'contract_digest': CONTRACT, 'source_sha256': file_hash(Path(__file__))}
    write_json(OUTPUT / 'owner.json', owner)
    deadline = time.monotonic() + 3600
    terminal = 'ERROR'
    try:
        while True:
            if stop(): raise InterruptedError('User STOP while resource queued')
            lease = PROJECT / '.runtime/campaign.lock'
            if not lease.exists(): break
            token = read_json(lease)
            note('WAITING_EXISTING_RESOURCE_OWNER', resource_owner=token)
            handle = event(token)
            try:
                if handle.missing:
                    raise ValueError('Existing lease owner exited but lease remains; do not clear or guess')
                while not handle.wait(30):
                    if stop(): raise InterruptedError('User STOP while resource queued')
                    if time.monotonic() >= deadline: raise TimeoutError('Bounded resource wait expired')
            finally: handle.close()
            # Allow the owning runtime to release its own lease. Never remove it here.
            for _ in range(40):
                if not lease.exists() or read_json(lease) != token: break
                if stop(): raise InterruptedError('User STOP during lease release')
                time.sleep(.25)
            if lease.exists() and read_json(lease) == token:
                raise ValueError('Closed foreign owner left lease; requires its own runtime disposition')
        state = read_json(PILOT / 'STATE.json')['status']
        if state != 'PREPARED':
            raise ValueError('Queue cannot restart an attempted/terminal pilot: ' + state)
        note('QUALIFYING_EXACT_PILOT')
        qualification = invoke('qualify')
        wait_native(qualification, deadline)
        qualified = read_json(PILOT / 'QUALIFICATION.json')
        if qualified.get('status') != 'PASS' or qualified.get('contract_digest') != CONTRACT:
            raise ValueError('Native qualification did not pass; no science launch')
        if stop(): raise InterruptedError('User STOP after qualification')
        note('EXECUTING_FOUR_REGISTERED_EPISODES')
        science = invoke('start')
        wait_native(science, deadline)
        result = read_json(PILOT / 'RESULT.json')
        budget = read_json(PILOT / 'BUDGET.json')
        if result.get('status') != 'COMPLETE' or result.get('contract_digest') != CONTRACT or budget.get('session_open'):
            raise ValueError('Native pilot incomplete; no retry, preserve all artifacts')
        terminal = 'NATIVE_COMPLETE_AWAITING_INDEPENDENT_AUDIT'
        note(terminal, result_sha256=file_hash(PILOT / 'RESULT.json'), verdict=result['verdict'],
             summaries=result['summaries'])
    except Exception as error:
        note('STOPPED_BY_SCOPED_CONTROL' if isinstance(error, InterruptedError) else 'ERROR_PRESERVED_NO_RETRY',
             error=f'{type(error).__name__}: {error}')
        raise
    finally:
        write_json(OUTPUT / 'END.json', {'at': time.time(), 'terminal': terminal, 'contract_digest': CONTRACT})


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('start', 'worker', 'status'))
    action = parser.parse_args().action
    if action == 'status':
        print(json.dumps(read_json(OUTPUT / 'STATUS.json') if (OUTPUT / 'STATUS.json').exists() else {'stage': 'NOT_STARTED'}, indent=2))
        return
    if action == 'worker': return worker()
    checked()
    if OUTPUT.exists(): raise ValueError('One-shot queue already reserved; inspect it, do not duplicate')
    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_json(OUTPUT / 'RESERVATION.json', {'contract_digest': CONTRACT, 'at': time.time(),
                                            'authority': 'standing experiment authority + current two-endpoint continuation request'})
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_BREAKAWAY_FROM_JOB
    with (OUTPUT / 'queue.log').open('ab', buffering=0) as log:
        child = subprocess.Popen([psutil.Process().exe(), '-u', '-B', str(QUEUE_ENTRY), 'worker'],
            cwd=LAB, env=dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1'),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=flags, close_fds=True)
    print(json.dumps({'queue_pid': child.pid, 'created': psutil.Process(child.pid).create_time(),
                      'output': str(OUTPUT), 'contract_digest': CONTRACT}))


if __name__ == '__main__': main()
