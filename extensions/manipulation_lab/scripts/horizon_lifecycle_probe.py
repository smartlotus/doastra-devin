"""Finite Windows spawn/observer check; uses the existing CPU heartbeat worker."""
import argparse
import json
import os
import subprocess
import sys
import time
from unittest.mock import patch

import psutil

from manipulation_lab.storage import ROOT, inside, read_json, write_json
from manipulation_lab.cubeplace_monitor import monitor


def wait_until(predicate, timeout):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise RuntimeError('Bounded lifecycle observation timed out')
        time.sleep(.1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    run = inside('.runtime/lifecycle_probes/' + args.name)
    if run.exists():
        raise ValueError('New isolated lifecycle directory required')
    probe = ROOT / 'scripts/cubeplace_lifecycle_probe.py'
    command = [sys.executable, '-B', str(probe), '--run', str(run), '--steps', '80']
    launcher = subprocess.run(command, capture_output=True, text=True, check=True, timeout=15)
    dispatched = json.loads(launcher.stdout)
    token = read_json(run / 'process.json')
    pid = token['pid']
    assert psutil.Process(pid).create_time() == token['created']
    wait_until(lambda: (run / 'heartbeat.json').exists(), 10)
    before = read_json(run / 'heartbeat.json')['step']
    # This operation is explicitly a lifecycle fixture; it cannot be launched/resumed as H01.
    write_json(run / 'request.json', {'kind': 'cubeplace_horizon', 'plan': {'title': 'H01 CPU lifecycle fixture', 'units': []}})
    monitor(run, once=True)
    import msvcrt
    with patch.object(msvcrt, 'kbhit', return_value=True), patch.object(msvcrt, 'getwch', return_value='Q'):
        monitor(run)  # Exercise the actual read-only Q closure.
    subprocess.run([sys.executable, '-B', '-c', 'import time; time.sleep(0.3)'], check=True, timeout=10)
    monitor(run, once=True)  # Reopen observation after launcher/observer exit.
    wait_until(lambda: read_json(run / 'heartbeat.json')['step'] > before + 1, 10)
    assert psutil.Process(pid).create_time() == token['created']
    after = read_json(run / 'heartbeat.json')['step']
    wait_until(lambda: (run / 'complete.json').exists(), 50)
    output = ROOT / '.runtime/preparation' / args.name / 'WINDOWS_LIFECYCLE.json'
    write_json(output, {'status': 'PASS', 'worker_pid': pid, 'created': token['created'],
        'launcher_exited_before_worker': True, 'observer_Q_closed_and_reopened': True,
        'unrelated_CPU_process_completed': True, 'before_step': before, 'after_step': after,
        'complete': read_json(run / 'complete.json'), 'run': str(run),
        'scope': 'actual existing Windows operator._spawn with finite CPU heartbeat; not a formal H01 run'})
    print('PASS: ' + str(output))


if __name__ == '__main__':
    main()
