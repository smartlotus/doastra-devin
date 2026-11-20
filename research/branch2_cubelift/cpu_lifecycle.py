"""Actual detached-entry CPU probe; launcher exit and live overlap are checked."""
import json
from pathlib import Path
import subprocess
import sys
import time

from .common import ROOT, OP, REPORT, read, write, alive


def dispatch():
    probe = 'cpu_' + str(time.time_ns())
    request = OP / (probe + '_REQUEST.json')
    write(request, {'module': 'research.branch2_cubelift.control', 'args': ['cpu-probe', '--probe-id', probe], 'log': str(OP / (probe + '.log'))})
    p = subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(ROOT / 'scripts/fte_detach.ps1'),
                        '-Request', str(request)], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr
    print(json.dumps({'probe_id': probe, 'output': str(OP / probe), 'launcher_pid': __import__('os').getpid(), 'wmi_reply': p.stdout}), flush=True)


def verify():
    # The short launcher Python process is fully exited before observing worker.
    launcher = subprocess.run([sys.executable, '-B', '-m', 'research.branch2_cubelift.cpu_lifecycle', '--dispatch'],
                              capture_output=True, text=True, timeout=35)
    assert launcher.returncode == 0, launcher.stderr
    spec = json.loads(launcher.stdout.strip())
    out = Path(spec['output'])
    deadline = time.monotonic() + 30
    while not (out / 'OWNER.json').exists() and time.monotonic() < deadline: time.sleep(.1)
    owner = read(out / 'OWNER.json')
    before = read(out / 'STATUS.json')
    assert alive(owner), 'Live overlap not observed; do not claim independent coexistence'
    subprocess.run([sys.executable, '-B', '-c', 'sum(range(10000))'], check=True, capture_output=True)
    monitor = subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                              str(ROOT / 'operations/b2_cubelift/entry.ps1'), '-Action', 'Monitor', '-Once'],
                             capture_output=True, text=True, timeout=10)
    assert monitor.returncode == 0, monitor.stderr
    assert alive(owner), 'Worker must remain alive after unrelated CPU and closing the monitor entry'
    print(json.dumps({'status': 'ACTUAL_LIVE_OVERLAP_VERIFIED', 'owner': owner, 'before': before}), flush=True)
    while not (out / 'RESULT.json').exists() and time.monotonic() < deadline: time.sleep(.1)
    result = read(out / 'RESULT.json')
    assert result['status'] == 'COMPLETE_CPU_ONLY' and result['steps'] == 20
    receipt = {'status': 'PASS_ACTUAL_CPU_LIFECYCLE_V2', 'launcher_exited_before_worker_observation': True,
               'launcher': spec, 'owner': owner, 'before': before, 'unrelated_cpu_and_closed_monitor_while_worker_alive': True,
               'result': result, 'native_controls': 0, 'scope': 'Actual production detacher and B2 entry/module; CPU fixture, not policy/native pause-resume qualification',
               'supersedes': 'CPU_LIFECYCLE_ACCEPTANCE.json: first six-second probe finished before live overlap could be observed; that overlap claim was insufficient'}
    write(REPORT / 'CPU_LIFECYCLE_ACCEPTANCE_v2.json', receipt)
    print(json.dumps({'status': receipt['status'], 'result': result}), flush=True)


if __name__ == '__main__':
    dispatch() if '--dispatch' in sys.argv else verify()
