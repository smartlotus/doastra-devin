"""Operational watchdog: relaunch the finite ACT controller after transient stops.

It never edits the controller or creates provider transactions; it only calls
the sanctioned launcher, which takes the chain locks and reuses an exact
existing Save. Bounded by a wall window and a relaunch count.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path('C:/Users/28389/Desktop/doastraforgpt')
HERE = ROOT / 'reports/three_lines_completion_20261104/act/finite_chain'
ACT = ROOT / 'reports/three_lines_completion_20261104/act'
OUT = HERE / 'watchdog'
OUT.mkdir(exist_ok=True)
LOG = OUT / 'events.jsonl'
WINDOW = 8 * 3600
INTERVAL = 120
MAX_RELAUNCH = 40


def emit(event, **kv):
    row = dict(event=event, observed_epoch=time.time(), **kv)
    with LOG.open('a', encoding='utf8') as stream:
        stream.write(json.dumps(row) + '\n')
        stream.flush()


def acceptances():
    found = {}
    for path in ACT.glob('continuation*/ACCEPTANCE*.json'):
        try:
            found[int(path.stem.removeprefix('ACCEPTANCE'))] = path
        except ValueError:
            pass
    return found


def controller_pid():
    for proc in psutil.process_iter(['cmdline']):
        try:
            cmd = ' '.join(proc.info['cmdline'] or [])
        except Exception:
            continue
        if 'finite_chain' in cmd and 'controller.py' in cmd:
            return proc.pid
    return None


def main():
    started = time.time()
    launches = 0
    emit('WATCHDOG_START', window=WINDOW, interval=INTERVAL, max_relaunch=MAX_RELAUNCH)
    while time.time() - started < WINDOW:
        if (ROOT / 'STOP').exists() or (HERE / 'STOP').exists():
            emit('WATCHDOG_STOP_MARKER')
            return
        pid = controller_pid()
        if pid:
            time.sleep(INTERVAL)
            continue
        acc = acceptances()
        if not acc:
            emit('WATCHDOG_NO_ACCEPTANCE')
            return
        last = max(acc)
        data = json.loads(acc[last].read_text(encoding='utf8'))
        remaining = data.get('formal_partition_after', {}).get('known_unexecuted')
        if remaining == 0 or last >= 380:
            emit('WATCHDOG_DONE', last_accepted=last, remaining=remaining)
            return
        nxt = last + 1
        if any(ACT.glob(f'continuation*/ACCEPTANCE{nxt:03}.json')):
            time.sleep(INTERVAL)
            continue
        if launches >= MAX_RELAUNCH:
            emit('WATCHDOG_LIMIT', launches=launches, last_accepted=last)
            return
        try:
            result = subprocess.run(
                [sys.executable, '-B', str(HERE / 'launch.py'), '--start', str(nxt),
                 '--max-batches', '100', '--wall-seconds', '172800'],
                cwd=ROOT, capture_output=True, text=True, timeout=120)
            launches += 1
            emit('WATCHDOG_RELAUNCH', start=nxt, returncode=result.returncode,
                 stdout=result.stdout.strip()[:300], stderr=result.stderr.strip()[:300])
        except Exception as exc:
            emit('WATCHDOG_LAUNCH_ERROR', start=nxt, error_type=type(exc).__name__, error=str(exc)[:200])
        time.sleep(INTERVAL)
    emit('WATCHDOG_WINDOW_EXPIRED', launches=launches)


if __name__ == '__main__':
    main()
