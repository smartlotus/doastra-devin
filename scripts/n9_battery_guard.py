"""N9 battery guard: pause the campaign at its atomic boundary before the battery can die.

The 2026-09-22 interruption showed what an uncontrolled stop costs; a laptop that keeps
evaluating until the battery gives out is the same event with a slower fuse. This guard polls
the Windows power status and, once the machine is on battery at or below the threshold, asks
for the designed pause by writing the project-root STOP marker - the same control the monitor's
P key and 暂停N9.bat use. The running chain finishes the current batch, folds the budget and
exits; resume is the ordinary one (恢复N9.bat or R in the monitor), which re-enters at the last
committed batch with all committed records intact. The guard never kills a process, never
deletes STOP, and never resumes the campaign: restarting is the operator's decision, per the
project rules.

Deliberate behaviours:

- Only battery discharge triggers. On AC the charge reading is irrelevant.
- An unreadable or "unknown" percent never triggers: a safety control that pauses a formal
  campaign on bad telemetry is a hazard of its own. Such readings are logged and skipped.
- Debounce: the condition must hold on consecutive polls before STOP is written, so a single
  glitch reading cannot pause a 72-hour campaign.
- Latch: after requesting a pause the guard goes dormant until it has seen AC connected AND
  the charge back at or above --reset-percent. Without the latch, an operator who deliberately
  resumes on battery below the threshold would be paused again within a minute - the guard
  protects the campaign, it does not overrule the operator.
- If STOP already exists when the guard fires, the existing marker is left untouched.
- While the campaign is paused and the machine is on battery, the system-awake request is
  released so the machine may sleep instead of draining the battery to a forced critical
  shutdown; it is re-acquired as soon as the campaign is active again or AC power returns.
  (Lesson of 2026-09-24: the pause at 40% protected the campaign, but the held awake request
  then burned the battery until Windows force-slept the machine at 03:01.)

The guard is self-contained on purpose: it must run under a bare interpreter with no
PYTHONPATH, so it imports nothing from src/ or scripts/. Unless --foreground is given it
re-launches itself detached (no console, own process group), so the window that started it can
be closed - the lesson of the incident.

Stop the guard itself by writing any file at .runtime/n9_battery_guard/STOP (the next poll
exits cleanly) or by killing the pid recorded in the heartbeat.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STOP = ROOT / 'STOP'
DEFAULT_STATE = ROOT / '.runtime' / 'n9_battery_guard'


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [('ACLineStatus', ctypes.c_ubyte), ('BatteryFlag', ctypes.c_ubyte),
                ('BatteryLifePercent', ctypes.c_ubyte), ('SystemStatusFlag', ctypes.c_ubyte),
                ('BatteryLifeTime', ctypes.c_ulong), ('BatteryFullLifeTime', ctypes.c_ulong)]


def read_power() -> dict:
    """GetSystemPowerStatus, normalised. percent is None when Windows cannot say (255 / no battery)."""
    status = SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        raise OSError('GetSystemPowerStatus failed')
    percent = status.BatteryLifePercent
    if percent > 100 or status.BatteryFlag & 128:
        percent = None
    return {'ac': {0: 'battery', 1: 'ac'}.get(status.ACLineStatus, 'unknown'),
            'percent': percent,
            'seconds_left': None if status.BatteryLifeTime == 0xFFFFFFFF else status.BatteryLifeTime}


ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def hold_system_awake() -> bool:
    """Keep Windows out of sleep / Modern Standby for the life of the guard.

    On S0 'Modern Standby' laptops the 'sleep after = never' timeout does not apply:
    the screen turning off is enough to enter standby (Kernel-Power 506, 'AC/DC Display
    Burst') because compute processes hold no power request, and a suspended campaign
    meter then keeps counting. An active ES_SYSTEM_REQUIRED request blocks that entry;
    the display may still turn off. Returns False off Windows (no-op there).
    """
    if os.name != 'nt':
        return False
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))


def release_system_awake(held: bool) -> None:
    if held:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')


def write_json_atomic(path: Path, payload: dict) -> None:
    """Temp file plus rename: a guard killed mid-write must never leave half a marker."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + '.', suffix='.tmp')
    with os.fdopen(handle, 'w', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=1, ensure_ascii=False)
        stream.write('\n')
    os.replace(temp, path)


def request_pause(stop_path: Path, reading: dict, threshold: int) -> bool:
    """Write the designed pause control. Returns False without touching an existing marker."""
    if stop_path.exists():
        return False
    write_json_atomic(stop_path, {
        'requested': now(), 'stage': 'n9',
        'reason': f'battery guard: on battery at {reading["percent"]}% (threshold {threshold}%)',
        'battery_percent': reading['percent'],
        'source': 'n9_battery_guard.py',
        'resume': 'once AC power is back: run 恢复N9.bat (monitor is read-only)'})
    return True


def run_guard(stop_path: Path, state_dir: Path, threshold: int = 40, reset_percent: int = 50,
              poll_s: float = 30.0, debounce: int = 2, power_fn=read_power,
              sleep_fn=time.sleep, max_polls: int = None, log_fn=print) -> dict:
    """Poll the power status; on a sustained low-battery streak request the designed pause once,
    then stay latched until AC power and a recharged battery have both been seen."""
    state_dir.mkdir(parents=True, exist_ok=True)
    own_stop = state_dir / 'STOP'
    heartbeat_path = state_dir / 'heartbeat.json'
    latched, below, pauses, polls = False, 0, 0, 0
    events = []
    last_ac, last_percent = 'unknown', None
    keep_awake = hold_system_awake()

    def event(text: str) -> None:
        events.append({'at': now(), 'event': text})
        log_fn(f'[n9-battery-guard] {now()} {text}', flush=True)

    held = bool(keep_awake)

    def set_awake(want: bool) -> None:
        # A paused campaign on battery has no work to protect: holding the system awake then
        # only burns the battery towards a forced critical sleep (the 2026-09-24 03:01 event).
        # Release the request and let the machine sleep; re-acquire it as soon as the campaign
        # is active again or AC power returns. Unknown readings change nothing, as always.
        nonlocal held
        if not keep_awake or want == held:
            return
        if want:
            hold_system_awake()
            held = True
            event('system-awake power request re-acquired')
        else:
            release_system_awake(True)
            held = False
            event('system-awake power request released: campaign paused on battery, sleep allowed')

    def heartbeat(exited: bool = False) -> None:
        write_json_atomic(heartbeat_path, {
            'updated': now(), 'pid': os.getpid(), 'exited': exited, 'ac': last_ac,
            'percent': last_percent, 'threshold': threshold, 'reset_percent': reset_percent,
            'armed': not latched, 'pauses_requested': pauses, 'polls': polls,
            'keep_awake': held, 'stop_path': str(stop_path), 'guard_stop': str(own_stop)})

    event(f'armed: pause on battery <= {threshold}% for {debounce} consecutive polls, '
          f're-arm on AC with >= {reset_percent}%, campaign stop marker {stop_path}' +
          (', system-awake power request held (the display may still turn off; it is released '
           'while the campaign is paused on battery, so the machine may sleep)' if keep_awake
           else ', system-awake request unavailable on this platform'))
    try:
      while True:
        reading = power_fn()
        polls += 1
        last_ac, last_percent = reading.get('ac'), reading.get('percent')
        if own_stop.exists():
            event('guard STOP marker present; the guard exits and the campaign is untouched')
            break
        if latched:
            if last_ac == 'ac' and last_percent is not None and last_percent >= reset_percent:
                latched = False
                event(f're-armed on AC at {last_percent}%')
        elif last_ac == 'battery' and last_percent is not None and last_percent <= threshold:
            below += 1
            if below >= debounce:
                wrote = request_pause(stop_path, reading, threshold)
                pauses += 1
                latched = True
                below = 0
                event(f'pause requested at {last_percent}% ' +
                      ('(STOP written; the chain stops at the current batch boundary)'
                       if wrote else '(STOP already present; the existing marker was left untouched)'))
        else:
            if below:
                event(f'below-threshold streak reset at {last_percent}% ({last_ac})')
            below = 0
        set_awake(not (stop_path.exists() and last_ac == 'battery'))
        heartbeat()
        if max_polls is not None and polls >= max_polls:
            break
        sleep_fn(poll_s)
      heartbeat(exited=True)
      return {'polls': polls, 'pauses_requested': pauses, 'latched': latched, 'events': events}
    finally:
      release_system_awake(keep_awake)


def detach(forwarded: list, state_dir: Path) -> int:
    """Re-launch in foreground mode as a detached process, mirroring start_detached: no console
    and a new process group, so closing the launching window cannot kill the guard."""
    state_dir.mkdir(parents=True, exist_ok=True)
    log_path = state_dir / 'guard.log'
    flags = 0x00000008 | 0x00000200 if os.name == 'nt' else 0
    with log_path.open('ab') as log:
        child = subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                                  '--foreground'] + forwarded, cwd=ROOT,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=flags)
    print(f'battery guard detached: pid {child.pid}, log {log_path}, '
          f'heartbeat {state_dir / "heartbeat.json"}', flush=True)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--threshold', type=int, default=40,
                        help='pause when on battery at or below this percent (default 40)')
    parser.add_argument('--reset-percent', type=int, default=50,
                        help='re-arm only once AC is connected and charge reaches this percent')
    parser.add_argument('--poll', type=float, default=30.0, help='seconds between polls')
    parser.add_argument('--debounce', type=int, default=2,
                        help='consecutive low polls required before pausing')
    parser.add_argument('--stop-path', default=str(DEFAULT_STOP),
                        help='campaign STOP marker to write; override only for drills')
    parser.add_argument('--state-dir', default=str(DEFAULT_STATE))
    parser.add_argument('--foreground', action='store_true',
                        help='run the loop in this console instead of self-detaching')
    parser.add_argument('--once', action='store_true',
                        help='print one power reading and exit; never writes STOP')
    args = parser.parse_args(argv)
    if not (1 <= args.threshold <= 99):
        parser.error('--threshold must be within 1..99')
    stop_path = Path(args.stop_path).resolve()
    state_dir = Path(args.state_dir).resolve()
    if args.once:
        print(json.dumps({'reading': read_power(), 'stop_path': str(stop_path),
                          'threshold': args.threshold, 'mode': 'read-only, nothing written'},
                         indent=1), flush=True)
        return 0
    if not args.foreground:
        return detach(['--threshold', str(args.threshold), '--reset-percent', str(args.reset_percent),
                       '--poll', str(args.poll), '--debounce', str(args.debounce),
                       '--stop-path', str(stop_path), '--state-dir', str(state_dir)], state_dir)
    run_guard(stop_path, state_dir, threshold=args.threshold, reset_percent=args.reset_percent,
              poll_s=args.poll, debounce=args.debounce)
    return 0


if __name__ == '__main__':
    sys.exit(main())

