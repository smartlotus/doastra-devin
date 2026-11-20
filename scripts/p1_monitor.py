"""Read-only TUI for the P1 bounded repeat-home diagnostic.

Snapshot rendering only. No key dispatches a start, resume or pause: Q closes the window and
nothing else, and Windows extended-key prefixes/scan codes are consumed as a whole so a stray
arrow-key scan code can never be mistaken for a control request. Closing or reopening the window
does not change the detached run.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT)]

import p1_operations as ops  # noqa: E402


def render(snapshot: dict) -> str:
    lines = ['P1 REPEAT-DIAGNOSTIC MONITOR   Q=close (no control keys)',
             f'run: {snapshot.get("recorded_run", {}).get("run") if snapshot.get("recorded_run") else "none recorded"}',
             f'worker alive: {snapshot.get("worker_alive")} | operation: {snapshot.get("operation_status", {}).get("status") if snapshot.get("operation_status") else "none"}',
             f'control STOP set: {snapshot.get("control_stop_set")}']
    budget = snapshot.get('budget_state') or {}
    if budget:
        lines.append(f'active {budget.get("used", 0.)/3600:.3f}/{budget.get("cap", 0.)/3600:.3f} h')
    heartbeat = snapshot.get('heartbeat') or {}
    if heartbeat:
        lines.append(f'run heartbeat: {heartbeat.get("status")} | updated {heartbeat.get("updated", "unknown")}')
    ledger = snapshot.get('COMPLETENESS_LEDGER') or {}
    nodes = ledger.get('nodes') or {}
    if nodes:
        lines.append(f'completeness: {"COMPLETE" if ledger.get("complete") else "INCOMPLETE"}')
        lines.append('- ' * 44)
        for name in sorted(nodes):
            row = nodes[name]
            lines.append(f'{name:<40} {row["present"]:>3}/{row["planned"]:<3} {row["verdict"]}')
    else:
        lines.append('no completeness ledger yet')
    error = snapshot.get('operation_status', {}).get('error')
    if error:
        lines.append(f'last error: {error}')
    lines.append('Closing this window never stops the run: pause only through 暂停P1诊断.bat.')
    return '\n'.join(lines)


def snapshot():
    return ops.status()


def main():
    if not sys.stdout.isatty():
        print(json.dumps(snapshot(), indent=2, ensure_ascii=False))
        return 0
    import msvcrt
    print('\x1b[?1049h', end='')
    try:
        while True:
            try:
                frame = render(snapshot())
            except (OSError, ValueError, KeyError) as exc:
                frame = f'snapshot temporarily unavailable: {exc}'
            sys.stdout.write('\x1b[H\x1b[2J' + frame)
            sys.stdout.flush()
            if msvcrt.kbhit():
                first = msvcrt.getwch()
                if first in ('\x00', '\xe0'):
                    msvcrt.getwch()  # consume the extended-key code as a whole, never a control
                    continue
                if first.lower() == 'q':
                    return 0
            time.sleep(1)
    except KeyboardInterrupt:
        return 0
    finally:
        sys.stdout.write('\x1b[?1049l')
        sys.stdout.flush()


if __name__ == '__main__':
    raise SystemExit(main())
