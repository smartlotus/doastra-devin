"""Live read-only dashboard for the G05R / G05R2 / G06 rounds.

Replaces a flat text dump with a redrawn dashboard: a progress bar, per-model rows
with their own rate and ETA, the running success counts, a staleness warning when
the heartbeat stops moving, an over-budget warning when the ETA no longer fits the
authorization, the recent units, and the two CPU audits. It writes nothing, starts
nothing and stops nothing.

Usage
-----
    python -B research/deployment_efficiency/g05r_status.py            # one screen
    python -B research/deployment_efficiency/g05r_status.py --watch 5  # redraw every 5s
    python -B research/deployment_efficiency/g05r_status.py --run <dir> --once

The .bat entry calls the watch mode; Ctrl+C (or any key, where the console allows
it) returns to the prompt. The logic lives here, not inline in the .bat, because
cmd expands percent-prefixed tokens inside an inline python string and turns
format specifiers into a SyntaxError.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

RESULTS = ROOT / 'reports/deployment_direction_20261004'
WIDTH = 78
#: Per-unit wall times measured in G05-F, used only for blocks that have not started.
FALLBACK_SECONDS = {'teacher': 120.0, 'student': 15.4}
#: A single episode is not bounded by the mean: a teacher failure runs the full 1000
#: steps and has been observed at ~5 minutes. A fixed short threshold therefore cries
#: wolf, so the threshold is the larger of this floor and four times the slowest mean
#: actually observed.
STALE_FLOOR_SECONDS = 600
STALE_MEAN_MULTIPLE = 4.0


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return None


def human(seconds):
    seconds = float(seconds or 0)
    if seconds < 90:
        return f'{seconds:.0f}s'
    if seconds < 5400:
        return f'{seconds / 60:.1f}min'
    return f'{seconds / 3600:.2f}h'


def rule(char='-'):
    return '+' + char * (WIDTH - 2) + '+'


def display_width(text):
    """Console cells a string occupies; CJK fullwidth characters take two."""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(ch) in 'WF' else 1
               for ch in text)


def row(text=''):
    while display_width(text) > WIDTH - 4:
        text = text[:-1]
    return '| ' + text + ' ' * (WIDTH - 4 - display_width(text)) + ' |'


def bar(done, total, width=46):
    total = max(1, int(total))
    filled = int(round(width * min(done, total) / total))
    return '[' + '#' * filled + '-' * (width - filled) + ']'


def iso_age(seconds):
    return f'{seconds:.0f}s' if seconds < 90 else human(seconds)


def round_dirs(root=None):
    """Round directories under ``runs/``; ``root`` is injectable for tests.

    A glob hit without any round marker (authorization, dispatch state or
    receipts) is an auxiliary directory such as the chain log dir, not a
    round, and would only render as noise."""
    base = Path(root) if root else ROOT / 'runs'
    patterns = ('g05r_*', 'g06_*', 'g05_served_cache_*')
    markers = ('authorization.json', 'DISPATCH_STATE.json', 'receipts')
    return sorted({Path(path) for pattern in patterns
                   for path in glob.glob(str(base / pattern))
                   if Path(path).is_dir()
                   and any((Path(path) / marker).exists() for marker in markers)})


def read_receipts(path):
    """One pass over the committed receipts, newest first."""
    out = []
    for receipt in (path / 'receipts').glob('*.json'):
        body = read_json(receipt) or {}
        if body.get('kind') != 'quality':
            continue
        try:
            modified = receipt.stat().st_mtime
        except OSError:
            modified = 0.0
        out.append({'body': body, 'mtime': modified})
    return sorted(out, key=lambda item: item['mtime'], reverse=True)


def heartbeat_age(headbeat):
    stamp = (headbeat or {}).get('updated_utc')
    if not stamp:
        return None
    try:
        when = datetime.strptime(stamp, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return max(0.0, time.time() - when.timestamp())


def planned_models(path):
    order = read_json(path / 'DISPATCH_ORDER.json') or {}
    return list(order.get('models') or [])


def protocol_lines():
    from research.deployment_efficiency import g05_protocol as protocol_mod
    lines = []
    for label, name in (('G05R ', 'G05R_PROTOCOL.json'),
                        ('G05R2', 'G05R2_PROTOCOL.json'),
                        ('G06  ', 'G06_PROTOCOL.json')):
        path = RESULTS / name
        if not path.is_file():
            note = 'absent (candidate pending)' if 'G06' in name else 'absent'
            lines.append(row(f'{label} {note}'))
            continue
        doc = read_json(path)
        digest = protocol_mod.protocol_digest(doc)
        window = (doc.get('evaluation') or {}).get('reset_window') or {}
        extra = f" N={doc['power']['units_per_condition']}" if doc.get('power') else ''
        lines.append(row(f'{label} digest {digest[:12]}  '
                         f'window {window.get("env_reset_base")}'
                         f'({window.get("count")}){extra}'))
    return lines


def model_rows(path, receipts, expected):
    """done/total, mean, share of the round, and each block's own ETA."""
    models = planned_models(path)
    if not models:
        models = sorted({item['body'].get('model_id') for item in receipts
                         if item['body'].get('model_id')})
    if not models:
        return [], 0.0, False
    per_model = max(1, expected // len(models))
    stats = {}
    for item in receipts:
        entry = stats.setdefault(item['body'].get('model_id'),
                                 {'count': 0, 'seconds': 0.0, 'successes': 0})
        entry['count'] += 1
        entry['seconds'] += float(item['body'].get('wall_s') or 0.0)
        entry['successes'] += 1 if item['body'].get('success') else 0
    rows, eta_total, assumed = [], 0.0, False
    for model in models:
        entry = stats.get(model)
        if entry and entry['count']:
            mean = entry['seconds'] / entry['count']
            left = max(0, per_model - entry['count'])
            eta = left * mean
            rate = human(mean)
            hit = f"{entry['successes']}/{entry['count']} " \
                  f"({100.0 * entry['successes'] / entry['count']:.0f}%)"
        else:
            role = 'teacher' if 'teacher' in model else 'student'
            mean = FALLBACK_SECONDS[role]
            eta = per_model * mean
            rate, hit, assumed = '-', '-', True
        eta_total += eta
        rows.append(f'{model:<24}{entry["count"] if entry else 0:>4}/{per_model:<5}'
                    f'{rate:>8}{hit:>14}{human(eta):>9}')
    return rows, eta_total, assumed


def short_model(model):
    """Compact model names so the recent-units line fits an 80-column console."""
    return (model.replace('teacher_ddpm100', 'teacher')
            .replace('BC_ONLY_seed', 'BC').replace('DISTILLED_seed', 'KD'))


def condition_strip(receipts, model, per_line=2):
    """Per-condition success and mean wall time for one model.

    This is where the time goes, and it is not uniform: a condition whose success
    rate is low runs the full 1000-step cap on every failure, several times slower
    than a condition that mostly succeeds early. Without this strip the rate looks
    arbitrary.
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for item in receipts:
        body = item['body']
        if body.get('model_id') != model:
            continue
        groups[body.get('condition')].append(body)
    if not groups:
        return []
    order = ['home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020']
    cells = []
    for condition in [c for c in order if c in groups] + \
            [c for c in sorted(groups) if c not in order]:
        group = groups[condition]
        wins = sum(1 for body in group if body.get('success'))
        wall = sum(float(body.get('wall_s') or 0.0) for body in group) / len(group)
        label = condition.replace('joint_', '')
        cells.append(f'{label} {wins}/{len(group)} {100.0 * wins / len(group):.0f}% '
                     f'{wall:.0f}s')
    lines = []
    for start in range(0, len(cells), per_line):
        chunk = ' | '.join(cells[start:start + per_line])
        lines.append(('  by cond  ' if start == 0 else '           ') + chunk)
    return lines


_CHAIN_MODULE = None


def chain_module():
    """The auto-chain driver, loaded once; ``None`` when absent/unloadable."""
    global _CHAIN_MODULE
    if _CHAIN_MODULE is None:
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                'g05r_chain_view', ROOT / 'runs/g05r_chain.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _CHAIN_MODULE = module
        except Exception:
            _CHAIN_MODULE = False
    return _CHAIN_MODULE or None


def chain_lines():
    """The auto-chain stage overview (P1 -> P2 -> P3), derived by the chain
    driver itself so the dashboard cannot drift from what the chain does."""
    module = chain_module()
    if module is None:
        return []
    try:
        states = module.stage_states()
    except Exception:
        return []
    return [row(f'chain {label:<18} {state}') for label, state in states]


def compact_title(frame):
    """One always-visible status line for the console title bar: even if the
    body scrolls or freezes, the title keeps telling whether the monitor and
    the round are alive."""
    parts = ['G05R live v3', f'frame {frame}', time.strftime('%H:%M:%S')]
    module = chain_module()
    if module is not None:
        try:
            heartbeat = module.read_json(module.P3_RUN / 'heartbeat.json') or {}
            done, expected = heartbeat.get('completed'), heartbeat.get('expected')
            if done is not None and expected:
                parts.append(f'P3 {done}/{expected} {100.0 * done / expected:.0f}%')
            for label, state in module.stage_states():
                if 'complete' not in state and 'PASS' not in state and 'pending' not in state:
                    parts.append(f'{label}: {state}')
        except Exception:
            pass
    return ' | '.join(parts)


def dashboard(selected=None, runs_root=None):
    from research.deployment_efficiency import g05_protocol as protocol_mod
    now = time.strftime('%Y-%m-%d %H:%M:%S')
    lines = [rule('='),
             row('G05R / G05R2 / G06  monitor      read-only: writes nothing, stops '
                 'nothing'),
             rule('='),
             row(f'now        {now}'),
             *protocol_lines(),
             *chain_lines(),
             rule('=')]
    found = round_dirs(runs_root)
    if selected:
        found = [path for path in found if path.name == selected] or found
    if not found:
        lines += [row('no round directory yet (nothing dispatched)'), rule('=')]
        return lines
    for path in found:
        auth = read_json(path / 'authorization.json') or {}
        state = read_json(path / 'DISPATCH_STATE.json') or {}
        heartbeat = read_json(path / 'heartbeat.json') or {}
        budget = read_json(path / 'budget_ledger.json') or {}
        receipts = read_receipts(path)
        expected = int(heartbeat.get('expected') or 0)
        done = len(receipts)
        cap_hours = auth.get('cap_hours')
        spent = float(budget.get('spent_seconds') or 0.0)
        rows, eta, assumed = (model_rows(path, receipts, expected) if expected
                              else ([], 0.0, True))
        age = heartbeat_age(heartbeat)
        last_unit = receipts[0]['mtime'] if receipts else None
        unit_age = max(0.0, time.time() - last_unit) if last_unit else None
        slowest = 0.0
        for item in receipts:
            body = item['body']
            if body.get('wall_s'):
                slowest = max(slowest, float(body['wall_s']))
        limit = max(STALE_FLOOR_SECONDS, STALE_MEAN_MULTIPLE * slowest)
        lines.append(row(path.name))
        lines.append(row(f'  auth     cap {cap_hours}h   '
                         f'digest {str(auth.get("protocol_digest", ""))[:12]}   '
                         f'{len(auth.get("authorized_actions") or [])} actions'))
        paused = (path / 'STOP').exists()
        status = ('paused' if paused
                  else 'finished' if state.get('finished')
                  else f'aborted at {state.get("aborted_at")}' if state.get('aborted_at')
                  else 'running' if state else 'not-started')
        lines.append(row(f'  status   {status}   heartbeat {heartbeat.get("status", "-")}'
                         + (f'   last unit {iso_age(unit_age)} ago'
                            if unit_age is not None else '')))
        if paused:
            lines.append(row('  PAUSED   STOP present: the round is paused, not failed. '
                             'Committed'))
            lines.append(row('           units are kept. Double-click 恢复G05R取证重放.bat '
                             'to resume.'))
        if expected:
            pct = 100.0 * done / expected
            lines.append(row(f'  progress {bar(done, expected, 40)} '
                             f'{done:>4}/{expected} {pct:>5.1f}%'))
            lines.append(row(f'  budget   {human(spent)} used of {cap_hours}h cap   '
                             f'eta ~{human(eta)}'))
            if assumed:
                lines.append(row('           eta prices the not-yet-started blocks at the '
                                 'measured rate'))
        else:
            lines.append(row('  progress (no heartbeat yet: no unit committed)'))
        stalled = (unit_age is not None and unit_age > limit
                   and status == 'running' and not paused)
        if stalled:
            lines.append(row(f'  WARNING  no unit committed for {iso_age(unit_age)} '
                             f'(threshold {human(limit)}) - the'))
            lines.append(row('           process may have been killed. Re-launch resumes '
                             'from the'))
            lines.append(row('           committed units; nothing is lost.'))
        if cap_hours and spent and eta and (spent + eta) > cap_hours * 3600:
            lines.append(row(f'  WARNING  eta exceeds the remaining cap '
                             f'({human(cap_hours * 3600 - spent)} left); the round would '
                             'stop at'))
            lines.append(row('           BUDGET_EXHAUSTED unless the cap is amended.'))
        if rows:
            lines.append(row('  ' + f'{"model":<24}{"done/total":>10}{"rate":>8}'
                                     f'{"success":>14}{"eta":>9}'))
            for item in rows:
                lines.append(row('  ' + item))
            for model in sorted({item['body'].get('model_id') for item in receipts}):
                for line in condition_strip(receipts, model):
                    lines.append(row(line))
        if receipts:
            tail = ' | '.join(
                f"{short_model(item['body'].get('model_id', '?'))}"
                f"/{item['body'].get('condition')}"
                f"/{item['body'].get('reset_seed')}"
                f" {'ok' if item['body'].get('success') else 'FAIL'}"
                for item in receipts[:2])
            lines.append(row('  recent   ' + tail))
        lines.append(rule())
    audit = read_json(RESULTS / 'G05R_TARGET_ALIGNMENT_AUDIT.json')
    if audit:
        lines.append(row(f'audit    alignment gap '
                         f"{audit['verdict']['old_minus_aligned_mae_m']:.5f} m "
                         f"(served {audit['served_check']['status']})"))
    coverage = read_json(RESULTS / 'G05R_TRUTH_COVERAGE_AUDIT.json')
    if coverage:
        fired = [name for name, item in coverage['registered_triggers'].items()
                 if item.get('fired') is True]
        lines.append(row(f'         coverage near_goal '
                         f"{coverage['near_goal_rotation']['frames']}"
                         f"/{coverage['frames']['total']}  triggers "
                         f"{','.join(fired) if fired else 'none'}"))
    g06 = (RESULTS / 'G06_PROTOCOL.json').is_file()
    lines.append(rule())
    lines.append(row('next     ' + ('candidate chosen -> g06_confirm evaluate'
                                    if g06 else
                                    'G06 needs one candidate: read this round, then the '
                                    'fresh round')))
    lines.append(rule('='))
    return lines


ENABLE_QUICK_EDIT = 0x0040
ENABLE_EXTENDED_FLAGS = 0x0080


def prepare_console():
    """Console setup for the watch loop; returns a clear callable.

    The redraw deliberately uses ``cls`` instead of ANSI escapes: cls is
    handled by the console host itself and cannot leak escape garbage or
    mis-clear on any Windows host, while a first ANSI attempt was reported
    broken on the user's console. Pipend output clears nothing so captures
    stay append-only. QuickEdit selection is disabled so a stray click cannot
    block the writer and freeze the frame (a real failure mode on conhost).
    """
    if os.name != 'nt':
        return lambda: print('\x1b[2J\x1b[H', end='')
    try:
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.windll.kernel32
        inp = kernel32.GetStdHandle(-10)
        in_mode = wintypes.DWORD()
        if kernel32.GetConsoleMode(inp, ctypes.byref(in_mode)):
            kernel32.SetConsoleMode(inp, (in_mode.value | ENABLE_EXTENDED_FLAGS)
                                    & ~ENABLE_QUICK_EDIT)
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.windll.kernel32
        out = kernel32.GetStdHandle(-11)
        mode = wintypes.DWORD()
        if not kernel32.GetConsoleMode(out, ctypes.byref(mode)):
            return lambda: None  # piped: no console to clear
    except Exception:
        return lambda: None
    return lambda: os.system('cls')


def set_console_title(text):
    """Best-effort live title: visible even when the body is scrolled away."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetConsoleTitleW(text[:200])
    except Exception:
        pass


def render(lines, clear):
    clear()
    for line in lines:
        print(line, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', type=float, default=None,
                        help='redraw every N seconds until interrupted')
    parser.add_argument('--once', action='store_true', help='print one screen and exit')
    parser.add_argument('--run', default=None, help='show only this round directory')
    args = parser.parse_args(argv)
    if args.watch and not args.once:
        clear = prepare_console()
        frame = 0
        try:
            while True:
                frame += 1
                set_console_title(compact_title(frame))
                try:
                    render(dashboard(args.run)
                           + [row(f'live v3 - frame {frame} - redraw every '
                                  f'{args.watch:g}s - Ctrl+C to quit')], clear)
                except Exception as error:  # a monitor must not die on a read race
                    print(f'monitor recovered from a read error: {error!r}', flush=True)
                time.sleep(max(1.0, args.watch))
        except KeyboardInterrupt:
            print('\nstopped (the round keeps running; this monitor changes nothing).')
            return 0
    render(dashboard(args.run), lambda: None)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
