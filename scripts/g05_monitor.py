"""Read-only G05 TUI. Closing this window never stops a run.

Layout: the featured section is whichever evaluation run is active - dispatch
chain state, a progress bar, the measured pace and its ETA source, the budget
bar against the authorized cap, and the per-model x per-condition success
matrix of committed quality receipts. Every other G05 stage (teacher cache and
the four registered training arms) compresses to one line; earlier run
directories of the same stage collapse into a hidden-count note so the screen
stays readable.

This screen only reads files and never controls anything: the Q key closes the
monitor and nothing else, pausing is a STOP file placed in the run directory by
the run owner, and rates shown here are raw measurements - the acceptance gate
lives in g05_accept.py, not on this screen. The monitor's own ETA bookkeeping
is kept under .runtime/, never inside a run directory. An upgraded monitor
requires closing and reopening the window to load the new implementation.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RUNTIME_DIR = ROOT / '.runtime'
STAGES = (
    ('teacher cache', 'g05_teacher_cache_'),
    ('BC_ONLY 5101', 'g05_bc_only_seed5101_'),
    ('BC_ONLY 5102', 'g05_bc_only_seed5102_'),
    ('DISTILLED 5101', 'g05_distilled_seed5101_'),
    ('DISTILLED 5102', 'g05_distilled_seed5102_'),
)

CONDITIONS = ('home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020')
CONDITION_SHORT = {'home': 'home', 'joint_x_m020': 'x-020', 'joint_x_p020': 'x+020',
                   'joint_y_m020': 'y-020', 'joint_y_p020': 'y+020'}
MODEL_SHORT = {'teacher_ddpm100': 'teacher',
               'BC_ONLY_seed5101': 'BC   5101', 'BC_ONLY_seed5102': 'BC   5102',
               'DISTILLED_seed5101': 'DIST 5101', 'DISTILLED_seed5102': 'DIST 5102'}
CHAIN_STEPS = ('admission', 'latency', 'quality', 'report', 'accept')

RESET = '\x1b[0m'
BOLD = '\x1b[1m'
DIM = '\x1b[2m'
GREEN = '\x1b[32m'
YELLOW = '\x1b[33m'
RED = '\x1b[31m'
CYAN = '\x1b[36m'

_live_cache = {'at': 0.0, 'rows': []}


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}


def age(path):
    path = Path(path)
    if not path.exists():
        return None
    return time.time() - path.stat().st_mtime


def bar(fraction, width, fill='█', empty='░'):
    fraction = max(0.0, min(1.0, fraction or 0.0))
    filled = int(round(fraction * width))
    return fill * filled + empty * (width - filled)


def colored(text, color):
    return f'{color}{text}{RESET}'


def gpu():
    try:
        util = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                               '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=10).stdout.strip()
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                               '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=10).stdout.strip()
        return util, [line for line in apps.splitlines()
                      if line.strip() and line.split(',')[0].strip() not in ('0', '4')]
    except (OSError, subprocess.TimeoutExpired):
        return '--', []


def live_g05_processes(max_age_s=10.0):
    """G05 entry points currently running, by module name (cached ~10s)."""
    now = time.time()
    if now - _live_cache['at'] < max_age_s:
        return _live_cache['rows']
    try:
        out = subprocess.run(
            ['powershell', '-NoProfile', '-Command',
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Select-Object ProcessId,CreationDate,CommandLine | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return _live_cache['rows']
    import re
    rows = []
    try:
        rows = json.loads(out) if out else []
    except ValueError:
        rows = []
    if isinstance(rows, dict):
        rows = [rows]
    live = []
    for row in rows if isinstance(rows, list) else []:
        command = row.get('CommandLine') or ''
        if 'dispatch_g05_f' in command:
            stage = 'eval-driver'
        else:
            match = (re.search(r'deployment_efficiency\.g05_([a-z_]+?)(?:\.py|[\s\'"]|$)', command)
                     or re.search(r'\bg05_([a-z_]+)\.py', command))
            stage = match.group(1) if match else None
        if stage:
            live.append({'stage': stage, 'pid': row.get('ProcessId'),
                         'started': str(row.get('CreationDate') or '')[:19]})
    _live_cache['at'] = now
    _live_cache['rows'] = live
    return live


def stage_state(run, running_stage=()):
    """One line of truth per stage, derived only from files on disk."""
    hb = read(run / 'heartbeat.json')
    result = read(run / 'RESULT.json')
    receipt = read(run / 'RECEIPT.json')
    auth = read(run / 'authorization.json')

    if result.get('status'):
        state = f"{result['status']} {result.get('updates', '?')}/{result.get('target_updates', '?')}"
        if result.get('best', {}).get('loss') is not None:
            state += f" best={result['best']['loss']:.2e}"
    elif receipt.get('schema'):
        state = f"cache {receipt.get('window_count', '?')} windows"
        if receipt.get('determinism_check'):
            state += (' replay=IDENTICAL' if receipt['determinism_check'].get('bit_identical')
                      else ' replay=DIFFERS')
    elif hb.get('status'):
        state = hb['status']
    elif auth and 'teacher_cache' in run.name and 'teacher_cache' in running_stage:
        state = 'RUNNING (no heartbeat for this stage until it finishes)'
    elif auth:
        state = 'AUTHORIZED, not started'
    else:
        state = 'not authorized'
    return state, auth


def active_run(runs_root, prefix):
    """Newest run directory for a stage prefix; older ones collapse to a count."""
    candidates = sorted(runs_root.glob(prefix + '*'))
    if not candidates:
        return None, 0

    def latest_mtime(run):
        stamps = [path.stat().st_mtime for name in
                  ('heartbeat.json', 'RESULT.json', 'RECEIPT.json', 'authorization.json',
                   'DISPATCH_STATE.json')
                  for path in [run / name] if path.exists()]
        return max(stamps) if stamps else 0.0

    ranked = sorted(candidates, key=latest_mtime, reverse=True)
    return ranked[0], len(ranked) - 1


def eval_matrix(run):
    """Committed receipts per (model, condition): [done, successes], plus newest."""
    cells = {}
    newest = None
    newest_mtime = -1.0
    for path in (run / 'receipts').glob('*.json'):
        body = read(path)
        if body.get('kind') != 'quality':
            continue
        key = (body.get('model_id'), body.get('condition'))
        slot = cells.setdefault(key, [0, 0])
        slot[0] += 1
        slot[1] += 1 if body.get('success') else 0
        mtime = path.stat().st_mtime
        if mtime > newest_mtime:
            newest_mtime, newest = mtime, body
    return cells, newest


def chain_cells(run, hb):
    """Dispatch chain rendering: done / running / pending / failed per step."""
    state = read(run / 'DISPATCH_STATE.json')
    if not state:
        return None
    done = {step.get('step'): step.get('exit_code')
            for step in state.get('steps', []) if step.get('exit_code') is not None}
    aborted = state.get('aborted_at')
    cells = []
    for step in CHAIN_STEPS:
        if step in done:
            code = done[step]
            note = ''
            if step == 'report' and code == 4:
                note = '(miss verdict)'
            if step == 'accept':
                note = {0: '(PASS)', 4: '(GATE_MISS)', 5: '(BLOCKED)'}.get(code, f'(exit {code})')
            color = GREEN if code == 0 else (YELLOW if code == 4 else RED)
            glyph = '✗' if code not in (0, 4) else '✓'
            cells.append(colored(f'{step} {glyph}{note}', color))
        elif hb.get('status') == 'RUNNING' and hb.get('phase') == step:
            cells.append(colored(f'{step} ▶', CYAN))
        else:
            cells.append(DIM + step + ' ·' + RESET)
    return cells


def eval_section(run, lines):
    auth = read(run / 'authorization.json')
    hb = read(run / 'heartbeat.json')
    ledger = read(run / 'budget_ledger.json')
    resets = read(run / 'RESETS_MATERIALIZED.json')
    latency = read(run / 'LATENCY_REPORT.json')
    cells, newest = eval_matrix(run)
    total_done = sum(v[0] for v in cells.values())

    lines.append(colored('── G05-F DEVELOPMENT EVALUATION ', BOLD + CYAN)
                 + DIM + str(run.name) + RESET)
    digest = (auth.get('protocol_digest') or '')[:12]
    lines.append(f'protocol digest {digest or "--"}   '
                 f'cap {auth.get("cap_hours", "?")} GPU h   '
                 f'admission {read(run / "GPU_ADMISSION.json").get("admission", "--")}')

    chain = chain_cells(run, hb)
    if chain:
        lines.append('dispatch : ' + '   '.join(chain))

    fraction = total_done / 625
    lines.append(f'progress [{colored(bar(fraction, 34), CYAN)}] '
                 f'{total_done}/625 ({fraction * 100:.1f}%)')
    if ledger.get('spent_seconds') is not None and auth.get('cap_hours'):
        spent_h = ledger['spent_seconds'] / 3600
        cap_h = float(auth['cap_hours'])
        lines.append(f'budget   [{colored(bar(spent_h / cap_h, 34), YELLOW)}] '
                     f'{spent_h:.2f}/{cap_h:.2f} GPU h')

    hb_age = age(run / 'heartbeat.json')
    if hb_age is not None:
        # an eval heartbeat updates once per committed episode; teacher episodes
        # run minutes long, so 'fresh' has to tolerate a full episode
        color = GREEN if hb_age < 400 else (YELLOW if hb_age < 900 else RED)
        stale = colored('  <-- STALE, verify before assuming death', RED) if hb_age > 900 else ''
        current = (f"{hb.get('model', '--')} · {hb.get('condition', '--')}" if hb else '--')
        lines.append(f'current  : {current}')
        lines.append(f'heartbeat: {colored(f"{hb_age:.0f}s old", color)}{stale}')
    if newest:
        outcome = 'SUCCESS' if newest.get('success') else 'fail'
        color = GREEN if newest.get('success') else RED
        lines.append(f'last unit: {MODEL_SHORT.get(newest.get("model_id"), newest.get("model_id"))} '
                     f'{CONDITION_SHORT.get(newest.get("condition"), newest.get("condition"))} '
                     f'seed {newest.get("reset_seed")} '
                     f'{colored(outcome, color)} steps={newest.get("steps")} '
                     f'wall={newest.get("wall_s", 0):.0f}s')

    if resets.get('count') is not None:
        lines.append(f'resets    : {resets["count"]} materialized '
                     f'(base {resets.get("registered_base", "?")}, '
                     f'substituted {len(resets.get("substituted") or [])})')
    if latency.get('models'):
        spans = []
        for name, record in sorted(latency['models'].items()):
            lat = record.get('latency') or {}
            if lat.get('p50') is not None:
                spans.append(f"{MODEL_SHORT.get(name, name)} {lat['p50']:.1f}/{lat['p95']:.1f}ms")
        if spans:
            lines.append('latency   : ' + ' · '.join(spans))

    eta = eta_line(run, cells)
    if eta:
        lines.append(eta)

    lines.append('success matrix (committed/25 · success rate; raw numbers only, the')
    lines.append('              frozen gate lives in g05_accept.py, not on this screen):')
    header = (f'  {"model":<11}'
              + ''.join(f'{CONDITION_SHORT[c]:>11}' for c in CONDITIONS)
              + f'{"total":>15}')
    lines.append(colored(header, BOLD))
    models = ['teacher_ddpm100'] + [f'{arm}_seed{seed}' for arm in ('BC_ONLY', 'DISTILLED')
                                    for seed in (5101, 5102)]
    for model in models:
        label = MODEL_SHORT.get(model, model)
        row = f'  {label:<11}'
        m_done = 0
        m_success = 0
        for condition in CONDITIONS:
            done, success = cells.get((model, condition), (0, 0))
            m_done += done
            m_success += success
            if not done:
                row += DIM + f'{"·":>11}' + RESET
                continue
            rate = success / done
            color = GREEN if rate >= 0.6 else (YELLOW if rate >= 0.3 else RED)
            row += colored(f'{done:>3}/25 {rate * 100:>3.0f}%', color)
        if m_done:
            row += colored(f'{m_done:>6}/125 {m_success / m_done * 100:>3.0f}%', BOLD)
        else:
            row += DIM + f'{"not started":>15}' + RESET
        lines.append(row)

    flags = []
    if (run / 'STOP').exists():
        flags.append(colored('STOP present (loop stops at next safe boundary)', YELLOW))
    if (run / 'BUDGET_EXHAUSTED.json').exists():
        flags.append(colored('BUDGET_EXHAUSTED (phase cap reached)', RED))
    if (run / 'PAUSE_REQUEST.json').exists():
        flags.append(colored('PAUSE_REQUEST recorded', YELLOW))
    state = read(run / 'DISPATCH_STATE.json')
    if state.get('aborted_at'):
        flags.append(colored(f"dispatch aborted at {state['aborted_at']}: "
                             f"{state.get('abort_reason', '--')}", RED))
    if flags:
        lines.append('flags     : ' + ' | '.join(flags))


def eta_line(run, cells):
    """ETA from measured per-role pace; the source of every number is on screen."""
    cache = read(RUNTIME_DIR / 'g05_monitor_pace_cache.json')
    teacher_walls = cache.get('teacher_walls') or []
    student_walls = cache.get('student_walls') or []
    teacher_done = sum(v[0] for (model, _c), v in cells.items() if model == 'teacher_ddpm100')
    student_done = sum(v[0] for (model, _c), v in cells.items() if model != 'teacher_ddpm100')
    teacher_left = 125 - teacher_done
    student_left = 500 - student_done
    parts = []
    seconds = 0.0
    known = True
    if teacher_left > 0:
        if teacher_walls:
            avg = sum(teacher_walls) / len(teacher_walls)
            seconds += teacher_left * avg
            parts.append(f'teacher {teacher_left}x{avg:.0f}s measured')
        else:
            known = False
            parts.append(f'teacher {teacher_left} pace unknown')
    if student_left > 0:
        if student_walls:
            avg = sum(student_walls) / len(student_walls)
            seconds += student_left * avg
            parts.append(f'students {student_left}x{avg:.0f}s measured')
        else:
            known = False
            parts.append(f'students {student_left} pace unknown')
    if not parts:
        return None
    if known and seconds > 0:
        finish = time.localtime(time.time() + seconds)
        return (f'ETA      : ~{seconds / 3600:.1f} h -> ~{time.strftime("%H:%M", finish)} '
                f'({", ".join(parts)}; measured on committed receipts)')
    return 'ETA      : unknown yet (' + ', '.join(parts) + ')'


def snapshot(runs_root):
    util_raw, apps = gpu()
    live = live_g05_processes()
    lines = [colored('DOASTRA · G05 LIGHTWEIGHT PARAM COMPRESSION · READ-ONLY MONITOR', BOLD),
             f"{time.strftime('%Y-%m-%d %H:%M:%S')}   GPU: {util_raw}   compute apps: {len(apps)}"]
    if live:
        lines.append('live G05 processes: ' + ', '.join(
            colored(f"{e['stage']}(pid {e['pid']})", CYAN) for e in live))
    else:
        lines.append('live G05 processes: ' + DIM + 'none' + RESET)
    lines.append('')

    eval_runs = sorted(runs_root.glob('g05_eval_*'))
    active_eval, eval_hidden = active_run(runs_root, 'g05_eval_')
    if active_eval is not None:
        eval_section(active_eval, lines)
        if eval_hidden:
            hidden_names = ', '.join(r.name for r in eval_runs if r != active_eval)
            lines.append(DIM + f'({eval_hidden} earlier evaluation run dir(s) hidden: '
                               f'{hidden_names})' + RESET)
        lines.append('')

    lines.append(colored('── OTHER STAGES ', BOLD + CYAN) + DIM + '(newest dir per stage; '
                                                            'earlier digests/pilots hidden)' + RESET)
    running_stage = {entry['stage'] for entry in live}
    for label, prefix in STAGES:
        run, hidden = active_run(runs_root, prefix)
        if run is None:
            continue
        state, auth = stage_state(run, running_stage)
        digest = (auth.get('protocol_digest') or '')[:12]
        hb_age = age(run / 'heartbeat.json')
        hb_note = f'  hb {hb_age:.0f}s' if state.startswith('RUNNING') and hb_age is not None else ''
        extra = f'  (+{hidden} earlier)' if hidden else ''
        color = GREEN if state.startswith('COMPLETE') else (CYAN if state.startswith('RUNNING') else '')
        state_text = colored(state, color) if color else state
        lines.append(f'{label:<15} {run.name}  {state_text}  digest {digest or "--"}{hb_note}{extra}')
    lines.append('')
    lines.append(DIM + 'Q: close this monitor only · pausing = STOP file in the run dir · '
                       'closing this window never stops a run' + RESET)
    lines.append(DIM + 'numbers are read from disk each frame; a missing or stale heartbeat '
                       'is not proof a process exited' + RESET)
    return lines


def measure_pace(runs_root):
    """Refresh the monitor's pace cache (mean wall_s per role) under .runtime/.

    This is monitor bookkeeping, deliberately kept OUT of the run directory so
    the worker stays the only writer there. Only recent episodes count toward
    the average so a pace change shows up in the ETA instead of being diluted.
    """
    run, _hidden = active_run(runs_root, 'g05_eval_')
    if run is None:
        return
    teacher_walls, student_walls = [], []
    for path in (run / 'receipts').glob('*.json'):
        body = read(path)
        if body.get('kind') != 'quality' or body.get('wall_s') is None:
            continue
        (teacher_walls if body.get('model_id') == 'teacher_ddpm100'
         else student_walls).append(float(body['wall_s']))
    payload = {'run': run.name,
               'teacher_walls': teacher_walls[-60:], 'student_walls': student_walls[-60:],
               'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    cache = RUNTIME_DIR / 'g05_monitor_pace_cache.json'
    tmp = cache.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload) + '\n', encoding='utf-8')
    os.replace(tmp, cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, default=ROOT / 'runs')
    ap.add_argument('--snapshot', action='store_true',
                    help='print one frame and exit instead of looping')
    a = ap.parse_args()
    if os.name == 'nt':
        import ctypes
        k = ctypes.windll.kernel32
        handle = k.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        if k.GetConsoleMode(handle, ctypes.byref(mode)):
            k.SetConsoleMode(handle, mode.value | 4)
    if a.snapshot:
        measure_pace(a.run)
        print('\n'.join(snapshot(a.run)))
        return
    frame = 0
    try:
        while True:
            if frame % 5 == 0:
                measure_pace(a.run)
            width, height = shutil.get_terminal_size((110, 40))
            print('\x1b[H\x1b[2J' + '\n'.join(line[:width - 1]
                                             for line in snapshot(a.run)[:height - 1]),
                  flush=True)
            if os.name == 'nt':
                import msvcrt
                if msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in ('\x00', '\xe0'):
                        msvcrt.getwch()  # consume scan-code prefix as a whole
                    elif key.lower() == 'q':
                        break
            frame += 1
            time.sleep(2)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
