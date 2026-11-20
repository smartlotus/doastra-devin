"""Read-only G03 monitor. Start/pause/resume exist only through the
authorization/runner CLI; closing this window never touches the worker.

The layout is built for at-a-glance reading: a status header with live ETA,
side-by-side ACT/Diffusion success bars per condition, provisional teacher-
screen verdicts, measured speed (batch=1 latency + real NFE) and the budget
ledger bar. Numbers the worker does not write are shown as unknown instead of
being guessed.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / 'runs' / 'g03_peval_v2_92059f43fbd0'
CONDITIONS = ('home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020')
SCREEN = {'home_min': 0.60, 'shifted_macro_min': 0.40, 'min_condition_min': 0.20}
BAR_WIDTH = 24


def discover_models(cells):
    """Models come from the run's own receipts (registered identities first);
    a run with no receipts yet falls back to an empty view."""
    known = ('teacher_ddpm100', 'fewstep_ddim10', 'hist_act_a0', 'hist_diffusion')
    seen = [m for m in known if m in cells]
    extras = sorted(m for m in cells if m not in known)
    return tuple(seen + extras)

# ANSI colors; enabled once via the conhost VT trick, degraded silently.
_ENABLE_VT = False


def enable_colors():
    global _ENABLE_VT
    if sys.platform == 'win32':
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
                _ENABLE_VT = True
        except Exception:  # noqa: BLE001 - colors are cosmetic
            _ENABLE_VT = False
    else:
        _ENABLE_VT = True


def paint(text, code):
    return f'\x1b[{code}m{text}\x1b[0m' if _ENABLE_VT else text


def good(text):
    return paint(text, '92')


def bad(text):
    return paint(text, '91')


def warn(text):
    return paint(text, '93')


def bold(text):
    return paint(text, '1;96')


def read_control_key(reader):
    """Windows arrow/function keys arrive as a prefix plus a scan code; both
    bytes must be consumed so a down-arrow is never mistaken for a command."""
    key = reader()
    if key in ('\x00', '\xe0'):
        reader()
        return None
    return 'q' if key.lower() == 'q' else None


def safe_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, json.JSONDecodeError):
        return {}


def gpu_state():
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,utilization.gpu,temperature.gpu',
             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        used, util, temp = [v.strip() for v in out.stdout.strip().split(',')]
        return f'{used} MiB | {util}% | {temp} C'
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return 'unknown (nvidia-smi unavailable)'


_PROC_CACHE = {'alive': None, 'at': 0.0, 'key': None}


def worker_patterns(run_root):
    """Liveness patterns for the viewed run: the runner script implied by the
    run-dir prefix (g03/g04/g06 all use the same package) plus, when the
    worker takes an explicit --run, the directory name itself."""
    name = Path(run_root).name
    script = 'g03_runner.py' if name.startswith('g03') else 'g04_runner.py'
    patterns = [f'{script} quality']
    if name.startswith(('g04', 'g06')):
        # these workers receive an explicit --run; the dir name disambiguates
        patterns = [f'{script} quality --run runs{chr(92)}{name}',
                    f'{script} quality --run runs/{name}']
    return patterns


def worker_alive(run_root, max_age_s=15.0):
    """Liveness comes from the process table for THIS run only: the runner
    script is implied by the run-dir prefix, and a worker carrying an explicit
    --run must name this directory. Workers on the default run root match the
    script without --run. The query is slow so results are cached briefly."""
    key = str(run_root)
    now = time.time()
    if _PROC_CACHE['alive'] is not None and _PROC_CACHE['key'] == key             and now - _PROC_CACHE['at'] < max_age_s:
        return _PROC_CACHE['alive']
    name = Path(run_root).name
    script = 'g03_runner.py quality' if name.startswith('g03') else 'g04_runner.py quality'
    try:
        out = subprocess.run(
            ['powershell', '-NoProfile', '-Command',
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "ForEach-Object { $_.CommandLine }"],
            capture_output=True, text=True, timeout=20)
        alive = None
        for line in out.stdout.splitlines():
            if script not in line:
                continue
            if '--run' in line:
                if name in line:
                    alive = True
                    break
                alive = alive or False
            else:
                alive = True
                break
    except (OSError, subprocess.TimeoutExpired):
        alive = None
    _PROC_CACHE['alive'] = alive
    _PROC_CACHE['key'] = key
    _PROC_CACHE['at'] = now
    return alive


def snapshot(run_root):
    run = Path(run_root)
    cells = {}
    walls = {}
    if (run / 'receipts').is_dir():
        for path in sorted((run / 'receipts').glob('*.json')):
            body = safe_json(path)
            if body.get('kind') != 'quality':
                continue
            model = body.get('model_id', 'unknown')
            bucket = cells.setdefault(model, {}).setdefault(
                body.get('condition', 'unknown'), {'n': 0, 's': 0})
            bucket['n'] += 1
            bucket['s'] += int(bool(body.get('success')))
            walls.setdefault(model, []).append(float(body.get('wall_s') or 0.0))
    exists = run.is_dir() and any(run.iterdir()) if run.is_dir() else False
    return {'run': str(run), 'run_exists': exists,
            'budget': safe_json(run / 'budget_ledger.json'),
            'heartbeat': safe_json(run / 'heartbeat.json'),
            'projection': safe_json(run / 'PROJECTION.json'),
            'auth': safe_json(run / 'authorization.json'),
            'prefix': safe_json(run / 'PREFIX_REPORT.json'),
            'cells': cells, 'walls': walls, 'gpu': gpu_state(),
            'worker_alive': worker_alive(run)}


def bar(rate, width=BAR_WIDTH):
    filled = int(round(width * max(0.0, min(1.0, rate))))
    text = '█' * filled + '░' * (width - filled)
    return good(text) if rate >= SCREEN['min_condition_min'] else bad(text)


def screen_row(name, rate, threshold):
    if rate is None:
        return f'{name}: unknown (threshold {threshold:.0%})'
    mark = good('PASS') if rate >= threshold else bad('FAIL')
    return f'{name}: {rate:5.1%} (need {threshold:.0%}) {mark}'


def model_summary(model, cell, walls, expected_per_model=125):
    episodes = sum(b['n'] for b in cell.values())
    successes = sum(b['s'] for b in cell.values())
    overall = successes / episodes if episodes else None
    rates = {c: (cell[c]['s'] / cell[c]['n']
                 if cell.get(c, {}).get('n') else None)
             for c in CONDITIONS}
    home = rates['home']
    shifted = [r for c, r in rates.items() if c != 'home' and r is not None]
    macro = sum(shifted) / len(shifted) if shifted else None
    minimum = min((r for r in rates.values() if r is not None), default=None)
    lines = [f'{model}: {successes} successes / {episodes} episodes '
             f'(of {expected_per_model} planned)'
             f'{f"  {overall:.1%} success" if overall is not None else ""}']
    for c in CONDITIONS:
        n = cell.get(c, {}).get('n', 0)
        if not n:
            lines.append(f'   {c:<14} waiting')
            continue
        r = rates[c]
        lines.append(f'   {c:<14} {cell[c]["s"]:3d}/{n:<3d} {bar(r)} {r:5.1%}')
    if episodes >= expected_per_model:
        label = good('FINAL')
    else:
        label = warn(f'provisional ({expected_per_model - episodes} episodes left)')
    if home is None or macro is None or minimum is None:
        lines.append(f'   teacher screen: unmeasured yet {label}')
    else:
        verdict = (home >= SCREEN['home_min'] and macro >= SCREEN['shifted_macro_min']
                   and minimum >= SCREEN['min_condition_min'])
        verdict_text = good('PASS') if verdict else bad('FAIL')
        lines.append(f'   teacher screen {label}: {verdict_text}')
        lines.append(f'     {screen_row("home", home, SCREEN["home_min"])}')
        lines.append(f'     {screen_row("shifted macro", macro, SCREEN["shifted_macro_min"])}')
        lines.append(f'     {screen_row("min condition", minimum, SCREEN["min_condition_min"])}')
    return lines, overall, walls


def eta_minutes(snapshot_data, expected_per_model=125, models=()):
    remaining = expected_per_model * len(models) - sum(
        sum(b['n'] for b in cell.values()) for cell in snapshot_data['cells'].values())
    walls = [w for model in models
             for w in (snapshot_data['walls'].get(model) or [])]
    if remaining <= 0:
        return 0
    if not walls:
        return None
    recent = walls[-40:]
    return round(remaining * (sum(recent) / len(recent)) / 60.0)


def render(data, height=40, models=None, expected_per_model=125):
    budget = data['budget'] or {}
    auth = data['auth'] or {}
    heartbeat = data['heartbeat'] or {}
    spent = budget.get('spent_seconds')
    cap_hours = auth.get('cap_hours')
    completed = heartbeat.get('completed')
    expected = heartbeat.get('expected')
    models = models or discover_models(data['cells'])
    eta = eta_minutes(data, expected_per_model=expected_per_model, models=models)
    status = 'COMPLETE' if completed == expected else 'RUNNING'
    status_text = good(bold(f'  {status}  ')) if status == 'COMPLETE' else bold('  RUNNING  ')
    protocol_label = auth.get('protocol_id') or str(auth.get('protocol_digest', '?'))[:16]
    if not data.get('run_exists'):
        return [f'====== MEASUREMENT MONITOR - WAITING ======',
                '',
                f'run directory not found or empty:',
                f'  {data["run"]}',
                '',
                'The run has not been created yet (or the --run path is wrong).',
                'This view refreshes automatically once the run exists.',
                '[refresh ~3s] Q = close']
    lines = [f'====== MEASUREMENT MONITOR ({protocol_label}) '
             f'{status_text}======',
             f'run: {data["run"]}',
             '']
    if completed is not None and eta is not None and status != 'COMPLETE':
        lines.append(bold(f'>>> {completed}/{expected} episodes done, '
                          f'about {eta} min remaining <<<'))
    elif status == 'COMPLETE':
        lines.append(good(bold('>>> all 250 episodes committed <<<')))
    lines.append('')
    lines.append(f'worker: {data["worker_alive"]}   GPU: {data["gpu"]}')
    lines.append(f'heartbeat: {heartbeat.get("status", "unknown")} at '
                 f'{heartbeat.get("updated_utc", "unknown")}')
    lines.append('')
    if spent is not None and cap_hours:
        cap_s = float(cap_hours) * 3600
        remaining = max(0.0, cap_s - spent)
        filled = int(30 * min(1.0, spent / cap_s))
        bar_text = '#' * filled + '.' * (30 - filled)
        lines.append(f'budget {spent / 3600:.2f}h / {cap_hours}h [{bar_text}] '
                     f'left {remaining / 3600:.2f}h')
    lines.append('-' * 78)
    for model in models:
        summary, _overall, _walls = model_summary(
            model, data['cells'].get(model, {}), data['walls'].get(model) or [],
            expected_per_model=expected_per_model)
        lines.extend(summary)
        lines.append('')
    prefix = (data['prefix'] or {}).get('models', {})
    if prefix:
        speed_bits = [f'{m}: p50 {s.get("cuda_event_chunk_ms_first3", [None])[-1]} ms '
                      f'(NFE {s.get("nfe_per_chunk_measured", ["?"])[0]})'
                      for m, s in prefix.items()]
        lines.append('speed batch=1 (measured): ' + ' | '.join(speed_bits))
    projection = data['projection']
    if projection:
        lines.append(f"projection: {projection.get('decision')} "
                     f"feasible={projection.get('feasible')}")
    lines.append('-' * 78)
    lines.append('read-only view. control lives in g03_runner.py behind the frozen authorization.')
    return [line for line in lines[:height]]


def main(argv=None):
    enable_colors()
    run_root = argv[0] if argv else str(DEFAULT_RUN)
    while True:
        data = snapshot(run_root)
        os.system('cls')
        print('\n'.join(render(data)))
        print('[refresh ~3s] Q = close')
        if sys.platform == 'win32':
            import msvcrt
            deadline = time.time() + 3.0
            while time.time() < deadline:
                if msvcrt.kbhit():
                    if read_control_key(msvcrt.getwch) == 'q':
                        return 0
                time.sleep(0.05)
        else:
            time.sleep(3.0)


if __name__ == '__main__':
    import os

    raise SystemExit(main())
