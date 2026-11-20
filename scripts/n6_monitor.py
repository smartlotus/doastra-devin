"""Read-only N6 TUI: two experiment groups in one window. Closing never stops the coordinator.

Group a (ACT, spatial coverage) shows per-condition success rates parsed from the
committed evaluation summaries, because the coverage contrast is only readable
per condition. Group b (Diffusion) shows home success against the N5 ACT anchors.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]

if os.name == 'nt':
    import ctypes
    _k = ctypes.windll.kernel32

RESET, DIM, BOLD = '\x1b[0m', '\x1b[2m', '\x1b[1m'
CYAN, GREEN, YELLOW, RED, MAGENTA, WHITE = ('\x1b[36m', '\x1b[32m', '\x1b[33m',
                                            '\x1b[31m', '\x1b[35m', '\x1b[97m')
GROUP_LABEL = {'a': 'GROUP A  ACT spatial-coverage (tgt5s / tgt5f / cov13)',
               'b': 'GROUP B  Diffusion same-data replication (d8 / d24)'}


def colored(s, code):
    return code + s + RESET if os.name == 'nt' else s


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}


def bar(done, total, width=14):
    if not total:
        return '[' + '-' * width + ']   --%'
    frac = max(0., min(1., done / total))
    filled = int(round(frac * width))
    return '[' + '#' * filled + '-' * (width - filled) + f'] {frac * 100:3.0f}%'


def node_state(run, node_id, hb, run_status):
    p = run / node_id
    active = node_id in (hb.get('active') or []) or hb.get('stage') == node_id
    if (p / 'terminal.json').exists() and read(p / 'terminal.json').get('status') == 'COMPLETE':
        return 'DONE', colored('COMPLETE', GREEN)
    if (p / 'gate.json').exists():
        ok = read(p / 'gate.json').get('verdict') == 'PASS'
        return 'DONE', colored('PASS' if ok else 'FAILED', GREEN if ok else RED)
    if active and run_status in ('RUNNING', 'PAUSE_REQUESTED'):
        return 'CUR', colored(run_status, CYAN + BOLD if run_status == 'RUNNING' else YELLOW + BOLD)
    if run_status == 'FAILED' and active:
        return 'CUR', colored('FAILED', RED + BOLD)
    return 'PEND', colored('pending', DIM)


def condition_rates(run, eval_id):
    """Per-condition success from the committed evaluation summary, if present."""
    base = run / eval_id
    if not base.exists():
        return None
    dirs = sorted((d for d in base.iterdir() if d.is_dir() and d.name.startswith('analysis_')),
                  key=lambda d: d.stat().st_mtime)
    if not dirs:
        return None
    f = dirs[-1] / 'summary.csv'
    if not f.exists():
        return None
    out = []
    try:
        with f.open(newline='', encoding='utf-8') as fh:
            for row in csv.DictReader(fh):
                succ = row.get('successes') or row.get('success')
                valid = row.get('valid')
                if succ is None or valid is None:
                    continue
                out.append((row.get('condition', '?'), int(float(succ)), int(float(valid))))
    except (OSError, ValueError):
        return None
    return out


def snapshot(run):
    h = read(run / 'heartbeat.json')
    m = read(run / 'manifest.json')
    cfg = m.get('config', {}) or read(ROOT / 'configs' / 'n6.json')
    status = h.get('status', 'READY - waiting for manual launch')
    lines = [colored('DOASTRA | N6  COVERAGE (ACT) + DIFFUSION REPLICATION | READ-ONLY', CYAN + BOLD),
             'Run: ' + str(run)]
    age = time.time() - (run / 'heartbeat.json').stat().st_mtime if (run / 'heartbeat.json').exists() else None
    age_s = (f'{age:.0f}s' + (' STALE' if age and age > 180 else '')) if age is not None else '--'
    lines.append('Status: ' + colored(status, CYAN if status == 'RUNNING' else YELLOW if status in
                 ('PAUSED', 'PAUSE_REQUESTED') else GREEN if status == 'COMPLETE' else WHITE)
                 + f'   heartbeat: {age_s}')
    active = h.get('active') or ([h.get('stage')] if h.get('stage') and status in ('RUNNING', 'PAUSE_REQUESTED') else [])
    if active:
        gpu = [a for a in active if not a.startswith('eval_')]
        evals = [a for a in active if a.startswith('eval_')]
        lines.append(colored(f'Active: GPU serial [{", ".join(gpu) or "--"}]  '
                             f'eval workers {len(evals)}/{cfg.get("eval_workers", 1)} '
                             f'[{", ".join(evals) or "--"}]', CYAN))
    used = h.get('active_seconds', h.get('used_seconds', 0))
    cap = h.get('cap_seconds', cfg.get('total_active_hours', 8) * 3600)
    lines.append(f'Budget: {used/3600:.2f} / {cap/3600:.1f} h  ' + bar(used, cap, 24)
                 + '   eval seeds: a=' + str(cfg.get('eval_seed_base_a')) + ' b=' + str(cfg.get('eval_seed_base_b')))
    lines.append('-' * 104)
    seeds = {}
    for spec in cfg.get('groups', []):
        seeds[spec['group']] = spec['seeds']
    for spec in cfg.get('groups', []):
        g = spec['group']
        lines.append(colored(GROUP_LABEL.get(g, g), MAGENTA + BOLD))
        for arm in spec['arms']:
            for seed in spec['seeds']:
                tag = f'{g}_{arm}_{seed}'
                st, mark = node_state(run, f'train_{tag}', h, status)
                tp = read(run / f'train_{tag}' / 'heartbeat.json')
                ups = tp.get('updates', 0) if st == 'CUR' else (cfg.get('updates', 0) if st == 'DONE' else 0)
                loss = f" loss={tp.get('loss', '--')}" if st == 'CUR' else ''
                cells = []
                cells.append(f"train {mark} {bar(ups, cfg.get('updates', 0))}{loss}")
                _, fmark = node_state(run, f'fit_{tag}', h, status)
                cells.append(f'fit {fmark}')
                for role in ('initial', 'final'):
                    eid = f'eval_{tag}_{role}'
                    st_e, emark = node_state(run, eid, h, status)
                    n_eval = cfg.get('eval_count_a' if g == 'a' else 'eval_count_b', 0)
                    done = read(run / eid / 'heartbeat.json').get('completed', 0) if st_e == 'CUR' else (n_eval if st_e == 'DONE' else 0)
                    g_gate = read(run / eid / 'gate.json')
                    succ = f' s={g_gate["successes"]}/{g_gate["valid"]}' if g_gate.get('valid') is not None else ''
                    cells.append(f'{role[:3]} {emark} {bar(done, n_eval)}{succ}')
                lines.append(f'  {arm:<6} s{seed}  ' + ' | '.join(cells))
    lines.append('-' * 104)
    # Group a per-condition panel (the coverage reading) and group b against N5 anchors.
    lines.append(colored('GROUP A per-condition final success (coverage contrast)', MAGENTA + BOLD))
    any_a = False
    for arm in (cfg.get('groups') or [{}])[0].get('arms', []):
        for seed in (cfg.get('groups') or [{}])[0].get('seeds', []):
            rates = condition_rates(run, f'eval_a_{arm}_{seed}_final')
            if rates:
                any_a = True
                pretty = '  '.join(f'{c.replace("target_", "tgt_").replace("object_", "obj_").replace("joint_", "jnt_")}'
                                   f'={s}/{v}' for c, s, v in rates)
                lines.append(f'  {arm:<6} s{seed}  {pretty}')
    if not any_a:
        lines.append(colored('  (no group-a final evaluations committed yet)', DIM))
    lines.append(colored('GROUP B home vs N5 ACT anchors', MAGENTA + BOLD))
    n5 = {int(r['arm_size']): (r['success'], r['valid']) for r in m.get('n5_reference', [])}
    any_b = False
    for arm in (cfg.get('groups') or [{}, {}])[1].get('arms', []):
        dose = int(arm[1:])
        for seed in (cfg.get('groups') or [{}, {}])[1].get('seeds', []):
            g_gate = read(run / f'eval_b_{arm}_{seed}_final' / 'gate.json')
            if g_gate.get('valid') is not None:
                any_b = True
                ref = n5.get(dose)
                refs = f'   [N5 ACT {dose} demos: {ref[0]}/{ref[1]}]' if ref else ''
                lines.append(f'  {arm:<6} s{seed}  diffusion {g_gate["successes"]}/{g_gate["valid"]}'
                             + colored(refs, DIM))
    if not any_b:
        lines.append(colored('  (no group-b final evaluations committed yet)', DIM))
    rep = read(run / 'report.json')
    if rep.get('rows'):
        term = read(run / 'terminal.json')
        if term.get('status') == 'COMPLETE':
            lines.append(colored('RUN COMPLETE - ' + str(term.get('finished', '')), GREEN + BOLD))
    if h.get('log'):
        try:
            with Path(h['log']).open('rb') as f:
                f.seek(0, 2); f.seek(max(0, f.tell() - 3000))
                tail = f.read().decode('utf-8', errors='replace').splitlines()[-4:]
            lines.append(colored('Recent log:', CYAN)); lines += tail
        except OSError:
            pass
    lines += ['-' * 104,
              'Q: close monitor only. Pause: 暂停N6.bat. Resume: 发车N6.bat (saved work is verified).',
              'No ETA is claimed; the 8-hour budget is a cap, not an estimate.']
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, default=ROOT / 'runs/n6_coverage_diffusion')
    ap.add_argument('--snapshot', action='store_true')
    a = ap.parse_args()
    if a.snapshot:
        print('\n'.join(snapshot(a.run)))
        return
    if os.name == 'nt':
        handle = _k.GetStdHandle(-11); mode = ctypes.c_ulong()
        if _k.GetConsoleMode(handle, ctypes.byref(mode)):
            _k.SetConsoleMode(handle, mode.value | 4)
    try:
        while True:
            width, height = shutil.get_terminal_size((120, 46))
            lines = snapshot(a.run)
            if len(lines) > height - 1:
                current = read(a.run / 'heartbeat.json').get('stage', '')
                focus = next((i for i, line in enumerate(lines) if current and current in line), 8)
                room = max(1, height - 14)
                start = max(7, focus - room // 2)
                lines = (lines[:7] + lines[start:start + room] +
                         [colored('Full view: run.ps1 n6-monitor --snapshot', DIM),
                          'Q: close only | 暂停N6.bat: pause | 发车N6.bat: resume'])
            print('\x1b[H\x1b[2J' + '\n'.join(line[:width - 1] for line in lines[:height - 1]), flush=True)
            if os.name == 'nt':
                import msvcrt
                if msvcrt.kbhit() and msvcrt.getwch().lower() == 'q':
                    break
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
