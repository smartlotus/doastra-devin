"""Read-only N5 TUI. Closing this window never stops the coordinator.

Improvements over the N4 monitor:
  * ANSI colour states (running/passed/pending/failed/paused).
  * Per-arm progress bars for training updates and evaluation episodes.
  * Dose-response summary panel that fills itself in as gates commit.
  * Active-budget bar and heartbeat-freshness warning.
Still strictly read-only: it never writes to the run directory.
"""
import argparse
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


def colored(s, code):
    return code + s + RESET if os.name == 'nt' else s


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}


def bar(done, total, width=22):
    if not total:
        return '[' + '-' * width + ']   --%'
    frac = max(0., min(1., done / total))
    filled = int(round(frac * width))
    return '[' + '#' * filled + '-' * (width - filled) + f'] {frac * 100:3.0f}%'


def node_state(run, node, hb, run_status):
    p = run / node['id']
    active = node['id'] in (hb.get('active') or []) or hb.get('stage') == node['id']
    if (p / 'terminal.json').exists() and read(p / 'terminal.json').get('status') == 'COMPLETE':
        return 'DONE', colored('COMPLETE', GREEN)
    if (p / 'gate.json').exists():
        verdict = read(p / 'gate.json').get('verdict')
        if verdict == 'PASS':
            return 'DONE', colored('PASS', GREEN)
        return 'DONE', colored('FAILED', RED)
    if active and run_status in ('RUNNING', 'PAUSE_REQUESTED'):
        return 'CUR', colored(run_status, CYAN + BOLD if run_status == 'RUNNING' else YELLOW + BOLD)
    if run_status == 'FAILED' and active:
        return 'CUR', colored('FAILED', RED + BOLD)
    return 'PEND', colored('pending', DIM)


def snapshot(run):
    h = read(run / 'heartbeat.json')
    m = read(run / 'manifest.json')
    cfg = m.get('config', {})
    if not cfg:
        # Pre-launch: show the registered plan from the frozen config.
        cfg = read(ROOT / 'configs' / 'n5.json')
    status = h.get('status', 'READY - waiting for manual launch')
    lines = []
    title = 'DOASTRA | N5 DOSE-RESPONSE (2/4/8/24 DEMOS x 2 SEEDS) | READ-ONLY'
    lines.append(colored(title, CYAN + BOLD))
    lines.append('Run: ' + str(run))
    age = None
    if (run / 'heartbeat.json').exists():
        age = time.time() - (run / 'heartbeat.json').stat().st_mtime
    age_s = f'{age:.0f}s' + (' STALE' if age is not None and age > 180 else '') if age is not None else '--'
    active = h.get('active') or ([h.get('stage')] if h.get('stage') and h.get('status') in ('RUNNING', 'PAUSE_REQUESTED') else [])
    lines.append('Status: ' + colored(status, CYAN if status == 'RUNNING' else YELLOW if status in
                 ('PAUSED', 'PAUSE_REQUESTED') else GREEN if status == 'COMPLETE' else WHITE)
                 + f'   heartbeat: {age_s}')
    if active:
        evals = [a for a in active if a.startswith('eval_')]
        lines.append(colored(f'Active nodes: {len(active)}  (GPU serial: '
                             + (', '.join(a for a in active if not a.startswith("eval_")) or '--')
                             + f' | eval workers: {len(evals)}/{cfg.get("eval_workers", 1)}: '
                             + ', '.join(evals) + ')', CYAN))
    used = h.get('active_seconds', h.get('used_seconds', 0))
    cap = h.get('cap_seconds', cfg.get('total_active_hours', 8) * 3600)
    lines.append(f'Active budget: {used/3600:.2f} / {cap/3600:.1f} h  '
                 + bar(used, cap, 30) + '   CPU audit: 2 | GPU: 1 (serial) | N6: disabled')
    lines.append('-' * 100)

    arms = cfg.get('arms', [])
    seeds = cfg.get('train_seeds', [])
    updates = cfg.get('updates', 0)
    eval_count = cfg.get('eval_count', 0)
    # Node table: one row per (arm, seed) with train/fit/eval progress.
    for size in arms:
        tag = f'd{size}'
        lines.append(colored(f'ARM {size:>2} demos', MAGENTA + BOLD) + '  ' +
                     colored('(nested prefix, outcome-blind)', DIM))
        for seed in seeds:
            cells = []
            # train
            tr = run / f'train_{tag}_{seed}'
            tp = read(tr / 'heartbeat.json')
            st, mark = node_state(run, {'id': f'train_{tag}_{seed}', 'kind': 'train'}, h, status)
            prog = ''
            if st == 'CUR' and tp.get('updates') is not None:
                prog = f"up {tp.get('updates', 0)}/{updates} loss={tp.get('loss', '--')}"
            elif st == 'DONE':
                t = read(tr / 'terminal.json')
                prog = 'updates ' + str(updates) if t else ''
            cells.append(f'train {mark} {bar(tp.get("updates", 0) if st == "CUR" else (updates if st == "DONE" else 0), updates, 14)} {prog}')
            # fit
            _, fmark = node_state(run, {'id': f'fit_{tag}_{seed}', 'kind': 'fit'}, h, status)
            cells.append(f'fit {fmark}')
            # evals
            for role in ('initial', 'final'):
                eid = f'eval_{tag}_{seed}_{role}'
                ep = run / eid
                st, emark = node_state(run, {'id': eid, 'kind': 'eval'}, h, status)
                ep_hb = read(ep / 'heartbeat.json')
                done_eps = ep_hb.get('completed') if st == 'CUR' else None
                if done_eps is None:
                    done_eps = len(list((ep / 'episodes').glob('*.json'))) if (ep / 'episodes').exists() else 0
                    if st == 'DONE':
                        done_eps = eval_count
                g = read(ep / 'gate.json')
                succ = f' s={g["successes"]}/{g["valid"]}' if g.get('valid') is not None else ''
                cells.append(f'{role[:3]} {emark} {bar(done_eps, eval_count, 14)}{succ}')
            lines.append(f'  seed {seed}  ' + ' | '.join(cells))
    lines.append('-' * 100)

    # Dose-response panel (fills in as gates commit).
    lines.append(colored('DOSE RESPONSE (final role)', MAGENTA + BOLD))
    have_any = False
    for size in arms:
        parts = []
        tot_s = tot_v = 0
        for seed in seeds:
            g = read(run / f'eval_d{size}_{seed}_final' / 'gate.json')
            if g.get('valid') is not None:
                fitm = read(run / f'fit_d{size}_{seed}' / 'gate.json').get('metrics', [])
                vl = next((r['validation_probe_l1_normalized'] for r in fitm if r['role'] == 'final'), None)
                vls = f'{vl:.3f}' if vl is not None else ' -- '
                parts.append(f'seed {seed}: {g["successes"]:>2}/{g["valid"]} (valL1 {vls})')
                tot_s += g['successes']; tot_v += g['valid']
                have_any = True
        if parts:
            rate = f'  arm total {tot_s}/{tot_v}' if tot_v else ''
            lines.append(f'  {size:>3} demos  ' + '   '.join(parts) + colored(rate, BOLD))
    if not have_any:
        lines.append(colored('  (no final gates committed yet)', DIM))
    n4ref = m.get('n4_reference', {}).get('final_home_success')
    n3ref = m.get('n3_reference', {}).get('home_success')
    if n4ref or n3ref:
        lines.append(colored(f'  Reference: N3 final home {n3ref}/39, N4 final home {n4ref}/40 '
                             '(size-2 arm should be comparable to N4 cohort c0)', DIM))
    lines.append('-' * 100)
    rep = read(run / 'report.json')
    if rep.get('rows'):
        lines.append(colored('FINAL REPORT', MAGENTA + BOLD))
        lines.append(f"{'arm':>5}{'seed':>7}{'role':>9}{'trainL1':>9}{'valL1':>8}{'home':>8}")
        for r in rep['rows']:
            lines.append(f"{r['arm_size']:>5}{r['seed']:>7}{r['role']:>9}"
                         f"{r['train_probe_l1_normalized']:>9.3f}{r['validation_probe_l1_normalized']:>8.3f}"
                         f"{str(r['success'])+'/'+str(r['valid']):>8}")
        term = read(run / 'terminal.json')
        if term.get('status') == 'COMPLETE':
            lines.append(colored('RUN COMPLETE - ' + str(term.get('finished', '')), GREEN + BOLD))
    if h.get('log'):
        try:
            with Path(h['log']).open('rb') as f:
                f.seek(0, 2); f.seek(max(0, f.tell() - 3000))
                tail = f.read().decode('utf-8', errors='replace').splitlines()[-4:]
            lines.append(colored('Recent log:', CYAN))
            lines += tail
        except OSError:
            pass
    lines += ['-' * 100,
              'Q: close monitor only. Pause: double-click 暂停N5.bat.',
              'Resume: double-click 发车N5.bat. Saved work is verified before reuse.',
              'No ETA is claimed; the 8-hour budget is a cap, not an estimate.']
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, default=ROOT / 'runs/n5_dose_response')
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
            width, height = shutil.get_terminal_size((120, 44))
            lines = snapshot(a.run)
            if len(lines) > height - 1:
                current = read(a.run / 'heartbeat.json').get('stage', '')
                focus = next((i for i, line in enumerate(lines) if current and (current + ' ') in line), 8)
                room = max(1, height - 14)
                start = max(8, focus - room // 2)
                lines = (lines[:7] + lines[start:start + room] +
                         [colored('Full view: run.ps1 n5-monitor --snapshot', DIM),
                          'Q: close only | 暂停N5.bat: pause | 发车N5.bat: resume'])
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
