"""Real-time read-only TUI for the L1 visual-shift pilot (doastra-research skill: 人工实时监控).

One screen, top-down: overall progress with the active job, GPU resources, per-model training
bars, eval cells folded into one line per model, recent technical errors. Strictly observational
— no key triggers any control and closing the viewer never stops the detached worker.

Usage: 监控L1实时TUI.bat (v1) or 监控L1_V3实时TUI.bat (v3), or
       python -B scripts/l1_visual_shift_tui.py [--study v1|v3] [--interval 2] [--once]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

WIDTH = 118
BAR = 22
FULL, EMPTY = '█', '░'
ANSI = {
    'home': '\x1b[H', 'clear': '\x1b[2J', 'hide': '\x1b[?25l', 'show': '\x1b[?25h',
    'bold': '\x1b[1m', 'dim': '\x1b[2m', 'red': '\x1b[31m', 'green': '\x1b[32m',
    'yellow': '\x1b[33m', 'cyan': '\x1b[36m', 'reset': '\x1b[0m',
}


def rj(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except Exception:
        return {}


def bar(fraction, width=BAR):
    fraction = max(0.0, min(1.0, float(fraction or 0.0)))
    filled = int(round(fraction * width))
    return FULL * filled + EMPTY * (width - filled)


def fmt_secs(seconds):
    seconds = float(seconds or 0)
    if seconds >= 3600:
        return f'{seconds / 3600:.1f}h'
    if seconds >= 60:
        return f'{seconds / 60:.0f}m'
    return f'{seconds:.0f}s'


def gpu_line():
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
             '--format=csv,noheader'], capture_output=True, text=True, timeout=5).stdout.strip()
        return out.replace(', ', ' / ') or 'n/a'
    except Exception:
        return 'n/a'


def latest_operation(run):
    """The newest dispatch whose frozen run equals this identity.

    `l1vs_*` never matched a v3 operation directory (`l1vs3_...`), so the v3 worker panel would have
    read NONE forever while the run itself was live; the run path, not the name prefix, is the
    binding that matters. Sorting on the tuple would compare Path objects on a timestamp tie.
    """
    found = []
    for path in (ROOT / '.runtime/control/operations').glob('l1vs*/request.json'):
        request = rj(path)
        if request.get('run') == str(run):
            found.append((str(request.get('requested_at', '')), path.parent))
    if not found:
        return None, {}
    found.sort(key=lambda row: row[0], reverse=True)
    op = found[0][1]
    return op, rj(op / 'status.json')


def job_row(job):
    """One training-job line: bar, status, loss, ETA."""
    d = ROOT / job['run']
    target = int(job.get('updates') or 5000)
    hb = rj(d / 'heartbeat.json')
    term = rj(d / 'terminal.json')
    probe = rj(d / 'resume_probe.json')
    prefix = rj(d / 'prefix_state.json')
    status = term.get('status') or hb.get('status') or 'NOT_STARTED'
    updates = int(hb.get('updates', term.get('updates', 0)) or 0)
    elapsed = hb.get('elapsed', term.get('elapsed'))
    loss = hb.get('loss')
    tone = {'COMPLETE': 'green', 'RUNNING': 'yellow'}.get(status, 'dim')
    eta = ''
    loss_text = f'loss {float(loss):.4f}' if isinstance(loss, (int, float)) else ''
    if status == 'RUNNING' and updates and isinstance(elapsed, (int, float)) and elapsed > 0:
        rate = elapsed / updates
        eta = f'全程剩 {fmt_secs(rate * (target - updates))}'
    probe_text = '探针PASS' if probe.get('passed') else ''
    # The prefix receipt records the capture point under "step", not "updates".
    prefix_text = f'PFX{int(prefix.get("step", prefix.get("updates", 0)) or 0)}' if prefix else ''
    checkpoint = job.get('checkpoint') or f"{job['run']}/checkpoints/step_{target:06d}"
    cp = '✓' if (ROOT / checkpoint / 'model.safetensors').is_file() else ''
    line = (f"  {job['arm']} {job['optimizer_seed']}  {bar(updates / target)} "
            f"{updates:>4}/{target}  {status:<9} {loss_text:<16} {eta:<10} "
            f"{prefix_text:<8} {probe_text:<7} cp{cp}")
    return line.strip(), tone


def eval_rows(cells, jobs):
    """Fold the 30 cells into 6 per-model lines with per-condition glyphs."""
    rows = []
    order = [job['id'] for job in jobs] + sorted({c['model_id'] for c in cells})
    ordered_ids = [mid for mid in dict.fromkeys(order) if mid in {c['model_id'] for c in cells}]
    for model_id in ordered_ids:
        model_cells = [c for c in cells if c['model_id'] == model_id]
        arm = model_cells[0]['arm']
        seed = model_cells[0]['optimizer_seed']
        detail = []
        pass_count = 0
        for cell in model_cells:
            d = ROOT / cell['run']
            gate = rj(d / 'gate.json')
            hb = rj(d / 'heartbeat.json')
            name = (cell['condition'].replace('joint_', '')
                    .replace('_m0', '-').replace('_p0', '+'))
            if gate.get('verdict') == 'PASS':
                pass_count += 1
                rate = gate.get('successes') / max(1, gate.get('valid') or 1)
                detail.append(f"{name}✓{rate * 100:.0f}%")
            elif hb.get('status') == 'RUNNING':
                detail.append(f'{name}▶')
            else:
                detail.append(f'{name}·')
        frac = pass_count / max(1, len(model_cells))
        rows.append((f"  {arm} {seed}  {bar(frac, 14)} {pass_count}/{len(model_cells)}   "
                     + '  '.join(detail), frac))
    return rows


def build_lines(cfg, interval, study, study_pilot):
    digest12 = study_pilot.protocol_digest(cfg)[:12]
    run = ROOT / 'runs' / f'l1_visual_shift_{digest12}'
    op, op_status = latest_operation(run)
    jobs = rj(run / 'manifests' / 'TRAINING_JOBS.json')
    cells = rj(run / 'manifests' / 'EVALUATION_CELLS.json')
    campaign = rj(run / 'state.json')
    out = []

    models_done = sum(1 for job in jobs
                      if rj(ROOT / job['run'] / 'terminal.json').get('status') == 'COMPLETE')
    cells_pass = sum(1 for cell in cells if (ROOT / cell['run'] / 'gate.json').is_file())
    active = next((job for job in jobs
                   if rj(ROOT / job['run'] / 'heartbeat.json').get('status') == 'RUNNING'), None)
    stop_state = '已请求暂停 (STOP)' if (ROOT / 'STOP').exists() else '运行中'

    runner = rj(run / 'eval_runner.json')
    runner_text = ''
    if runner:
        current = runner.get('current_cell')
        runner_text = (f"  |  eval-runner: {runner.get('status')}"
                       f"{(' ' + str(current)[:20]) if current else ''}")
    prefix_text = (f"  |  stage: {campaign.get('action')}"
                   f" ({campaign.get('status')})" if study == 'v3' else '')
    out.append((f" L1 视觉位移试点 {study.upper()}  {digest12}  |  worker: {op_status.get('status', 'NONE')}"
                f"{runner_text}{prefix_text}  |  {stop_state}", 'bold'))
    out.append((f" GPU {gpu_line()}", 'cyan'))
    overall = 0.5 * models_done / max(1, len(jobs) or 6) + \
        0.5 * cells_pass / max(1, len(cells) or 30)
    out.append((f" 总进度 {bar(overall, 46)} 训练 {models_done}/{len(jobs) or 6} · "
                f"评测 {cells_pass}/{len(cells) or 30}", 'bold'))
    if active:
        hb = rj(ROOT / active['run'] / 'heartbeat.json')
        out.append((f" 正在训练: {active['arm']} {active['optimizer_seed']}  "
                    f"update {hb.get('updates', 0)}/{active.get('updates', 5000)} "
                    f"loss {hb.get('loss', '-')}", 'yellow'))
    if op_status.get('error'):
        out.append((f" worker 错误: {op_status['error'][:100]}", 'red'))
    out.append(('─' * (WIDTH - 1), 'dim'))

    captured = sum(1 for job in jobs if (ROOT / job['run'] / 'prefix_state.json').is_file())
    prefix_note = f'，prefix 已捕获 {captured}/{len(jobs)}' if captured else ''
    out.append((f" 训练 ({models_done}/{len(jobs) or 6} 完成{prefix_note}，科学检查点 = "
                f"{'step_000100 prefix，无疗效读数' if study == 'v3' and campaign.get('action') == 'timing_prefix' else 'step_005000'})", 'bold'))
    for job in jobs:
        text, tone = job_row(job)
        out.append((text, tone))
    out.append(('─' * (WIDTH - 1), 'dim'))

    out.append((f" 评测 ({cells_pass}/{len(cells) or 30} PASS，每格 100 次重置，禁止增广)", 'bold'))
    for text, _frac in eval_rows(cells, jobs):
        out.append((text, 'dim'))
    out.append(('─' * (WIDTH - 1), 'dim'))

    errors = []
    for path in sorted(run.glob('train_*/failure_*.json')):
        row = rj(path)
        if row.get('status') == 'PAUSED':
            continue
        errors.append(f"{path.parent.name}: {str(row.get('error', ''))[:90]}")
    if errors:
        out.append((' 技术错误:', 'red'))
        out += [(f'  {text}', 'red') for text in errors[-2:]]
    out.append((f" 刷新 {interval:.0f}s · READ-ONLY 只读监控，按键无控制，关闭不停任务 · "
                f"Ctrl+C 退出 · 暂停=暂停L1视觉位移.bat · 建议 Windows Terminal 最大化", 'dim'))
    return [(text[:WIDTH - 1].ljust(WIDTH - 1), tone) for text, tone in out]


def draw(lines):
    c = ANSI
    chunks = [c['home'], c['hide']]
    for index, (text, tone) in enumerate(lines):
        color = {'bold': c['bold'], 'red': c['red'], 'green': c['green'],
                 'yellow': c['yellow'], 'dim': c['dim'], 'cyan': c['cyan']}.get(tone, '')
        chunks.append(f'\x1b[{index + 1};1H{c["reset"]}{color}{text}')
    chunks.append(f'\x1b[{len(lines) + 1};1H{c["reset"]}')
    sys.stdout.write(''.join(chunks))
    sys.stdout.flush()


STUDIES = {'v1': ('research.generalization.visual_shift_pilot',
                  'configs/generalization/l1_visual_shift_v1.json'),
           'v3': ('research.generalization.visual_shift_v3',
                  'configs/generalization/l1_visual_shift_v3.json')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=sorted(STUDIES), default='v1',
                        help='which registered pilot to watch; v3 is a different run identity')
    parser.add_argument('--config', default=None)
    parser.add_argument('--interval', type=float, default=2.0)
    parser.add_argument('--once', action='store_true',
                        help='render exactly one frame and exit; used to prove the screen reads real files')
    args = parser.parse_args(argv)
    import importlib
    module_name, default_config = STUDIES[args.study]
    study_pilot = importlib.import_module(module_name)
    cfg = study_pilot.load_config(ROOT / (args.config or default_config))
    interval = max(1.0, float(args.interval))
    if os.name == 'nt':
        os.system('')  # enable ANSI virtual-terminal processing on Windows 10+
    # The screen is built from block glyphs; under this box's default cp936 stdout they cannot be
    # encoded at all, so a launcher that forgets PYTHONUTF8 would kill the monitor mid-frame.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stdout.write(ANSI['clear'])
    try:
        while True:
            draw(build_lines(cfg, interval, args.study, study_pilot))
            if args.once:
                return 0
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(ANSI['show'] + ANSI['reset'] + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
