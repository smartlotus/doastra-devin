"""Read-only real-time monitor for the L1_RC0_FRAME_PILOT_V1 campaign.

Starts, pauses and rewrites nothing: every displayed field is read from the campaign's
own receipts (state.json, heartbeat.json, gate.json, prefix_state.json, elapsed.json)
plus nvidia-smi.  Closing the window never stops the campaign; Pause_L1_RC0.bat and
Resume_L1_RC0.bat remain the only control entrances.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from research.generalization import rc0_protocol as protocol  # noqa: E402

AUTH_MARKER = ROOT / 'reports/l1_model_master_20260929/LAUNCH_AUTHORIZATION_RC0.json'


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except Exception:
        return None


def gpu_line():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                              '--format=csv,noheader'], capture_output=True, text=True,
                             timeout=5).stdout.strip()
        return out.splitlines()[0] if out else 'nvidia-smi unavailable'
    except Exception:
        return 'nvidia-smi unavailable'


def render(cfg):
    from research.generalization import execution_control

    run = ROOT / ('runs/l1_rc0_' + protocol.protocol_digest(cfg)[:12])
    state = read_json(run / 'state.json') or {}
    try:
        ledger = execution_control.campaign_hours(run, cfg['evaluation']['minimum_valid_per_cell'])
        ledger_hours = ledger.get('total_hours', 0.0)
    except Exception:
        ledger_hours = -1.0
    lines = [f"=== L1_RC0_FRAME_PILOT_V1  digest {protocol.protocol_digest(cfg)[:12]} ===",
             f"campaign: {state.get('status', 'not-started')}   "
             f"updated: {state.get('updated', '-')}",
             f"run: {run}",
             f"authorization: {'PRESENT' if AUTH_MARKER.is_file() else 'ABSENT'}   "
             f"STOP: {'SET' if (ROOT / 'STOP').exists() else 'no'}   "
             f"ledger: {ledger_hours:.2f} h / "
             f"{cfg['budget']['total_active_hours_cap']} h cap",
             f"GPU: {gpu_line()}"]
    if state.get('error'):
        lines.append(f"last error: {state['error'][:160]}")
    lines.append('--- training (4 jobs, step_005000 each) ---')
    for job in protocol.training_jobs(cfg):
        d = ROOT / job['run']
        hb = read_json(d / 'heartbeat.json') or {}
        prefix = read_json(d / 'prefix_state.json')
        terminal = read_json(d / 'terminal.json') or {}
        complete = (d / 'checkpoints' / f"step_{job['final_step']:06d}").is_dir()
        stage = 'COMPLETE' if complete else hb.get('status', 'pending')
        detail = ''
        if complete:
            detail = f"5000/5000  validation_l1 {terminal.get('validation_l1', float('nan')):.4f}"
        elif hb.get('updates') is not None:
            detail = (f"updates {hb['updates']}/{hb.get('total_updates')} "
                      f"elapsed {hb.get('elapsed', 0) / 60:.1f} min "
                      f"loss {hb.get('loss', float('nan')):.4f}")
        elif prefix:
            detail = f"prefix paused at {prefix.get('step')}/{prefix.get('total_updates')}"
        lines.append(f"  {job['arm']:<6} seed {job['optimizer_seed']}  {stage:<16} {detail}")
    cells = protocol.evaluation_cells(cfg)
    running = [c for c in cells
               if read_json(ROOT / c['run'] / 'heartbeat.json') or {}]
    done, running_now, failing = [], [], []
    for cell in cells:
        gate = read_json(ROOT / cell['run'] / 'gate.json')
        hb = read_json(ROOT / cell['run'] / 'heartbeat.json') or {}
        if gate and gate.get('protocol_digest', '').startswith(protocol.protocol_digest(cfg)[:12]):
            done.append((cell, gate))
        elif hb.get('status') == 'RUNNING':
            running_now.append((cell, hb))
        if hb.get('status') == 'FAILED':
            failing.append((cell, hb))
    lines.append(f'--- evaluation: {len(done)}/{len(cells)} cells complete ---')
    for cell, hb in running_now:
        lines.append(f"  RUNNING {cell['arm']} {cell['condition']}  "
                     f"{hb.get('completed', 0)}/{hb.get('expected')} episodes  "
                     f"{hb.get('seconds', 0) / 60:.1f} min")
    for cell, gate in done[-5:]:
        lines.append(f"  done    {cell['arm']} {cell['condition']}  "
                     f"valid {gate.get('valid')}/{gate.get('count')}  "
                     f"successes {gate.get('successes')}")
    if failing:
        lines.append(f"  FAILED cells: {[c['id'] for c, _ in failing]}")
    lines.append('read-only monitor: closing it never stops the campaign; '
                 'Pause_L1_RC0.bat / Resume_L1_RC0.bat are the control entrances.')
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / protocol.CONFIG))
    parser.add_argument('--interval', type=float, default=5.0)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args(argv)
    cfg = protocol.load_config(args.config)
    while True:
        frame = '\n'.join(render(cfg))
        if args.once:
            print(frame)
            return 0
        subprocess.run(['cls'], shell=True)
        print(frame, flush=True)
        time.sleep(max(2.0, args.interval))


if __name__ == '__main__':
    raise SystemExit(main())
