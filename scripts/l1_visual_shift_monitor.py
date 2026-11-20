"""Read-only monitor for the L1 visual-shift pilot. It starts, pauses and rewrites nothing."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import visual_shift_pilot as pilot  # noqa: E402


def render(state):
    lines = [f"protocol_digest: {state['protocol_digest']}",
             f"run: {state['run']}",
             f"models: {state['training_models_complete']}/{state['models_expected']} COMPLETE",
             f"cells: {state['evaluation_cells_pass']}/{state['cells_expected']} PASS",
             f"operation: {state.get('operation_status', {}).get('status', 'NONE')}"]
    for row in state['training']:
        lines.append(f"  T {row['arm']} seed={row['optimizer_seed']} {row['status']} "
                     f"updates={row['updates']} elapsed={row['elapsed_seconds']} "
                     f"final_cp={row['final_checkpoint_present']}")
    for row in state['evaluation']:
        lines.append(f"  E {row['arm']} seed_pair={row['seed_base']} {row['condition']} "
                     f"{row['status']} valid={row['valid']} successes={row['successes']}")
    lines.append('Monitoring is read-only. Pause with 暂停L1视觉位移.bat; stop with the project STOP marker.')
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/generalization/l1_visual_shift_v1.json')
    parser.add_argument('--interval', type=float, default=10.0)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args(argv)
    cfg = pilot.load_config(ROOT / args.config)
    run = ROOT / 'runs' / f'l1_visual_shift_{pilot.protocol_digest(cfg)[:12]}'
    while True:
        state = pilot.status(run, cfg) if (run / 'manifests' / 'TRAINING_JOBS.json').is_file() else {
            'protocol_digest': pilot.protocol_digest(cfg), 'run': str(run),
            'training_models_complete': 0, 'models_expected': 6,
            'evaluation_cells_pass': 0, 'cells_expected': 30, 'training': [], 'evaluation': []}
        print('\n'.join(render(state)), flush=True)
        if args.once:
            return 0
        time.sleep(max(1.0, args.interval))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
