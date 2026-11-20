"""One v2 evaluation cell. Reuses the registered evaluator; the checkpoint is the resolved one.

Runs a cell from the frozen manifests (scripts/l1_visual_shift_eval.py logic), with the model's
checkpoint chosen by the pre-registered rule — never by closed-loop outcome. No launch without the
v2 authorization file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/generalization/l1_visual_shift_v2.json')
    parser.add_argument('--run-root')
    parser.add_argument('--arm', required=True, choices=['C', 'T'])
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--condition', required=True)
    args = parser.parse_args(argv)

    from research.generalization import visual_shift_v2 as v2
    from spatial.core import ROOT as SPATIAL_ROOT, inside, write_json
    from scripts.l1_visual_shift_eval import cell_jobs, run_cell   # reuse the registered driver

    cfg = v2.load_config(ROOT / args.config)
    v2.require_launch_authorization('evaluating a v2 pilot cell')
    run_root = Path(args.run_root) if args.run_root else ROOT / 'runs' / (
        'l1_visual_shift_' + v2.protocol_digest(cfg)[:12])
    cells = json.loads((run_root / 'manifests' / 'EVALUATION_CELLS.json').read_text(encoding='utf-8-sig'))
    resolution = json.loads((run_root / 'manifests' / 'CHECKPOINT_RESOLUTION.json')
                            .read_text(encoding='utf-8-sig'))
    cell = next(c for c in cells if c['arm'] == args.arm and c['optimizer_seed'] == args.seed
                and c['condition'] == args.condition)
    resolved = next(r for r in resolution.values()
                    if r['arm'] == args.arm and r['optimizer_seed'] == args.seed)
    cell = dict(cell, checkpoint=resolved['checkpoint'], checkpoint_rule=resolved['rule'],
                checkpoint_step=resolved['step'])
    gate = run_cell(cfg, cell, str(ROOT / cell['run']))
    write_json(Path(cell['run']) / 'checkpoint_resolution.json',
               {'rule': resolved['rule'], 'step': resolved['step'],
                'checkpoint': resolved['checkpoint']}, overwrite=True)
    print(json.dumps({'cell': cell['id'], 'verdict': gate.get('verdict'),
                      'valid': gate.get('valid'), 'successes': gate.get('successes'),
                      'checkpoint_rule': resolved['rule'], 'checkpoint_step': resolved['step']},
                     indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
