"""One v2 training job, then the pre-registered checkpoint-rule resolution for its evaluation.

L1 visual-shift pilot v2 (see research/generalization/visual_shift_v2.py and
docs/L1_VISUAL_SHIFT_V2_DESIGN.md). Runs the registered trainer, then resolves the evaluation
checkpoint under the pre-registered rule. No launch without the v2 authorization file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_CACHE = {
    'HF_HOME': '.runtime/cache/hf', 'HF_HUB_CACHE': '.runtime/cache/hf/hub',
    'HF_DATASETS_CACHE': '.runtime/cache/datasets', 'TORCH_HOME': '.runtime/cache/torch',
    'TORCH_EXTENSIONS_DIR': '.runtime/torch_extensions', 'MPLCONFIGDIR': '.runtime/matplotlib',
    'XDG_CACHE_HOME': '.runtime/cache', 'TEMP': '.runtime/tmp', 'TMP': '.runtime/tmp',
    'TMPDIR': '.runtime/tmp', 'CUDA_CACHE_PATH': '.runtime/cuda',
    'NUMBA_CACHE_DIR': '.runtime/numba',
}
for _key, _value in _CACHE.items():
    os.environ[_key] = str(ROOT / _value)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONNOUSERSITE'] = '1'
os.environ['PYTHONUTF8'] = '1'

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

INTERPRETER = Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/python.exe')


def build_augmentation_v2(cfg, arm, seed):
    from research.generalization import visual_shift as vs
    from research.generalization import visual_shift_training as training
    if arm != 'T':
        return None
    seed_value = vs.augmentation_seed('l1-visual-shift-augmentation-v2',
                                      __import__('research.generalization.visual_shift_v2',
                                                 fromlist=['protocol_digest']).protocol_digest(cfg),
                                      arm, seed)
    return training.TorchVisualShift(vs.AugmentationRNG(seed_value, label=f'v2-{arm}-seed{seed}'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/generalization/l1_visual_shift_v2.json')
    parser.add_argument('--arm', required=True, choices=['C', 'T'])
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--resolve-checkpoints', action='store_true',
                        help='after training, resolve the pre-registered checkpoint rule')
    args = parser.parse_args(argv)

    from research.generalization import visual_shift_v2 as v2
    from spatial.core import ROOT as SPATIAL_ROOT, inside, write_json
    from spatial.student_train import train, train_spec, validate_train_spec

    cfg = v2.load_config(ROOT / args.config)
    v2.require_launch_authorization('training a v2 pilot job')
    if args.seed not in cfg['optimizer_seeds']:
        raise ValueError(f'{args.seed} is not one of the registered v2 optimizer seeds')
    job = next(j for j in v2.training_jobs(cfg)
               if j['arm'] == args.arm and j['optimizer_seed'] == args.seed)
    run = inside(SPATIAL_ROOT, ROOT / job['run'])
    ids = list(cfg['data']['training_ids'])
    recipe = train_spec()
    recipe.update(seed=int(args.seed))
    validate_train_spec(recipe)
    augmentation = build_augmentation_v2(cfg, args.arm, args.seed)
    result = train(run=run,
                   bundle=str(inside(SPATIAL_ROOT, ROOT / cfg['data']['bundle'])), ids=ids, c=recipe,
                   drill=False, validation_cells=cfg['training']['validation_cells'],
                   augmentation=augmentation)
    resolved = None
    if args.resolve_checkpoints:
        resolved = v2.resolve_checkpoint(cfg, run_root_of(job, cfg))
        target = run_root_of(job, cfg) / 'manifests' / 'CHECKPOINT_RESOLUTION.json'
        write_json(target, resolved, overwrite=True)
    print(json.dumps({'status': result.get('status'), 'arm': args.arm, 'seed': args.seed,
                      'run': run, 'resolved': resolved}, indent=2))
    return 0


def run_root_of(job, cfg):
    from research.generalization import visual_shift_v2 as v2
    return ROOT / 'runs' / f'l1_visual_shift_{v2.protocol_digest(cfg)[:12]}'


if __name__ == '__main__':
    raise SystemExit(main())
