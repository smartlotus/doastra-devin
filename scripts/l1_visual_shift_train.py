"""One pilot training job. Starts only behind the launch gate in visual_shift_pilot."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Mirror scripts/run.ps1's offline cache environment so a direct invocation (the timing-prefix
# path) keeps every cache inside the project exactly as a BAT launch would.
_CACHE = {
    'HF_HOME': '.runtime/cache/hf', 'HF_HUB_CACHE': '.runtime/cache/hf/hub',
    'HF_DATASETS_CACHE': '.runtime/cache/datasets', 'TORCH_HOME': '.runtime/cache/torch',
    'TORCH_EXTENSIONS_DIR': '.runtime/torch_extensions', 'MPLCONFIGDIR': '.runtime/matplotlib',
    'XDG_CACHE_HOME': '.runtime/cache', 'TEMP': '.runtime/tmp', 'TMP': '.runtime/tmp',
    'TMPDIR': '.runtime/tmp', 'CUDA_CACHE_PATH': '.runtime/cuda',
    'NUMBA_CACHE_DIR': '.runtime/numba',
}
for _key, _value in _CACHE.items():
    os.environ.setdefault(_key, str(ROOT / _value))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('PYTHONNOUSERSITE', '1')
os.environ.setdefault('PYTHONUTF8', '1')

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import visual_shift_pilot as pilot  # noqa: E402
from research.generalization import visual_shift_training as training  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/generalization/l1_visual_shift_v1.json')
    parser.add_argument('--arm', required=True, choices=['C', 'T'])
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--prefix-only', action='store_true')
    parser.add_argument('--run')
    args = parser.parse_args(argv)

    cfg = pilot.load_config(ROOT / args.config)
    if args.seed not in cfg['optimizer_seeds']:
        raise ValueError(f'{args.seed} is not one of the reserved optimizer seeds')
    job = next(j for j in pilot.training_jobs(cfg)
               if j['arm'] == args.arm and j['optimizer_seed'] == args.seed)
    run = args.run or str(ROOT / job['run'])
    receipt = training.train_job(cfg, args.arm, args.seed, run, prefix_only=args.prefix_only)
    print(json.dumps({'status': receipt['trainer_result'].get('status'),
                      'arm': args.arm, 'seed': args.seed, 'run': run,
                      'scientific_checkpoint': receipt['scientific_checkpoint']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
