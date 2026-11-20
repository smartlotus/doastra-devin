"""One corrected v3 training job, launched only behind a v3-bound authorization record.

Uses `research.generalization.student_contract_v3`, which applies the lerobot pre-processor exactly
once per micro-batch after the optional training-only augmentation.  The historical
`spatial.student_train.train` is deliberately not called here, and no file under ``src/`` was touched
to get this behaviour, so every earlier frozen training identity still hashes the same.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _key, _value in {'HF_HOME': '.runtime/cache/hf', 'HF_HUB_CACHE': '.runtime/cache/hf/hub',
                     'HF_DATASETS_CACHE': '.runtime/cache/datasets',
                     'TORCH_HOME': '.runtime/cache/torch',
                     'TORCH_EXTENSIONS_DIR': '.runtime/torch_extensions',
                     'XDG_CACHE_HOME': '.runtime/cache', 'TEMP': '.runtime/tmp',
                     'TMP': '.runtime/tmp', 'TMPDIR': '.runtime/tmp',
                     'MPLCONFIGDIR': '.runtime/matplotlib', 'CUDA_CACHE_PATH': '.runtime/cuda',
                     'NUMBA_CACHE_DIR': '.runtime/numba', 'HF_HUB_OFFLINE': '1',
                     'HF_DATASETS_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                     'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1',
                     'PYTHONUTF8': '1'}.items():
    os.environ[_key] = _value if _value in ('1', ':4096:8') else str(ROOT / _value)

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import student_contract_v3 as contract  # noqa: E402
from research.generalization import visual_shift_training as vstraining  # noqa: E402
from research.generalization import visual_shift_v3 as v3  # noqa: E402

AUTH_MARKER = ROOT / 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V3.json'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'configs/generalization'
                                                '/l1_visual_shift_v3.json'))
    parser.add_argument('--arm', required=True, choices=['C', 'T'])
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--prefix-only', action='store_true')
    parser.add_argument('--run')
    args = parser.parse_args(argv)

    cfg = v3.load_config(args.config)
    if args.seed not in cfg['optimizer_seeds']:
        raise ValueError(f'{args.seed} is not one of the reserved v3 optimizer seeds')
    job = next(item for item in v3.training_jobs(cfg)
               if item['arm'] == args.arm and item['optimizer_seed'] == args.seed)
    run = Path(args.run) if args.run else ROOT / job['run']
    digest = v3.protocol_digest(cfg)

    from research.generalization import execution_control
    authorization = execution_control.require_authorized(
        AUTH_MARKER, 'timing_prefix' if args.prefix_only else 'train_job', digest,
        cfg['budget']['total_active_hours_cap'], run_root=str(run))

    from spatial.core import ROOT as SPATIAL_ROOT, inside, write_json
    from spatial.runtime import Paused
    from spatial.student_train import train_spec, validate_train_spec

    recipe = train_spec()
    recipe['seed'] = int(args.seed)
    validate_train_spec(recipe)
    ids = sorted(cfg['data']['training_ids'])
    augmentation = (vstraining.build_augmentation(digest, args.arm, args.seed)
                    if args.arm == 'T' else None)
    bundle = inside(SPATIAL_ROOT, ROOT / cfg['data']['bundle'])
    prefix_checkpoint = v3.PREFIX_STEP if args.prefix_only else None

    ledger = execution_control.campaign_hours(
        run.parent, cfg['evaluation']['minimum_valid_per_cell'])
    execution_control.assert_within_cap(ledger, cfg['budget']['total_active_hours_cap'],
                                        stage='v3 train dispatch')

    try:
        result = contract.train(run=run, bundle=str(bundle), ids=ids, c=recipe,
                                validation_ids_filter=cfg['training']['validation_cells'],
                                augmentation=augmentation,
                                prefix_checkpoint=prefix_checkpoint,
                                pause_at_prefix=args.prefix_only, drill=args.prefix_only)
        status = result.get('status')
    except Paused as exc:
        if not (args.prefix_only and (run / 'prefix_state.json').is_file()):
            raise
        result = {'status': 'PAUSED', 'reason': str(exc)}
        status = 'PREFIX_PAUSED'

    receipt = {'schema': 'l1-visual-shift-v3-training-receipt-v1', 'protocol': v3.PROTOCOL,
               'protocol_digest': digest, 'arm': args.arm, 'optimizer_seed': args.seed,
               'run': str(run), 'recipe': recipe, 'bundle': str(bundle),
               'bundle_sha256': v3.sha256(bundle),
               'statistics_scope': cfg['data']['statistics_scope'],
               'augmentation': augmentation.identity() if augmentation else None,
               'contract': contract.contract_identity(),
               'scientific_checkpoint': str(Path(run) / 'checkpoints' / 'step_005000'),
               'prefix_only': bool(args.prefix_only), 'status': status,
               'trainer_result': result, 'authorization': authorization,
               'campaign_ledger_at_dispatch': {'total_hours': ledger['total_hours'],
                                               'cap_hours': cfg['budget']['total_active_hours_cap']},
               'execution_enabled': False}
    write_json(Path(run) / 'visual_shift_v3_receipt.json', receipt, overwrite=True)
    print(json.dumps({'status': status, 'arm': args.arm, 'seed': args.seed, 'run': str(run),
                      'scientific_checkpoint': receipt['scientific_checkpoint']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
