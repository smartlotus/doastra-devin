"""One L1_RC0_FRAME_PILOT_V1 training job, launched only behind a bound authorization record.

Mirrors the proven V3 dispatch (`scripts/l1_visual_shift_v3_train.py`): frozen contract,
frozen recipe, charged-prefix support, full receipt.  The only arm difference is the
action representation:

* ABS    — bundle24 verbatim, standard pre/post;
* EE_REL — the deterministic EE-relative statistics twin bundle, `EeRelativePre` wrapped
  around the built pre-processor through the contract's injectable slot, standard REL post.

Both arms run the V3 visual augmentation as a common background recipe (plan §6.2).
No file under ``src/`` and no frozen module is modified.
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

from research.generalization import execution_control  # noqa: E402
from research.generalization import rc0_protocol as protocol  # noqa: E402
from research.generalization import visual_shift_training as vstraining  # noqa: E402


def build_model_ee_rel(stats, c):
    """Contract-injectable: the registered student whose pre converts windows to deltas.

    The EE-relative post-processor is the one built from the twin-bundle statistics, so
    serving denormalizes deltas with exactly the training statistics.
    """
    from research.generalization.ee_reference_rc0 import EeFK, EeRelativePre
    from spatial.core import source_files
    from spatial.student_train import make_student

    policy, pre, post, optimizer, scheduler = make_student(stats, c)
    fk = EeFK(source_files()['xml'])
    return policy, EeRelativePre(pre, fk), post, optimizer, scheduler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / protocol.CONFIG))
    parser.add_argument('--arm', required=True, choices=list(protocol.ARMS))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--prefix-only', action='store_true',
                       help='charged timing prefix: 100 updates inside the own 5000 schedule')
    parser.add_argument('--run')
    args = parser.parse_args(argv)

    cfg = protocol.load_config(args.config)
    if args.seed not in cfg['optimizer_seeds']:
        raise ValueError(f'{args.seed} is not one of the reserved RC0 optimizer seeds')
    job = next(item for item in protocol.training_jobs(cfg)
               if item['arm'] == args.arm and item['optimizer_seed'] == args.seed)
    run = Path(args.run) if args.run else ROOT / job['run']
    digest = protocol.protocol_digest(cfg)

    authorization = protocol.require_launch_authorization(
        'timing_prefix' if args.prefix_only else 'train_job', cfg, run_root=str(run))

    from research.generalization import student_contract_v3 as contract
    from spatial.core import ROOT as SPATIAL_ROOT, inside, write_json
    from spatial.runtime import Paused
    from spatial.student_train import train_spec, validate_train_spec

    recipe = train_spec()
    recipe['seed'] = int(args.seed)
    validate_train_spec(recipe)
    bundle = inside(SPATIAL_ROOT, ROOT / (cfg['data']['bundle_ee_rel'] if args.arm == 'EE_REL'
                                          else cfg['data']['bundle_abs']))
    ids = sorted(json.loads(bundle.read_text(encoding='utf-8-sig'))['train_ids'])
    augmentation = vstraining.build_augmentation(digest, args.arm, args.seed)
    prefix_checkpoint = protocol.PREFIX_STEP if args.prefix_only else None

    ledger = execution_control.campaign_hours(
        run.parent, cfg['evaluation']['minimum_valid_per_cell'])
    execution_control.assert_within_cap(ledger, cfg['budget']['total_active_hours_cap'],
                                        stage='rc0 train dispatch')

    build_model = build_model_ee_rel if args.arm == 'EE_REL' else None
    try:
        result = contract.train(run=run, bundle=str(bundle), ids=ids, c=recipe,
                                build_model=build_model, augmentation=augmentation,
                                prefix_checkpoint=prefix_checkpoint,
                                pause_at_prefix=args.prefix_only, drill=args.prefix_only)
        status = result.get('status')
    except Paused as exc:
        if not (args.prefix_only and (run / 'prefix_state.json').is_file()):
            raise
        result = {'status': 'PAUSED', 'reason': str(exc)}
        status = 'PREFIX_PAUSED'
    if args.prefix_only:
        from spatial.core import read_json
        prefix = read_json(run / 'prefix_state.json')
        if prefix.get('step') != protocol.PREFIX_STEP \
                or prefix.get('total_updates') != protocol.FINAL_STEP:
            raise RuntimeError('the prefix receipt must record step 100 inside a '
                               '5000-update schedule')

    receipt = {'schema': 'l1-rc0-training-receipt-v1', 'protocol': protocol.PROTOCOL,
               'protocol_digest': digest, 'arm': args.arm, 'optimizer_seed': args.seed,
               'run': str(run), 'recipe': recipe,
               'bundle': str(bundle), 'bundle_sha256': protocol.sha256(bundle),
               'augmentation': augmentation.identity() if augmentation else None,
               'contract': contract.contract_identity(),
               'scientific_checkpoint': str(Path(run) / 'checkpoints'
                                            / f'step_{protocol.FINAL_STEP:06d}'),
               'prefix_only': bool(args.prefix_only), 'status': status,
               'trainer_result': result, 'authorization': authorization,
               'campaign_ledger_at_dispatch': {'total_hours': ledger['total_hours'],
                                               'cap_hours': cfg['budget']['total_active_hours_cap']},
               'execution_enabled': False}
    write_json(Path(run) / 'rc0_receipt.json', receipt, overwrite=True)
    print(json.dumps({'status': status, 'arm': args.arm, 'seed': args.seed, 'run': str(run),
                      'scientific_checkpoint': receipt['scientific_checkpoint']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
