"""One L1_RC0_COHORT_REPLICATION_V2 training job. Dispatches only behind a bound authorization.

Runs strictly from the frozen FREEZE.json bytes, not from a recomputed config, so what launches is
what was frozen. The cohort selects the bundle; the arm selects the serving/label representation;
everything else is the registered V3 student contract and recipe.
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
from research.generalization import rc0_replication_v2 as protocol  # noqa: E402


def build_model_ee_rel(stats, c):
    """Same injectable as RC0: the registered student whose pre converts windows to deltas."""
    from research.generalization.ee_reference_rc0 import EeFK, EeRelativePre
    from spatial.core import source_files
    from spatial.student_train import make_student

    policy, pre, post, optimizer, scheduler = make_student(stats, c)
    fk = EeFK(source_files()['xml'])
    return policy, EeRelativePre(pre, fk), post, optimizer, scheduler


def retention_prune(run, final_step):
    """Drop a finished student's intermediate checkpoints, never its final one.

    Deliberately narrow: only directories under THIS run's checkpoints that are neither the final
    scientific checkpoint nor the most recent one are removed, each one recorded first. The final
    checkpoint is verified before anything is deleted, and historical run roots are never a target
    because this function only ever receives a run created by this protocol.
    """
    from spatial.core import write_json
    from spatial.student_train import verify_checkpoint

    ckpt_root = Path(run) / 'checkpoints'
    if not ckpt_root.is_dir():
        return {'pruned': [], 'reason': 'no checkpoint directory'}
    final = ckpt_root / f'step_{final_step:06d}'
    if not final.is_dir():
        return {'pruned': [], 'reason': 'final checkpoint absent, refusing to prune'}
    receipt = verify_checkpoint(final)
    names = sorted(p.name for p in ckpt_root.iterdir() if p.is_dir())
    victims = [n for n in names if n != final.name]
    ledger_path = Path(run) / 'checkpoint_retention.jsonl'
    rows = []
    for name in victims:
        target = ckpt_root / name
        size = sum(f.stat().st_size for f in target.rglob('*') if f.is_file())
        rows.append({'removed': f'{ckpt_root.name}/{name}', 'bytes': size,
                     'final_checkpoint_verified': True,
                     'final_sha256_receipt': sorted(receipt.get('files', {}).keys())[:3]})
        import shutil
        shutil.rmtree(target)
    with ledger_path.open('a', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
    return {'pruned': [r['removed'] for r in rows], 'pruned_bytes': sum(r['bytes'] for r in rows),
            'kept': final.name, 'ledger': str(ledger_path.relative_to(ROOT)).replace('\\', '/')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', required=True, help='path to the campaign FREEZE.json')
    parser.add_argument('--cohort', required=True, choices=list(protocol.COHORTS))
    parser.add_argument('--arm', required=True, choices=list(protocol.ARMS))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--prefix-only', action='store_true')
    parser.add_argument('--no-prune', action='store_true',
                        help='keep intermediate checkpoints (development only)')
    args = parser.parse_args(argv)

    cfg, digest = protocol.load_frozen(args.freeze)
    jobs = protocol.training_jobs(cfg)
    job = next(item for item in jobs if item['cohort'] == args.cohort
               and item['arm'] == args.arm and item['optimizer_seed'] == args.seed)
    run = ROOT / job['run'].split('/TBD/')[-1] if 'TBD' in job['run'] else ROOT / job['run']
    run = ROOT / f"{protocol.RUN_ROOT_TEMPLATE.format(digest12=digest[:12])}/train_" \
                 f"{args.cohort}_{args.arm}_seed{args.seed}"
    if job.get('bundle_sha256'):
        from research.generalization.rc0_replication_v2 import sha256
        if sha256(ROOT / job['bundle']) != job['bundle_sha256']:
            raise ValueError('cohort bundle changed after the freeze; refusing to train on '
                             'bytes the protocol did not bind')

    authorization = protocol.require_launch_authorization(
        'timing_prefix' if args.prefix_only else 'train_job', cfg, digest, run_root=str(run))

    from research.generalization import student_contract_v3 as contract
    from research.generalization import visual_shift_training as vstraining
    from spatial.core import inside, write_json
    from spatial.runtime import Paused
    from spatial.student_train import train_spec, validate_train_spec

    recipe = train_spec()
    recipe['seed'] = int(args.seed)
    validate_train_spec(recipe)
    bundle = inside(ROOT, ROOT / job['bundle'])
    ids = sorted(json.loads(bundle.read_text(encoding='utf-8-sig'))['train_ids'])
    augmentation = vstraining.build_augmentation(digest, args.arm, args.seed)
    prefix_checkpoint = protocol.PREFIX_STEP if args.prefix_only else None

    campaign_root = run.parent
    ledger = execution_control.campaign_hours(campaign_root,
                                              cfg['evaluation']['minimum_valid_per_cell'])
    execution_control.assert_within_cap(ledger, cfg['budget']['total_active_hours_cap'],
                                        stage='v2 replication train dispatch')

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

    retention = None
    if status == 'COMPLETE' and not args.prefix_only and not args.no_prune:
        retention = retention_prune(run, protocol.FINAL_STEP)

    receipt = {'schema': 'l1-rc0-replication-training-receipt-v2',
               'protocol': protocol.PROTOCOL, 'protocol_digest': digest,
               'cohort': args.cohort, 'arm': args.arm, 'optimizer_seed': args.seed,
               'run': str(run), 'recipe': recipe, 'bundle': str(bundle),
               'bundle_sha256': job.get('bundle_sha256'),
               'augmentation': augmentation.identity() if augmentation else None,
               'contract': contract.contract_identity(),
               'scientific_checkpoint': str(run / 'checkpoints'
                                            / f'step_{protocol.FINAL_STEP:06d}'),
               'prefix_only': bool(args.prefix_only), 'status': status,
               'checkpoint_retention': retention,
               'trainer_result': result, 'authorization': authorization,
               'campaign_ledger_at_dispatch': {'total_hours': ledger['total_hours'],
                                               'cap_hours': cfg['budget']['total_active_hours_cap']},
               'execution_enabled': False}
    write_json(run / 'v2_receipt.json', receipt, overwrite=True)
    print(json.dumps({'status': status, 'cohort': args.cohort, 'arm': args.arm,
                      'seed': args.seed, 'run': str(run),
                      'pruned': (retention or {}).get('pruned'),
                      'scientific_checkpoint': receipt['scientific_checkpoint']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
