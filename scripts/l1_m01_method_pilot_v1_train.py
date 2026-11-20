"""One L1_CHUNK_VALIDITY_PILOT_V2 training job (S3/M01).  Dispatches only behind a bound marker.

Runs strictly from the frozen FREEZE.json bytes, never from a recomputed config, so what launches is
what was frozen.  The arm selects the pairing weights and the lambda; the cohort selects the bound
paired bundle; everything else is the registered V3 student contract and recipe.

No frozen module is edited.  The regulariser enters through ``build_model``, the same injectable slot
``scripts/l1_rc0_train.py:build_model_ee_rel`` uses, plus an instance-level ``forward`` binding inside
``research/generalization/deploy_consistency_v1.py``.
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
from research.generalization import m01_method_pilot_v1 as protocol  # noqa: E402


def build_model_abs(stats, c):
    """The registered absolute-XY PushT student: the bound representation for this pilot."""
    from spatial.student_train import make_student
    return make_student(stats, c)


def retention_prune(run, final_step):
    """Drop a finished student's intermediate checkpoints, never its final one.

    Mirrors ``scripts/l1_rc0_replication_v2_train.py:retention_prune``: the final checkpoint is
    verified before anything is deleted, every decision is appended to a ledger, and only a run
    created by this protocol is ever passed in, so historical run roots cannot be reached.
    """
    import shutil

    from spatial.core import write_json  # noqa: F401  (kept for parity with the S1 driver)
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
                     'final_checkpoint': final.name,
                     'final_checkpoint_verified': True,
                     'final_receipt_files': sorted(receipt.get('files', {}).keys())[:3]})
        shutil.rmtree(target)
    with ledger_path.open('a', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
    return {'pruned': [r['removed'] for r in rows], 'pruned_bytes': sum(r['bytes'] for r in rows),
            'kept': final.name, 'ledger': str(ledger_path.relative_to(ROOT)).replace('\\', '/')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--freeze', required=True, help='path to the campaign FREEZE.json')
    parser.add_argument('--authorization', required=True,
                        help='path to the structured launch marker for THIS protocol')
    parser.add_argument('--arm', required=True, choices=list(protocol.ARMS))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--prefix-only', action='store_true',
                        help='charged timing prefix: 100 updates inside its own 5000 schedule; '
                             'this is also the intended extra-forward cost probe')
    parser.add_argument('--no-prune', action='store_true', help='keep intermediates (development)')
    if argv is None and len(sys.argv) == 1:
        parser.print_help()
        return 2
    args = parser.parse_args(argv)

    cfg, digest = protocol.load_frozen(args.freeze)
    marker = Path(args.authorization).resolve()
    bound = (ROOT / cfg['authorization_reference']['marker']).resolve()
    if marker != bound:
        print(json.dumps({'status': 'BLOCKED_AUTHORIZATION',
                          'detail': f'{marker} is not this protocol\'s bound marker {bound}; no '
                                    'stage may be dispatched on another stage\'s authorization'}))
        return 6
    job = next(item for item in protocol.training_jobs(cfg)
               if item['arm'] == args.arm and item['optimizer_seed'] == args.seed)
    run = ROOT / job['run']
    if not str(run).startswith(str(protocol.canonical_run_root(digest))):
        raise ValueError('job run escaped the authorized campaign root')

    authorization = protocol.require_launch_authorization(
        'timing_prefix' if args.prefix_only else 'train_job', cfg, digest, run_root=str(run))

    from research.generalization import deploy_consistency_v1 as method
    from research.generalization import student_contract_v3 as contract
    from research.generalization import visual_shift_training as vstraining
    from spatial.core import inside, read_json, write_json
    from spatial.runtime import Paused
    from spatial.student_train import train_spec, validate_train_spec

    bundle_path = inside(ROOT, ROOT / job['bundle'])
    if str(bundle_path).startswith('UNBOUND'):
        raise ValueError('the paired cohort bundle is unbound; nothing may be trained')
    if protocol.sha256(bundle_path) != job['bundle_sha256']:
        raise ValueError('cohort bundle changed after the freeze; refusing to train on bytes the '
                         'protocol did not bind')
    table_path = inside(ROOT, ROOT / cfg['data']['pair_table_path'])
    pair_table = method.load_pair_table(table_path)
    material = cfg.get('_bound_pair_material')
    tau_record = cfg.get('_bound_tau')
    if material is None or tau_record is None:
        raise ValueError('the freeze carries no bound pair material; refusing to train')
    if material['verdict'] != 'SUFFICIENT':
        print(json.dumps({'verdict': protocol.METHOD_NOT_ADMITTED,
                          'detail': material['failures']}, indent=2))
        return 6

    recipe = train_spec()
    recipe['seed'] = int(args.seed)
    validate_train_spec(recipe)
    bundle_json = read_json(bundle_path)
    ids = sorted(bundle_json['train_ids'])
    augmentation = vstraining.build_augmentation(digest, args.arm, args.seed)
    scale = method.make_scale_from_bundle(bundle_json)
    prefix_checkpoint = protocol.PREFIX_STEP if args.prefix_only else None

    campaign_root = run.parent
    ledger = execution_control.campaign_hours(campaign_root,
                                             cfg['evaluation']['minimum_valid_per_cell'])
    execution_control.assert_within_cap(ledger, cfg['budget']['total_active_hours_cap'],
                                        stage='m01 train dispatch')

    build_model = method.make_deploy_consistency_student(
        arm=args.arm, bundle_path=bundle_path, ids=ids, pair_table=pair_table, material=material,
        tau=tau_record['tau_m'], scale=scale,
        action_representation=cfg['method']['action_representation'],
        device='cuda', student_builder=build_model_abs)

    try:
        result = contract.train(run=run, bundle=str(bundle_path), ids=ids, c=recipe,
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

    receipt = {'schema': 'l1-m01-training-receipt-v1', 'protocol': protocol.PROTOCOL,
               'protocol_digest': digest, 'arm': args.arm, 'optimizer_seed': args.seed,
               'run': str(run), 'recipe': recipe, 'bundle': str(bundle_path),
               'bundle_sha256': job['bundle_sha256'],
               'pair_table': str(table_path),
               'pair_table_sha256': protocol.sha256(table_path),
               'augmentation': augmentation.identity() if augmentation else None,
               'contract': contract.contract_identity(),
               'method_identity': method.consistency_identity(
                   arm=args.arm, cohort_id=cfg['cohort'],
                   schedule=method.schedule_digest(
                       frames_by_row=[bundle_json['catalog'][i]['frames'] for i in ids],
                       stream_seed=args.seed, updates=recipe['updates'],
                       accumulate=recipe['accumulate'], microbatch=recipe['microbatch']),
                   material=material, pair_table=pair_table, scale=scale,
                   tau=tau_record['tau_m'], installed=method.installed_act_state(),
                   pair_table_sha256=protocol.sha256(table_path),
                   action_representation=cfg['method']['action_representation'],
                   seed_audit=protocol.overlap_report()),
               'extra_forward_cost_note': ('measured as the difference between this arm and the '
                                           'PAIRED_BC prefix at the same seed and step count; never '
                                           'asserted from a plan'),
               'scientific_checkpoint': str(run / 'checkpoints'
                                            / f'step_{protocol.FINAL_STEP:06d}'),
               'prefix_only': bool(args.prefix_only), 'status': status,
               'checkpoint_retention': retention,
               'trainer_result': result, 'authorization': authorization,
               'campaign_ledger_at_dispatch': {'total_hours': ledger['total_hours'],
                                               'cap_hours': cfg['budget']['total_active_hours_cap']},
               'execution_enabled': False}
    write_json(run / 'm01_receipt.json', receipt, overwrite=True)
    print(json.dumps({'status': status, 'arm': args.arm, 'seed': args.seed, 'run': str(run),
                      'pruned': (retention or {}).get('pruned'),
                      'scientific_checkpoint': receipt['scientific_checkpoint']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
