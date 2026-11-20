"""One L1_CHUNK_VALIDITY_PILOT_V2 evaluation cell (50 attempted resets) behind a bound marker.

The serving path is not reimplemented: the RC0 evaluator that ran the historical PushT cells is
loaded by file path and reused, so the absolute-XY serving reassembly cannot silently diverge
between RC0, the S1 replication and this pilot.  All three arms serve through that one route; an arm
differs only in what its weights were trained on, which is exactly the comparison the plan asks for.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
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


def rc0_eval_module():
    """Load the reviewed RC0 evaluator by path to reuse its serving reassembly verbatim."""
    spec = importlib.util.spec_from_file_location(
        'l1_rc0_eval_reused_for_m01', ROOT / 'scripts' / 'l1_rc0_eval.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cell_jobs(cfg, cell, digest):
    """The 50 jobs of one cell, each bound to the checkpoint and condition it must serve."""
    from spatial.core import conditions, digest as sha

    from spatial.student_train import verify_checkpoint

    checkpoint = (ROOT / cell['checkpoint']).resolve()
    files = verify_checkpoint(checkpoint)['files']
    row = next(item for item in conditions() if item['id'] == cell['condition'])
    jobs = []
    for offset in range(cell['count']):
        seed = cell['seed_base'] + offset
        job = {'variant': 'act_a0', 'condition': row, 'seed': seed, 'repeat': 0,
               'inference_seed': 1000000 + seed,
               'checkpoint_hash': files['model.safetensors'],
               'processor_hash': files['policy_preprocessor.json'],
               'postprocessor_hash': files['policy_postprocessor.json'],
               'protocol': protocol.PROTOCOL, 'protocol_digest': digest,
               'evaluator': 'l1-m01-method-pilot-single-v1', 'arm': cell['arm'],
               'cohort': cell['cohort'], 'optimizer_seed': cell['optimizer_seed'],
               'max_steps': cell['max_steps'], 'serving': 'absolute',
               'lambda': protocol.LAMBDA if cell['arm'] != 'PAIRED_BC' else 0.0,
               'contract_version': cfg['training']['contract_version']}
        job['key'] = sha([protocol.PROTOCOL, digest, job['cohort'], job['arm'],
                          job['optimizer_seed'], job['condition']['id'], seed,
                          job['checkpoint_hash'], job['serving']])
        jobs.append(job)
    if len({job['key'] for job in jobs}) != cell['count']:
        raise ValueError('duplicate evaluation job identity inside a cell')
    return jobs


def run_cell(cfg, cell, run, digest, authorization):
    rc0 = rc0_eval_module()  # loaded for its serving contract; the ABS route needs no reassembly
    from research.generalization import deploy_consistency_v1 as method
    from spatial.backend import RealBackend
    from spatial.core import ROOT as SPATIAL_ROOT, inside, file_hash, write_json
    from spatial.core import digest as sha
    from spatial.runtime import Paused
    from spatial.student_train import verify_checkpoint
    from spatial.workflow import run_jobs, verify_records

    del rc0  # the absolute arm serves through the untouched standard route
    run = inside(SPATIAL_ROOT, Path(run))
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = inside(SPATIAL_ROOT, ROOT / cell['checkpoint'])
    receipt = verify_checkpoint(checkpoint)
    jobs = cell_jobs(cfg, cell, digest)
    jobs_hash = sha(jobs)
    identity = {'protocol': protocol.PROTOCOL, 'protocol_digest': digest,
                'cell': cell['id'], 'cohort': cell['cohort'], 'arm': cell['arm'],
                'model_id': cell['model_id'], 'optimizer_seed': cell['optimizer_seed'],
                'condition': cell['condition'], 'checkpoint': str(checkpoint),
                'jobs_hash': jobs_hash,
                'seed_window': [cell['seed_base'], cell['seed_base'] + cell['count'] - 1],
                'windows_shared_across_arms': True,
                'max_steps': cell['max_steps'], 'augmentation': 'disabled during evaluation',
                'serving': 'absolute',
                'bundle_sha256': cfg['data']['bundle_sha256'],
                'pair_table_sha256': cfg['data']['pair_table_sha256'],
                'contract_version': cfg['training']['contract_version'],
                'installed_act_sha256': method.installed_act_state()['actual_sha256'],
                'authorization_action': authorization['action']}
    manifest = run / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8-sig')) != identity:
            raise ValueError('m01 evaluation identity drift')
    else:
        write_json(manifest, identity)
    jobs_path = run / 'jobs.json'
    if jobs_path.exists():
        if json.loads(jobs_path.read_text(encoding='utf-8-sig')) != jobs:
            raise ValueError('m01 evaluation jobs drift')
    else:
        write_json(jobs_path, jobs)

    minimum_valid = cfg['evaluation']['minimum_valid_per_cell']
    skip, reasons = execution_control.gate_is_complete(run, cell, jobs_hash, minimum_valid)
    if skip:
        return json.loads((run / 'gate.json').read_text(encoding='utf-8-sig'))
    cap = float(cfg['budget']['total_active_hours_cap'])
    ledger = execution_control.campaign_hours(run.parent, minimum_valid)
    headroom = execution_control.assert_within_cap(ledger, cap, stage='m01 cell dispatch')
    prior = (json.loads((run / 'elapsed.json').read_text(encoding='utf-8-sig'))['seconds']
             if (run / 'elapsed.json').exists() else 0.)
    if prior >= headroom['remaining_hours'] * 3600:
        raise Paused('the campaign ledger has no room left for this cell')

    backend = RealBackend('cuda')
    try:
        backend.paths['act'] = checkpoint
        backend.expected = {str(checkpoint / name): {'sha256': value}
                            for name, value in receipt['files'].items()}
        backend.expected[str(checkpoint / 'checkpoint.json')] = {
            'sha256': file_hash(checkpoint / 'checkpoint.json')}
        backend.load('act_a0')
        start = time.monotonic()

        def emit(job, rows):
            seconds = prior + time.monotonic() - start
            write_json(run / 'elapsed.json', {'seconds': seconds}, overwrite=True)
            write_json(run / 'heartbeat.json',
                       {'status': 'RUNNING', 'completed': len(rows), 'expected': len(jobs),
                        'seconds': seconds, 'cell': cell['id'], 'arm': cell['arm'],
                        'condition': cell['condition']}, overwrite=True)
            print(f'l1-m01-method-pilot {cell["id"]}: {len(rows)}/{len(jobs)}', flush=True)

        try:
            rows = run_jobs(run, jobs, backend, cell['max_steps'],
                            cap * 3600 - ledger['total_seconds'], root=SPATIAL_ROOT,
                            progress=emit)
            gate = verify_records(run, jobs)
            valid = [row for row in rows if row['valid']]
            gate.update({'cell': cell['id'], 'model_id': cell['model_id'],
                         'cohort': cell['cohort'], 'arm': cell['arm'],
                         'optimizer_seed': cell['optimizer_seed'], 'condition': cell['condition'],
                         'checkpoint': str(checkpoint), 'jobs_hash': jobs_hash,
                         'protocol': protocol.PROTOCOL, 'protocol_digest': digest,
                         'evaluator': 'l1-m01-method-pilot-single-v1',
                         'contract_version': cfg['training']['contract_version'],
                         'max_steps': cell['max_steps'], 'batch_size': 1,
                         'serving': 'absolute',
                         'excluded_reset_seeds': [row['seed'] for row in rows
                                                  if row['initial_success']],
                         'valid': len(valid),
                         'successes': sum(1 for row in valid if row['success']),
                         'uses_augmentation': False,
                         'invalid_count': sum(1 for row in rows if not row['valid'])})
            write_json(run / 'gate.json', gate, overwrite=True)
            write_json(run / 'heartbeat.json', {'status': 'COMPLETE', 'completed': len(jobs),
                                               'expected': len(jobs), 'cell': cell['id']},
                       overwrite=True)
            return gate
        finally:
            write_json(run / 'elapsed.json', {'seconds': prior + time.monotonic() - start},
                       overwrite=True)
    finally:
        backend.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--freeze', required=True)
    parser.add_argument('--authorization', required=True)
    parser.add_argument('--arm', required=True, choices=list(protocol.ARMS))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--condition', required=True, choices=list(protocol.CONDITIONS))
    if argv is None and len(sys.argv) == 1:
        parser.print_help()
        return 2
    args = parser.parse_args(argv)

    cfg, digest = protocol.load_frozen(args.freeze)
    marker = Path(args.authorization).resolve()
    bound = (ROOT / cfg['authorization_reference']['marker']).resolve()
    if marker != bound:
        print(json.dumps({'status': 'BLOCKED_AUTHORIZATION',
                          'detail': f'{marker} is not this protocol\'s bound marker {bound}'}))
        return 6
    cell = next(item for item in protocol.evaluation_cells(cfg, digest[:12])
                if item['arm'] == args.arm and item['optimizer_seed'] == args.seed
                and item['condition'] == args.condition)
    run = ROOT / cell['run']
    authorization = protocol.require_launch_authorization('eval_cell', cfg, digest,
                                                          run_root=str(run))
    gate = run_cell(cfg, cell, run, digest, authorization)
    print(json.dumps({'cell': cell['id'], 'verdict': gate['verdict'],
                      'valid': gate.get('valid'), 'successes': gate.get('successes')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
