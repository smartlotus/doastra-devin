"""One L1_RC0_COHORT_REPLICATION_V2 evaluation cell (50 attempted resets) behind authorization.

The serving path is not reimplemented here: the RC0 module that was reviewed and used for the
historical run is loaded by file path, so the EE_REL reassembly cannot silently diverge between
the original protocol and this replication.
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
from research.generalization import rc0_replication_v2 as protocol  # noqa: E402


def rc0_eval_module():
    """Load the reviewed RC0 evaluator by path to reuse its serving reassembly verbatim."""
    spec = importlib.util.spec_from_file_location(
        'l1_rc0_eval_reused', ROOT / 'scripts' / 'l1_rc0_eval.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cell_jobs(cfg, cell, digest):
    from spatial.core import conditions, digest as sha
    from spatial.student_train import verify_checkpoint

    checkpoint = (ROOT / cell['checkpoint']).resolve()
    files = verify_checkpoint(checkpoint)['files']
    row = next(item for item in conditions() if item['id'] == cell['condition'])
    if cell['condition'] != 'home' and cell['condition'].startswith('joint_'):
        row = dict(row)
        row['kind'] = 'joint'
    jobs = []
    for offset in range(cell['count']):
        seed = cell['seed_base'] + offset
        job = {'variant': 'act_a0', 'condition': row, 'seed': seed, 'repeat': 0,
               'inference_seed': 1000000 + seed,
               'checkpoint_hash': files['model.safetensors'],
               'processor_hash': files['policy_preprocessor.json'],
               'postprocessor_hash': files['policy_postprocessor.json'],
               'protocol': protocol.PROTOCOL, 'protocol_digest': digest,
               'evaluator': 'l1-rc0-replication-single-v2', 'arm': cell['arm'],
               'cohort': cell['cohort'], 'optimizer_seed': cell['optimizer_seed'],
               'seed_pair': cell['seed_pair'], 'max_steps': cell['max_steps'],
               'serving': ('ee_relative_chunk_anchor' if cell['arm'] == 'EE_REL' else 'absolute'),
               'contract_version': cfg['training']['contract_version']}
        job['key'] = sha([protocol.PROTOCOL, digest, job['cohort'], job['arm'],
                          job['optimizer_seed'], job['condition']['id'], seed,
                          job['checkpoint_hash'], job['serving']])
        jobs.append(job)
    if len({job['key'] for job in jobs}) != cell['count']:
        raise ValueError('duplicate evaluation job identity inside a cell')
    return jobs


def run_cell(cfg, cell, run, digest, authorization):
    rc0 = rc0_eval_module()
    from spatial.backend import RealBackend
    from spatial.core import ROOT as SPATIAL_ROOT, inside, file_hash, write_json
    from spatial.runtime import Paused
    from spatial.student_train import verify_checkpoint
    from spatial.workflow import run_jobs, verify_records
    from spatial.core import digest as sha

    run = inside(SPATIAL_ROOT, Path(run))
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = inside(SPATIAL_ROOT, ROOT / cell['checkpoint'])
    receipt = verify_checkpoint(checkpoint)
    jobs = cell_jobs(cfg, cell, digest)
    jobs_hash = sha(jobs)
    cohort_data = next(c for c in cfg['data']['cohorts_bound'] if c['cohort'] == cell['cohort'])
    identity = {'protocol': protocol.PROTOCOL, 'protocol_digest': digest,
                'cell': cell['id'], 'cohort': cell['cohort'], 'arm': cell['arm'],
                'model_id': cell['model_id'], 'optimizer_seed': cell['optimizer_seed'],
                'seed_pair': cell['seed_pair'], 'condition': cell['condition'],
                'checkpoint': str(checkpoint), 'jobs_hash': jobs_hash,
                'seed_window': [cell['seed_base'], cell['seed_base'] + cell['count'] - 1],
                'max_steps': cell['max_steps'], 'augmentation': 'disabled during evaluation',
                'serving': ('ee_relative_chunk_anchor' if cell['arm'] == 'EE_REL' else 'absolute'),
                'bundle_abs_sha256': cohort_data['bundle_abs_sha256'],
                'ee_rel_bundle_sha256': (cohort_data['bundle_ee_rel_sha256']
                                         if cell['arm'] == 'EE_REL' else None),
                'contract_version': cfg['training']['contract_version'],
                'authorization_action': authorization['action']}
    manifest = run / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8-sig')) != identity:
            raise ValueError('v2 replication evaluation identity drift')
    else:
        write_json(manifest, identity)
    jobs_path = run / 'jobs.json'
    if jobs_path.exists():
        if json.loads(jobs_path.read_text(encoding='utf-8-sig')) != jobs:
            raise ValueError('v2 replication evaluation jobs drift')
    else:
        write_json(jobs_path, jobs)

    minimum_valid = cfg['evaluation']['minimum_valid_per_cell']
    skip, reasons = execution_control.gate_is_complete(run, cell, jobs_hash, minimum_valid)
    if skip:
        return json.loads((run / 'gate.json').read_text(encoding='utf-8-sig'))
    cap = float(cfg['budget']['total_active_hours_cap'])
    ledger = execution_control.campaign_hours(run.parent, minimum_valid)
    headroom = execution_control.assert_within_cap(ledger, cap, stage='v2 cell dispatch')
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
        if cell['arm'] == 'EE_REL':
            rc0.reassemble_ee_rel_serving(
                backend, inside(SPATIAL_ROOT, ROOT / cohort_data['bundle_ee_rel']))
        start = time.monotonic()

        def emit(job, rows):
            seconds = prior + time.monotonic() - start
            write_json(run / 'elapsed.json', {'seconds': seconds}, overwrite=True)
            write_json(run / 'heartbeat.json',
                       {'status': 'RUNNING', 'completed': len(rows), 'expected': len(jobs),
                        'seconds': seconds, 'cell': cell['id'], 'arm': cell['arm'],
                        'cohort': cell['cohort'], 'condition': cell['condition']}, overwrite=True)
            print(f'l1-rc0-replication-v2 {cell["id"]}: {len(rows)}/{len(jobs)}', flush=True)

        try:
            rows = run_jobs(run, jobs, backend, cell['max_steps'],
                            cap * 3600 - ledger['total_seconds'], root=SPATIAL_ROOT,
                            progress=emit)
            gate = verify_records(run, jobs)
            valid = [row for row in rows if row['valid']]
            gate.update({'cell': cell['id'], 'model_id': cell['model_id'],
                         'cohort': cell['cohort'], 'arm': cell['arm'],
                         'optimizer_seed': cell['optimizer_seed'],
                         'seed_pair': cell['seed_pair'], 'condition': cell['condition'],
                         'checkpoint': str(checkpoint), 'jobs_hash': jobs_hash,
                         'protocol': protocol.PROTOCOL, 'protocol_digest': digest,
                         'evaluator': 'l1-rc0-replication-single-v2',
                         'contract_version': cfg['training']['contract_version'],
                         'max_steps': cell['max_steps'], 'batch_size': 1,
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', required=True)
    parser.add_argument('--cohort', required=True, choices=list(protocol.COHORTS))
    parser.add_argument('--arm', required=True, choices=list(protocol.ARMS))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--condition', required=True, choices=list(protocol.CONDITIONS))
    args = parser.parse_args(argv)

    cfg, digest = protocol.load_frozen(args.freeze)
    cell = next(item for item in protocol.evaluation_cells(cfg, digest[:12])
                if item['cohort'] == args.cohort and item['arm'] == args.arm
                and item['optimizer_seed'] == args.seed and item['condition'] == args.condition)
    run = ROOT / cell['run']
    authorization = protocol.require_launch_authorization('eval_cell', cfg, digest,
                                                          run_root=str(run))
    gate = run_cell(cfg, cell, run, digest, authorization)
    print(json.dumps({'cell': cell['id'], 'verdict': gate['verdict'],
                      'valid': gate.get('valid'), 'successes': gate.get('successes')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
