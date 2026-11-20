"""One corrected v3 evaluation cell.

Reuses the proven rollout machinery (`spatial.backend.RealBackend` plus `spatial.workflow`), which
already applies the pre-processor and the post-processor and is therefore numerically consistent with
the repaired trainer.  What is v3-specific is the identity binding: cells, jobs and gates carry the v3
protocol digest, and the launch requires an authorization record that names this digest, this action
and this hour cap.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _key, _value in {'HF_HOME': '.runtime/cache/hf', 'HF_HUB_CACHE': '.runtime/cache/hf/hub',
                     'TORCH_HOME': '.runtime/cache/torch', 'XDG_CACHE_HOME': '.runtime/cache',
                     'TEMP': '.runtime/tmp', 'TMP': '.runtime/tmp', 'TMPDIR': '.runtime/tmp',
                     'CUDA_CACHE_PATH': '.runtime/cuda', 'HF_HUB_OFFLINE': '1',
                     'HF_DATASETS_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                     'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1',
                     'PYTHONUTF8': '1'}.items():
    os.environ[_key] = _value if _value in ('1', ':4096:8') else str(ROOT / _value)

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import execution_control  # noqa: E402
from research.generalization import visual_shift_v3 as v3  # noqa: E402

AUTH_MARKER = ROOT / 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V3.json'


def cell_jobs(cfg, cell, digest):
    """100 reset jobs under the v3 identity, with the checkpoint's processor fingerprints."""
    from spatial.core import variants
    from spatial.student_train import verify_checkpoint
    checkpoint = (ROOT / cell['checkpoint']).resolve()
    receipt = verify_checkpoint(checkpoint)
    files = receipt['files']
    jobs = []
    for offset in range(cell['count']):
        seed = cell['seed_base'] + offset
        job = {'variant': 'act_a0', 'condition': _condition(cfg, cell['condition']),
               'seed': seed, 'repeat': 0, 'inference_seed': 1000000 + seed,
               'checkpoint_hash': files['model.safetensors'],
               'processor_hash': files['policy_preprocessor.json'],
               'postprocessor_hash': files['policy_postprocessor.json'],
               'protocol': v3.PROTOCOL, 'protocol_digest': digest,
               'evaluator': 'l1-visual-shift-v3-single-v1', 'arm': cell['arm'],
               'optimizer_seed': cell['optimizer_seed'], 'seed_pair': cell['seed_pair'],
               'max_steps': cell['max_steps'],
               'contract_version': cfg['training']['contract_version']}
        from spatial.core import digest as sha
        job['key'] = sha([v3.PROTOCOL, digest, job['arm'], job['optimizer_seed'],
                          job['condition']['id'], seed, job['checkpoint_hash']])
        jobs.append(job)
    if len({job['key'] for job in jobs}) != cell['count']:
        raise ValueError('duplicate evaluation job identity inside a cell')
    return jobs


def _condition(cfg, identifier):
    from spatial.core import conditions
    row = next(item for item in conditions() if item['id'] == identifier)
    if identifier != 'home' and identifier.startswith('joint_'):
        row = dict(row)
        row['kind'] = 'joint'
    return row


def run_cell(cfg, cell, run_path, digest, authorization):
    from spatial.backend import RealBackend
    from spatial.core import ROOT as SPATIAL_ROOT, inside, file_hash, write_json
    from spatial.runtime import Paused
    from spatial.student_train import verify_checkpoint
    from spatial.workflow import run_jobs, verify_records
    run = inside(SPATIAL_ROOT, Path(run_path))
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = inside(SPATIAL_ROOT, ROOT / cell['checkpoint'])
    receipt = verify_checkpoint(checkpoint)
    jobs = cell_jobs(cfg, cell, digest)
    from spatial.core import digest as sha
    jobs_hash = sha(jobs)
    identity = {'protocol': v3.PROTOCOL, 'protocol_digest': digest, 'cell': cell['id'],
                'arm': cell['arm'], 'model_id': cell['model_id'],
                'optimizer_seed': cell['optimizer_seed'], 'seed_pair': cell['seed_pair'],
                'condition': cell['condition'], 'checkpoint': str(checkpoint),
                'jobs_hash': jobs_hash,
                'seed_window': [cell['seed_base'], cell['seed_base'] + cell['count'] - 1],
                'max_steps': cell['max_steps'], 'augmentation': 'disabled during evaluation',
                'contract_version': cfg['training']['contract_version'],
                'authorization_action': authorization['action']}
    manifest = run / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8-sig')) != identity:
            raise ValueError('v3 evaluation identity drift')
    else:
        write_json(manifest, identity)
    jobs_path = run / 'jobs.json'
    if jobs_path.exists():
        if json.loads(jobs_path.read_text(encoding='utf-8-sig')) != jobs:
            raise ValueError('v3 evaluation jobs drift')
    else:
        write_json(jobs_path, jobs)
    minimum_valid = cfg['evaluation']['minimum_valid_per_cell']
    skip, reasons = execution_control.gate_is_complete(run, cell, jobs_hash, minimum_valid)
    if skip:
        return json.loads((run / 'gate.json').read_text(encoding='utf-8-sig'))
    cap = float(cfg['budget']['total_active_hours_cap'])
    ledger = execution_control.campaign_hours(run.parent, minimum_valid)
    headroom = execution_control.assert_within_cap(ledger, cap, stage='v3 cell dispatch')
    prior = (json.loads((run / 'elapsed.json').read_text(encoding='utf-8-sig'))['seconds']
             if (run / 'elapsed.json').exists() else 0.)
    if prior >= headroom['remaining_hours'] * 3600:
        raise Paused('the campaign ledger has no room left for this cell')
    backend = RealBackend('cuda')
    backend.paths['act'] = checkpoint
    backend.expected = {str(checkpoint / name): {'sha256': hash_value}
                        for name, hash_value in receipt['files'].items()}
    backend.expected[str(checkpoint / 'checkpoint.json')] = {
        'sha256': file_hash(checkpoint / 'checkpoint.json')}
    start = time.monotonic()

    def emit(job, rows):
        seconds = prior + time.monotonic() - start
        write_json(run / 'elapsed.json', {'seconds': seconds}, overwrite=True)
        write_json(run / 'heartbeat.json', {'status': 'RUNNING', 'completed': len(rows),
                                            'expected': len(jobs), 'seconds': seconds,
                                            'cell': cell['id'], 'arm': cell['arm'],
                                            'condition': cell['condition']}, overwrite=True)
        print(f'l1-visual-shift-v3-eval {cell["id"]}: {len(rows)}/{len(jobs)}', flush=True)

    try:
        rows = run_jobs(run, jobs, backend, cell['max_steps'],
                        cap * 3600 - ledger['total_seconds'], root=SPATIAL_ROOT, progress=emit)
        gate = verify_records(run, jobs)
        valid = [row for row in rows if row['valid']]
        gate.update({'cell': cell['id'], 'model_id': cell['model_id'], 'arm': cell['arm'],
                     'optimizer_seed': cell['optimizer_seed'], 'seed_pair': cell['seed_pair'],
                     'condition': cell['condition'], 'checkpoint': str(checkpoint),
                     'jobs_hash': jobs_hash, 'protocol': v3.PROTOCOL,
                     'protocol_digest': digest,
                     'evaluator': 'l1-visual-shift-v3-single-v1',
                     'contract_version': cfg['training']['contract_version'],
                     'max_steps': cell['max_steps'], 'batch_size': 1,
                     'excluded_reset_seeds': [row['seed'] for row in rows if row['initial_success']],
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
        backend.close()
        write_json(run / 'elapsed.json', {'seconds': prior + time.monotonic() - start},
                   overwrite=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'configs/generalization'
                                                '/l1_visual_shift_v3.json'))
    parser.add_argument('--arm', required=True, choices=['C', 'T'])
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--condition', required=True, choices=list(v3.CONDITIONS))
    parser.add_argument('--run')
    args = parser.parse_args(argv)
    cfg = v3.load_config(args.config)
    digest = v3.protocol_digest(cfg)
    cell = next(item for item in v3.evaluation_cells(cfg, digest12=digest[:12])
                if item['arm'] == args.arm and item['optimizer_seed'] == args.seed
                and item['condition'] == args.condition)
    run = Path(args.run) if args.run else ROOT / cell['run']
    authorization = execution_control.require_authorized(
        AUTH_MARKER, 'eval_cell', digest, cfg['budget']['total_active_hours_cap'], run_root=str(run))
    gate = run_cell(cfg, cell, run, digest, authorization)
    print(json.dumps({'cell': cell['id'], 'verdict': gate['verdict'], 'valid': gate.get('valid'),
                      'successes': gate.get('successes')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
