"""One pilot evaluation cell, on the existing evaluator. Starts only behind the launch gate."""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import visual_shift_pilot as pilot  # noqa: E402
from research.generalization.contracts import digest  # noqa: E402


def conditions_by_id():
    from spatial.core import ROOT as SPATIAL_ROOT, conditions
    return {row['id']: row for row in conditions()}


def cell_jobs(cfg, cell):
    """100 reset jobs with the pilot's frozen identity: protocol, arm, seed pair, checkpoint."""
    from spatial.core import variants
    from spatial.student_train import verify_checkpoint
    checkpoint = (ROOT / cell['checkpoint']).resolve()
    receipt = verify_checkpoint(checkpoint)
    cp_hash = receipt['files']['model.safetensors']
    mode = 'act_a0'
    jobs = []
    for offset in range(cell['count']):
        seed = cell['seed_base'] + offset
        job = {'variant': mode, 'condition': conditions_by_id()[cell['condition']],
               'seed': seed, 'repeat': 0, 'inference_seed': 1000000 + seed,
               'checkpoint_hash': cp_hash, 'processor_hash': receipt['files']['policy_preprocessor.json'],
               'postprocessor_hash': receipt['files']['policy_postprocessor.json'],
               'protocol': 'l1-visual-shift-pilot-v1', 'evaluator': 'l1-visual-shift-single-v1',
               'arm': cell['arm'], 'optimizer_seed': cell['optimizer_seed'],
               'seed_pair': cell['seed_pair'], 'max_steps': cell['max_steps']}
        job['key'] = digest(['l1-visual-shift-pilot-v1', job['protocol'], job['arm'],
                             job['optimizer_seed'], job['condition']['id'], seed, cp_hash])
        jobs.append(job)
    if len({job['key'] for job in jobs}) != cell['count']:
        raise ValueError('duplicate evaluation job identity inside a cell')
    return jobs


def run_cell(cfg, cell, run_path):
    from spatial.backend import RealBackend
    from spatial.core import ROOT as SPATIAL_ROOT, inside, write_json, file_hash
    from spatial.runtime import Paused
    from spatial.student_train import verify_checkpoint
    from spatial.workflow import run_jobs, verify_records
    pilot.require_launch_authorization(f'evaluating cell {cell["id"]}')
    run = inside(SPATIAL_ROOT, run_path)
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = inside(SPATIAL_ROOT, ROOT / cell['checkpoint'])
    receipt = verify_checkpoint(checkpoint)
    jobs = cell_jobs(cfg, cell)
    identity = {'protocol': 'l1-visual-shift-pilot-v1', 'cell': cell['id'], 'arm': cell['arm'],
                'model_id': cell['model_id'], 'optimizer_seed': cell['optimizer_seed'],
                'seed_pair': cell['seed_pair'], 'condition': cell['condition'],
                'checkpoint': str(checkpoint), 'jobs_hash': digest(jobs),
                'seed_window': [cell['seed_base'], cell['seed_base'] + cell['count'] - 1],
                'max_steps': cell['max_steps'], 'augmentation': 'disabled during evaluation',
                'protocol_digest': pilot.protocol_digest(cfg)}
    manifest = run / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8-sig')) != identity:
            raise ValueError('Evaluation identity drift')
    else:
        write_json(manifest, identity)
    jobs_path = run / 'jobs.json'
    if jobs_path.exists():
        if json.loads(jobs_path.read_text(encoding='utf-8-sig')) != jobs:
            raise ValueError('Evaluation jobs drift')
    else:
        write_json(jobs_path, jobs)
    if (run / 'gate.json').exists():
        return json.loads((run / 'gate.json').read_text(encoding='utf-8-sig'))
    hours = float(cfg['budget']['total_active_hours_cap'])
    prior = json.loads((run / 'elapsed.json').read_text(encoding='utf-8-sig'))['seconds'] \
        if (run / 'elapsed.json').exists() else 0.
    if prior >= hours * 3600:
        raise Paused('Evaluation budget exhausted')
    backend = RealBackend('cuda')
    backend.paths['act'] = checkpoint
    backend.expected = {str(checkpoint / name): {'sha256': h}
                        for name, h in receipt['files'].items()}
    backend.expected[str(checkpoint / 'checkpoint.json')] = {'sha256': file_hash(
        checkpoint / 'checkpoint.json')}
    start = time.monotonic()

    def emit(job, rows):
        seconds = prior + time.monotonic() - start
        write_json(run / 'elapsed.json', {'seconds': seconds}, overwrite=True)
        write_json(run / 'heartbeat.json',
                  {'status': 'RUNNING', 'completed': len(rows), 'expected': len(jobs),
                   'seconds': seconds, 'arm': cell['arm'], 'condition': cell['condition'],
                   'seed_pair': cell['seed_pair'], 'cell': cell['id']}, overwrite=True)
        print(f'l1-visual-shift-eval {cell["id"]}: {len(rows)}/{len(jobs)} '
              f'{cell["arm"]} {cell["condition"]}', flush=True)

    try:
        rows = run_jobs(run, jobs, backend, cell['max_steps'], hours * 3600 - prior, root=SPATIAL_ROOT,
                        progress=emit)
        gate = verify_records(run, jobs)
        valid = [r for r in rows if r['valid']]
        successes = sum(1 for r in valid if r['success'])
        excluded = [r['seed'] for r in rows if r['initial_success']]
        gate.update({'cell': cell['id'], 'model_id': cell['model_id'],
                     'arm': cell['arm'], 'optimizer_seed': cell['optimizer_seed'],
                     'seed_pair': cell['seed_pair'], 'condition': cell['condition'],
                     'checkpoint': str(checkpoint), 'jobs_hash': digest(jobs),
                     'protocol': 'l1-visual-shift-pilot-v1', 'evaluator': 'l1-visual-shift-single-v1',
                     'max_steps': cell['max_steps'], 'batch_size': 1,
                     'excluded_reset_seeds': excluded,
                     'valid': len(valid), 'successes': successes,
                     'uses_augmentation': False,
                     'invalid_count': sum(1 for r in rows if not r['valid'])})
        write_json(run / 'gate.json', gate, overwrite=True)
        write_json(run / 'heartbeat.json', {'status': 'COMPLETE', 'completed': len(jobs),
                                            'expected': len(jobs), 'cell': cell['id'],
                                            'seconds': prior + time.monotonic() - start}, overwrite=True)
        return gate
    finally:
        backend.close()
        write_json(run / 'elapsed.json',
                  {'seconds': prior + time.monotonic() - start}, overwrite=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/generalization/l1_visual_shift_v1.json')
    parser.add_argument('--arm', required=True, choices=['C', 'T'])
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--condition', required=True)
    parser.add_argument('--run')
    args = parser.parse_args(argv)
    cfg = pilot.load_config(ROOT / args.config)
    cells = pilot.evaluation_cells(cfg)
    cell = next(c for c in cells if c['arm'] == args.arm and c['optimizer_seed'] == args.seed
                and c['condition'] == args.condition)
    run = args.run or str(ROOT / cell['run'])
    gate = run_cell(cfg, cell, run)
    print(json.dumps({'cell': cell['id'], 'verdict': gate['verdict'], 'valid': gate.get('valid'),
                      'successes': gate.get('successes')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
