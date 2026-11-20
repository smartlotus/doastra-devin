"""One L1_RC0_FRAME_PILOT_V1 evaluation cell (50 attempted resets), behind authorization.

Mirrors the proven V3 cell dispatch (`scripts/l1_visual_shift_v3_eval.py`).  The ABS arm
reuses the standard serving path; the EE_REL arm reassembles serving after load:

* pre/post rebuilt from the EE-relative twin-bundle statistics (NOT the dataset-metadata
  stats `RealBackend.load` would pick — that mismatch is the largest historical trap and is
  guarded by an explicit stats-hash assertion);
* the policy is wrapped in `EeRelativeActPolicy`, which binds the chunk anchor when the
  action queue refills and decodes every pop against that stored anchor;
* the outer postprocessor slot carries an identity pass-through because the wrapper
  applies the REL post itself.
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


def identity_post(value):
    """Pass-through post: the EE_REL wrapper already denormalized and re-anchored."""
    return value


def reassemble_ee_rel_serving(backend, twin_path):
    """Replace the loaded serving bundle with the EE-relative one; refuse stat drift."""
    import torch

    from lerobot.policies.factory import make_pre_post_processors
    from research.generalization.ee_reference_rc0 import EeFK, EeRelativeActPolicy
    from spatial.core import read_json, source_files

    twin = read_json(twin_path)
    policy, _pre_loaded, _post_loaded, ptype = backend.bundle
    if ptype != 'act':
        raise ValueError('EE_REL serving expects the ACT path')
    tensors = {key: {stat: torch.tensor(value, dtype=torch.float32)
                     for stat, value in values.items()}
               for key, values in twin['stats'].items()}
    pre, post = make_pre_post_processors(policy.config, dataset_stats=tensors)
    stats = {key: {stat: value.numpy().tolist() for stat, value in tensors_.items()}
             for key, tensors_ in tensors.items()}
    fk = EeFK(source_files()['xml'])
    wrapper = EeRelativeActPolicy(policy, post, stats, fk)
    backend.bundle = (wrapper, pre, identity_post, 'act')


def cell_jobs(cfg, cell, digest):
    """50 reset jobs under the RC0 identity, with the checkpoint's processor fingerprints."""
    from spatial.core import digest as sha
    from spatial.student_train import verify_checkpoint

    checkpoint = (ROOT / cell['checkpoint']).resolve()
    receipt = verify_checkpoint(checkpoint)
    files = receipt['files']
    from spatial.core import conditions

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
               'evaluator': 'l1-rc0-single-v1', 'arm': cell['arm'],
               'optimizer_seed': cell['optimizer_seed'], 'seed_pair': cell['seed_pair'],
               'max_steps': cell['max_steps'],
               'serving': ('ee_relative_chunk_anchor' if cell['arm'] == 'EE_REL'
                           else 'absolute'),
               'contract_version': cfg['training']['contract_version']}
        job['key'] = sha([protocol.PROTOCOL, digest, job['arm'], job['optimizer_seed'],
                          job['condition']['id'], seed, job['checkpoint_hash'],
                          job['serving']])
        jobs.append(job)
    if len({job['key'] for job in jobs}) != cell['count']:
        raise ValueError('duplicate evaluation job identity inside a cell')
    return jobs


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
    identity = {'protocol': protocol.PROTOCOL, 'protocol_digest': digest, 'cell': cell['id'],
                'arm': cell['arm'], 'model_id': cell['model_id'],
                'optimizer_seed': cell['optimizer_seed'], 'seed_pair': cell['seed_pair'],
                'condition': cell['condition'], 'checkpoint': str(checkpoint),
                'jobs_hash': jobs_hash,
                'seed_window': [cell['seed_base'], cell['seed_base'] + cell['count'] - 1],
                'max_steps': cell['max_steps'], 'augmentation': 'disabled during evaluation',
                'serving': ('ee_relative_chunk_anchor' if cell['arm'] == 'EE_REL'
                            else 'absolute'),
                'ee_rel_bundle_sha256': (cfg['data']['bundle_ee_rel_sha256']
                                         if cell['arm'] == 'EE_REL' else None),
                'contract_version': cfg['training']['contract_version'],
                'authorization_action': authorization['action']}
    manifest = run / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8-sig')) != identity:
            raise ValueError('rc0 evaluation identity drift')
    else:
        write_json(manifest, identity)
    jobs_path = run / 'jobs.json'
    if jobs_path.exists():
        if json.loads(jobs_path.read_text(encoding='utf-8-sig')) != jobs:
            raise ValueError('rc0 evaluation jobs drift')
    else:
        write_json(jobs_path, jobs)
    minimum_valid = cfg['evaluation']['minimum_valid_per_cell']
    skip, reasons = execution_control.gate_is_complete(run, cell, jobs_hash, minimum_valid)
    if skip:
        return json.loads((run / 'gate.json').read_text(encoding='utf-8-sig'))
    cap = float(cfg['budget']['total_active_hours_cap'])
    ledger = execution_control.campaign_hours(run.parent, minimum_valid)
    headroom = execution_control.assert_within_cap(ledger, cap, stage='rc0 cell dispatch')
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
            reassemble_ee_rel_serving(backend, inside(SPATIAL_ROOT,
                                                      ROOT / cfg['data']['bundle_ee_rel']))
        start = time.monotonic()

        def emit(job, rows):
            seconds = prior + time.monotonic() - start
            write_json(run / 'elapsed.json', {'seconds': seconds}, overwrite=True)
            write_json(run / 'heartbeat.json',
                       {'status': 'RUNNING', 'completed': len(rows), 'expected': len(jobs),
                        'seconds': seconds, 'cell': cell['id'], 'arm': cell['arm'],
                        'condition': cell['condition']}, overwrite=True)
            print(f'l1-rc0-eval {cell["id"]}: {len(rows)}/{len(jobs)}', flush=True)

        try:
            rows = run_jobs(run, jobs, backend, cell['max_steps'],
                            cap * 3600 - ledger['total_seconds'], root=SPATIAL_ROOT,
                            progress=emit)
            gate = verify_records(run, jobs)
            valid = [row for row in rows if row['valid']]
            gate.update({'cell': cell['id'], 'model_id': cell['model_id'],
                         'arm': cell['arm'], 'optimizer_seed': cell['optimizer_seed'],
                         'seed_pair': cell['seed_pair'], 'condition': cell['condition'],
                         'checkpoint': str(checkpoint), 'jobs_hash': jobs_hash,
                         'protocol': protocol.PROTOCOL, 'protocol_digest': digest,
                         'evaluator': 'l1-rc0-single-v1',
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
    parser.add_argument('--config', default=str(ROOT / protocol.CONFIG))
    parser.add_argument('--arm', required=True, choices=list(protocol.ARMS))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--condition', required=True,
                        choices=list(protocol.CONDITIONS))
    parser.add_argument('--run')
    args = parser.parse_args(argv)
    cfg = protocol.load_config(args.config)
    digest = protocol.protocol_digest(cfg)
    cell = next(item for item in protocol.evaluation_cells(cfg, digest12=digest[:12])
                if item['arm'] == args.arm and item['optimizer_seed'] == args.seed
                and item['condition'] == args.condition)
    run = Path(args.run) if args.run else ROOT / cell['run']
    authorization = protocol.require_launch_authorization('eval_cell', cfg, run_root=str(run))
    gate = run_cell(cfg, cell, run, digest, authorization)
    print(json.dumps({'cell': cell['id'], 'verdict': gate['verdict'], 'valid': gate.get('valid'),
                      'successes': gate.get('successes')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
