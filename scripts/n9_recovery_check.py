"""Capture a halted partial cell and verify its continuation. No rollout or process control."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import n9_spatial_eval as n9
from spatial.core import digest, file_hash, inside, read_json, write_json
from spatial.workflow import verify_records


def context(run, config_path):
    run = inside(ROOT, run)
    config = n9.validate(read_json(inside(ROOT, config_path)))
    if not config.get('development_only') or not config.get('recovery_probe'):
        raise ValueError('a registered development recovery probe is required')
    if run != inside(ROOT, config['rehearsal']['root']):
        raise ValueError('run differs from the registered recovery directory')
    view = n9.rehearsal_view(config)
    return run, config, view


def require_quiescent(run, lock_path=None):
    lock = Path(lock_path) if lock_path is not None else ROOT / '.runtime/campaign.lock'
    if lock.exists() and Path(read_json(lock).get('run', '')).resolve() == run.resolve():
        raise ValueError('the recovery coordinator lock still exists; do not capture an active writer')
    state = read_json(run / 'state.json')
    if state.get('children') or state.get('active_since') is not None:
        raise ValueError('the run is not halted: children or active clock remain')
    seconds = state.get('used_seconds')
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('active-time evidence must be finite and positive')
    return state


def committed_cell(run, cell, view):
    directory = run / cell['id']
    identity = read_json(directory / 'manifest.json')
    model = n9.model_of(view, cell['model_id'])
    expected = n9.cell_identity(view, cell, model, n9.condition_of(view, cell['condition_id']),
                               {'processors': identity['processors'], 'code': n9.code_fingerprint(),
                                'seed_base': view['evaluation']['seed_base'],
                                'count': view['evaluation']['count_per_cell']})
    if identity != expected:
        raise ValueError(f'{cell["id"]}: cell identity differs')
    jobs = n9.cell_jobs(identity, model['mode'])
    if read_json(directory / 'jobs.json') != jobs:
        raise ValueError(f'{cell["id"]}: jobs differ')
    batches = n9.batch_plan(jobs, model['batch'])
    if read_json(directory / 'batches.json') != batches:
        raise ValueError(f'{cell["id"]}: batch membership differs')
    have = {p.stem for p in (directory / 'episodes').glob('*.json')}
    present = [job for job in jobs if job['key'] in have]
    audit = verify_records(directory, present)
    if audit['verdict'] != 'PASS':
        raise ValueError(f'{cell["id"]}: committed-record audit failed: {audit}')
    hashes = {}
    for name in ('manifest.json', 'jobs.json', 'batches.json', 'gate.json'):
        path = directory / name
        if path.exists():
            hashes[str(path.relative_to(run))] = file_hash(path)
    for job in present:
        path = directory / 'episodes' / (job['key'] + '.json')
        row = read_json(path)
        trace = inside(directory, directory / row['trace'])
        hashes[str(path.relative_to(run))] = file_hash(path)
        hashes[str(trace.relative_to(run))] = file_hash(trace)
    return {'identity': identity, 'jobs': jobs, 'present': present, 'audit': audit,
            'hashes': hashes, 'batches': batches}


def capture_paused(run, config_path):
    run, config, view = context(run, config_path)
    state = require_quiescent(run)
    heartbeat = read_json(run / 'heartbeat.json')
    if heartbeat.get('status') != 'PAUSED':
        raise ValueError('expected a coordinator PAUSED state, not a running snapshot or cell boundary')
    request = read_json(run / 'recovery_pause_request.json')
    probe = config['recovery_probe']
    if (request.get('schema') != 'n9-scheduled-recovery-stop-v1'
            or request.get('run') != str(run.resolve())
            or request.get('config_digest') != digest(view)
            or request.get('cell') != probe['cell']
            or request.get('after_batch') != probe['after_batch']
            or request.get('runtime_sources') != n9.n9_source_manifest()['runtime']):
        raise ValueError('pause request does not bind this configuration and runtime')
    control = inside(ROOT, request['control_root'])
    if control == ROOT or not (control / 'STOP').is_file():
        raise ValueError('the isolated STOP marker must still exist at capture')
    cells = n9.matrix(view)
    target = next(cell for cell in cells if cell['id'] == probe['cell'])
    partial = committed_cell(run, target, view)
    planned = partial['jobs']
    required_keys = {slot['key'] for group in partial['batches'][:probe['after_batch']]
                     for slot in group['slots']}
    if ({job['key'] for job in partial['present']} != required_keys
            or not 0 < len(required_keys) < len(planned)
            or (run / target['id'] / 'gate.json').exists()
            or request.get('committed') != len(required_keys)
            or request.get('expected') != len(planned)
            or request.get('cell_identity_digest') != digest(partial['identity'])):
        raise ValueError('the halted cell is not the registered incomplete batch prefix')
    hashes, complete = {}, 0
    target_index = next(i for i, cell in enumerate(cells) if cell['id'] == target['id'])
    for index, cell in enumerate(cells):
        if not (run / cell['id'] / 'manifest.json').exists():
            if index < target_index:
                raise ValueError('a preceding cell is missing from the paused campaign')
            continue
        if index > target_index:
            raise ValueError('a downstream cell started before the registered pause')
        inspected = committed_cell(run, cell, view)
        hashes.update(inspected['hashes'])
        if (run / cell['id'] / 'gate.json').exists():
            if len(inspected['present']) != len(inspected['jobs']):
                raise ValueError('a completed cell has missing records')
            gate = read_json(run / cell['id'] / 'gate.json')
            if any(gate.get(key) != inspected['audit'][key] for key in
                   ('verdict', 'expected', 'observed', 'valid', 'successes', 'errors', 'unexpected')):
                raise ValueError('a preceding cell gate disagrees with its records')
            complete += 1
        elif index < target_index:
            raise ValueError('a preceding cell lacks its completion gate')
    if heartbeat.get('cells_complete') != complete:
        raise ValueError('coordinator completion count disagrees with paused evidence')
    return {'schema': 'n9-paused-intracell-v1', 'captured': n9.now(), 'run': str(run),
            'config_digest': digest(view), 'request': request, 'state': state,
            'heartbeat': heartbeat, 'committed': len(required_keys), 'expected': len(planned),
            'committed_hashes': hashes, 'excluded_from_formal_results': True,
            'request_sha256': file_hash(run / 'recovery_pause_request.json')}


def verify_complete(run, config_path, snapshot_path, historical_runtime=None):
    # Explicit operational migrations may re-audit historical evidence against its
    # original source manifest. This never certifies that new code ran the old probe.
    run, config, view = context(run, config_path)
    snapshot_path = inside(ROOT, snapshot_path)
    snapshot = read_json(snapshot_path)
    state = require_quiescent(run)
    if (snapshot.get('schema') != 'n9-paused-intracell-v1'
            or snapshot.get('run') != str(run)
            or snapshot.get('config_digest') != digest(view)
            or snapshot.get('heartbeat', {}).get('status') != 'PAUSED'
            or snapshot.get('state', {}).get('children')
            or snapshot.get('state', {}).get('active_since') is not None
            or not 0 < snapshot.get('committed', 0) < snapshot.get('expected', 0)):
        raise ValueError('snapshot does not establish a halted partial cell for this run')
    expected_runtime = historical_runtime if historical_runtime is not None else n9.n9_source_manifest()['runtime']
    if snapshot['request']['runtime_sources'] != expected_runtime:
        raise ValueError('runtime changed across the recovery check')
    if (snapshot['committed'] != snapshot['request']['committed']
            or snapshot['expected'] != view['evaluation']['count_per_cell']
            or snapshot['request']['config_digest'] != digest(view)):
        raise ValueError('snapshot counts or identity disagree with the scheduled pause')
    control = inside(ROOT, snapshot['request']['control_root'])
    if (control / 'STOP').exists():
        raise ValueError('the recovery marker is still set after claimed completion')
    if file_hash(run / 'recovery_pause_request.json') != snapshot['request_sha256']:
        raise ValueError('scheduled pause evidence changed')
    if read_json(run / 'heartbeat.json').get('status') != 'COMPLETE':
        raise ValueError('the coordinator has not completed')
    if not snapshot.get('committed_hashes'):
        raise ValueError('snapshot contains no committed-file hashes')
    for relative, expected in snapshot['committed_hashes'].items():
        if file_hash(inside(run, run / relative)) != expected:
            raise ValueError(f'committed bytes changed: {relative}')
    rows, keys, elapsed, final_hashes = [], [], 0., {}
    for cell in n9.matrix(view):
        inspected = committed_cell(run, cell, view)
        final_hashes.update(inspected['hashes'])
        gate = read_json(run / cell['id'] / 'gate.json')
        audit = inspected['audit']
        if len(inspected['present']) != len(inspected['jobs']) or any(
                gate.get(key) != audit[key] for key in
                ('verdict', 'expected', 'observed', 'valid', 'successes', 'errors', 'unexpected')):
            raise ValueError(f'{cell["id"]}: final gate disagrees with verified records')
        if gate.get('jobs_hash') != digest(inspected['jobs']):
            raise ValueError(f'{cell["id"]}: final gate job identity differs')
        keys += [job['key'] for job in inspected['jobs']]
        seconds = read_json(run / cell['id'] / 'elapsed.json')['seconds']
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('invalid cell elapsed time')
        elapsed += seconds
        rows.append({'cell': cell['id'], 'episodes': len(inspected['present']), 'verdict': 'PASS'})
    if len(keys) != len(set(keys)) or len(keys) != view['evaluation']['num_episodes']:
        raise ValueError('final committed job membership is not unique and complete')
    if not snapshot['state']['used_seconds'] < state['used_seconds'] <= \
            view['budget']['total_active_hours_cap'] * 3600:
        raise ValueError('accumulated campaign time did not advance within its cap')
    if elapsed <= 0 or abs(state['used_seconds'] - elapsed) > max(60., elapsed * .1):
        raise ValueError('campaign time disagrees with accumulated cell time')
    return {'schema': 'n9-intracell-recovery-acceptance-v1', 'verified': n9.now(),
            'verdict': 'PASS', 'run': str(run), 'snapshot': str(snapshot_path),
            'snapshot_sha256': file_hash(snapshot_path), 'config_digest': digest(view),
            'runtime_sources': expected_runtime,
            'final_hashes': final_hashes,
            'paused_committed': snapshot['committed'], 'paused_expected': snapshot['expected'],
            'preserved_files': len(snapshot['committed_hashes']), 'cells': rows,
            'episodes': len(keys), 'active_seconds': state['used_seconds'],
            'sum_cell_seconds': elapsed, 'excluded_from_formal_results': True,
            'limits': 'Scheduled STOP at a committed batch boundary; not power-loss or mid-write crash recovery.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument('--capture-paused', action='store_true')
    operation.add_argument('--verify-complete', action='store_true')
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--snapshot')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    if args.verify_complete and not args.snapshot:
        parser.error('--verify-complete requires --snapshot')
    result = (capture_paused(args.run, args.config) if args.capture_paused else
              verify_complete(args.run, args.config, args.snapshot))
    write_json(inside(ROOT, args.out), result)
    print(json.dumps({'output': args.out, 'schema': result['schema'],
                      'verdict': result.get('verdict', 'PAUSED_EVIDENCE_CAPTURED')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
