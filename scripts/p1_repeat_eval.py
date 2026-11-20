"""P1 bounded repeat-home diagnostic runner: 6 checkpoints x 40 resets x 2 repeats, home only.

Executes the prepared run plan from research.generalization.repeatability through the verified
rollout engines N9 already uses (n6c BatchRollout for Diffusion batch 10, spatial RealBackend for
ACT batch 1) without modifying the frozen N9 evaluator. Every job key binds the diagnostic
protocol, an explicit repeat and a registered inference seed, so repeat evidence cannot alias N9
repeat-zero records. The runner honours its own control STOP at batch boundaries, accumulates a
persisted active-seconds meter against the registered cap, and never expands the cap.

Usage:
    python -B scripts/p1_repeat_eval.py --launch --confirm-frozen --config <draft.json> \
        --run runs/l1_repeat_home_<id> --control-root .runtime/p1_control
Nothing here grants a launch: the operations layer sets --confirm-frozen only on the operator's
explicit diagnostic-launch instruction, after the P0 audit receipt exists.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT)]

import n6c_batched_eval as batched  # noqa: E402
import n9_spatial_eval as n9  # noqa: E402
from research.generalization import repeatability as rep  # noqa: E402
from research.generalization.contracts import digest, read_json, write_new  # noqa: E402
from spatial.core import inside, write_json  # noqa: E402

EXIT_DONE, EXIT_FAILED, EXIT_PAUSED = 0, 1, 3
GPU_WAIT_SECONDS = 600


class Paused(Exception):
    pass


def gpu_admission(wait_seconds=GPU_WAIT_SECONDS):
    """Bounded wait on real NVIDIA compute occupancy; never terminates another project's worker."""
    deadline = time.monotonic() + wait_seconds
    while True:
        result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=10)
        pids = [int(line) for line in result.stdout.split() if line.strip().isdigit()]
        if not pids:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f'GPU busy with compute PIDs {pids}; the diagnostic refuses to start '
                               'and leaves the occupier untouched')
        print(f'WAITING_GPU pids={pids}', flush=True)
        time.sleep(15)


def node_identity(cfg, model, repeat, processors, code):
    return {'protocol': rep.SCHEMA, 'node': f'{model["id"]}_home_repeat{repeat:02d}',
            'model_id': model['id'], 'mode': model['mode'], 'policy': model['policy'],
            'checkpoint': model['checkpoint'], 'batch': model['batch'], 'processors': processors,
            'condition': cfg['condition'], 'seed_base': cfg['reset_window']['n9_base'],
            'subset_count': cfg['reset_window']['subset_count'], 'repeats': cfg['repeats'],
            'repeat': repeat, 'max_steps': cfg['max_steps'], 'evaluator':
                n9.EVALUATOR_ACT if model['policy'] == 'act' else n9.EVALUATOR_DIFFUSION,
            'code': code, 'inference_seed_rule': rep.inference_seed_rule(),
            'config_digest': digest(cfg)}


def verify_resume_integrity(node_dir, jobs):
    """Committed bytes survive a pause exactly: planned keys only, trace hashes intact."""
    planned = {job['key'] for job in jobs}
    problems = []
    for path in sorted((node_dir / 'episodes').glob('*.json')):
        if path.stem not in planned:
            problems.append(f'unplanned episode record: {path.name}')
            continue
        row = n9.read_json(path)
        trace = node_dir / row.get('trace', '')
        if row.get('trace') and (not trace.is_file() or n9.file_hash(trace) != row.get('trace_sha256')):
            problems.append(f'trace hash drift: {path.name}')
    return problems


def evaluate_node(run, cfg, model, repeat, processors, code, control_root, budget):
    """One (model, repeat) home node: frozen jobs and batches, pause at batch boundaries."""
    node_dir = run / f'{model["id"]}_home_repeat{repeat:02d}'
    identity = node_identity(cfg, model, repeat, processors, code)
    jobs = rep.repeat_jobs(cfg, model, repeat, processors, code)
    batches = n9.batch_plan(jobs, model['batch'])
    if (node_dir / 'manifest.json').is_file():
        if n9.read_json(node_dir / 'manifest.json') != identity:
            raise ValueError(f'{identity["node"]}: identity drift since it was first written')
    else:
        node_dir.mkdir(parents=True, exist_ok=True)
        write_json(node_dir / 'manifest.json', identity)
    if (node_dir / 'gate.json').is_file() and n9.verify_records(node_dir, jobs)['verdict'] == 'PASS':
        return read_json(node_dir / 'gate.json')
    for name, value in (('jobs.json', jobs), ('batches.json', batches)):
        path = node_dir / name
        if path.is_file():
            if n9.read_json(path) != value:
                raise ValueError(f'{identity["node"]}: {name} no longer matches the frozen plan')
        else:
            write_json(path, value)
    prior_problems = verify_resume_integrity(node_dir, jobs) if (node_dir / 'episodes').exists() else []
    if prior_problems:
        raise ValueError(f'{identity["node"]}: resume integrity failed: {prior_problems[:3]}')
    by_key = {job['key']: job for job in jobs}
    if budget['used'] >= budget['cap']:
        raise Paused('repeat-diagnostic active-hour cap is spent')
    started = time.monotonic()
    backend = None
    try:
        if rep.p1_stop_requested(control_root):
            raise Paused('control STOP requested')
        for group in batches:
            if rep.p1_stop_requested(control_root):
                raise Paused('control STOP requested at a batch boundary')
            if budget['used'] + (time.monotonic() - started) >= budget['cap'] - 60:
                raise Paused('active-hour cap nearly spent; stopping at a batch boundary')
            slots = [by_key[entry['key']] for entry in group['slots']]
            pending = [job for job in slots
                       if not (node_dir / 'episodes' / (job['key'] + '.json')).exists()]
            if pending:
                if backend is None:
                    backend = make_backend(model)
                tick = make_tick(node_dir, by_key, batches, group)
                if model['policy'] == 'act':
                    backend.progress_callback = lambda **value: tick(value['episode_steps'],
                                                                     value['episode_limit'], 1, 1)
                    for job in slots:
                        row, arrays = backend.episode(job, cfg['max_steps'])
                        batched.write_record(node_dir, job, row, arrays)
                else:
                    for job, row, arrays in backend.rollout(slots, cfg['max_steps'], progress=tick):
                        batched.write_record(node_dir, job, row, arrays)
            write_json(node_dir / 'heartbeat.json',
                       {'status': 'RUNNING', 'node': identity['node'], 'batch': group['batch'],
                        'batches': len(batches), 'repeat': repeat, 'model': model['id'],
                        'episodes_expected': len(jobs),
                        'episodes_committed': sum(1 for job in jobs
                                                  if (node_dir / 'episodes' / (job['key'] + '.json')).exists()),
                        'used_seconds': round(budget['used'] + time.monotonic() - started, 1),
                        'updated': n9.now()}, overwrite=True)
    finally:
        if backend is not None:
            backend.close()
        spent = time.monotonic() - started
        budget['used'] += spent
        write_json(node_dir / 'elapsed.json', {'seconds': (n9.read_json(node_dir / 'elapsed.json')['seconds']
                                                           if (node_dir / 'elapsed.json').is_file() else 0.) + spent,
                                               'updated': n9.now()}, overwrite=True)
    if n9.verify_records(node_dir, jobs)['verdict'] != 'PASS':
        raise RuntimeError(f'{identity["node"]}: committed records failed verification')
    gate = {'verdict': 'PASS', 'node': identity['node'], 'expected': len(jobs), 'observed': len(jobs),
            'model_id': model['id'], 'repeat': repeat, 'protocol': rep.SCHEMA}
    write_json(node_dir / 'gate.json', gate)
    return gate


def make_backend(model):
    if model['policy'] == 'act':
        from spatial.backend import RealBackend
        adapter = RealBackend(device='cuda')
        adapter.paths[model['policy']] = n9.inside(ROOT, Path(model['checkpoint']))
        return adapter
    return batched.BatchRollout(n9.inside(ROOT, Path(model['checkpoint'])))


def make_tick(node_dir, by_key, batches, group):
    def tick(step, limit, running, batch_size):
        write_json(node_dir / 'progress.json',
                   {'status': 'RUNNING', 'batch': group['batch'], 'batches': len(batches),
                    'episodes_committed': sum(1 for job in by_key.values()
                                              if (node_dir / 'episodes' / (job['key'] + '.json')).exists()),
                    'episodes_expected': len(by_key), 'tick': step, 'tick_limit': limit,
                    'episodes_running': running, 'batch_size': batch_size}, overwrite=True)
    return tick


def completeness_ledger(run, cfg):
    ledger = {'schema': 'post-n9-repeat-completeness-v1', 'research_track': 'L1', 'run': str(run),
              'nodes': {}, 'complete': True}
    for model in cfg['models']:
        for repeat in cfg['repeats']:
            node = f'{model["id"]}_home_repeat{repeat:02d}'
            node_dir = run / node
            jobs = rep.repeat_jobs(cfg, model, repeat)
            planned = {job['key'] for job in jobs}
            present = {path.stem for path in (node_dir / 'episodes').glob('*.json')}
            verdict = n9.verify_records(node_dir, jobs)['verdict'] if present == planned else 'INCOMPLETE'
            ledger['nodes'][node] = {'planned': len(planned), 'present': len(present), 'verdict': verdict}
            if verdict != 'PASS':
                ledger['complete'] = False
    write_json(run / 'COMPLETENESS_LEDGER.json', ledger)
    return ledger


def record_pause(run, node, reason):
    path = run / 'pause_events.json'
    events = n9.read_json(path) if path.is_file() else []
    events.append({'node': node, 'reason': reason, 'at': n9.now()})
    write_json(path, events)


def launch(args):
    run = inside(ROOT, Path(args.run))
    if not run.name.startswith('l1_repeat_home_') or run.parent != ROOT / 'runs':
        raise ValueError(f'the diagnostic runs at runs/l1_repeat_home_*: {run}')
    cfg = read_json(Path(args.config))
    rep.validate_repeat_design(cfg)
    if not args.confirm_frozen:
        raise ValueError('--launch needs --confirm-frozen: a launch is never implied by a prepared plan')
    receipt = run / 'freeze_receipt.json'
    if receipt.is_file():
        if n9.read_json(receipt)['config_digest'] != digest(cfg):
            raise ValueError('configuration drift against the frozen diagnostic identity')
    else:
        if args.resume:
            raise ValueError('a resume needs the existing freeze receipt of its recorded run')
        write_json(receipt, {'config_digest': digest(cfg), 'config': str(Path(args.config).relative_to(ROOT)),
                             'control_root': args.control_root, 'frozen_at': n9.now()})
    if rep.p1_stop_requested(args.control_root):
        raise RuntimeError('the diagnostic control STOP is set; resume through the operations entry')
    with (run / 'resume_log.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(f'{n9.now()} launch resume={args.resume}\n')
    from spatial.runtime import ProjectLock
    budget = {'cap': cfg['budget']['total_active_hours_cap'] * 3600,
              'used': (n9.read_json(run / 'budget_state.json')['used']
                       if (run / 'budget_state.json').is_file() else 0.)}
    gates = {}
    try:
        gpu_admission()
        with ProjectLock(run):
            from spatial.runtime import code_fingerprint
            code = code_fingerprint()
            for model in cfg['models']:
                processors, provenance = rep.checkpoint_digests(model, cfg['source_n9']['run'])
                write_json(run / f'checkpoint_provenance_{model["id"]}.json',
                           {'model_id': model['id'], 'checkpoint': model['checkpoint'],
                            'provenance': provenance, 'policy_file_digests': processors,
                            'recorded_at': n9.now()})
                for repeat in cfg['repeats']:
                    try:
                        gates[f'{model["id"]}_repeat{repeat:02d}'] = evaluate_node(
                            run, cfg, model, repeat, processors, code, args.control_root, budget)
                    except Paused as paused:
                        record_pause(run, f'{model["id"]}_repeat{repeat:02d}', str(paused))
                        write_json(run / 'budget_state.json', {'used': budget['used'],
                                                               'cap': budget['cap']}, overwrite=True)
                        print(f'PAUSED: {paused}', flush=True)
                        return EXIT_PAUSED
                    write_json(run / 'budget_state.json', {'used': budget['used'], 'cap': budget['cap']},
                               overwrite=True)
    finally:
        write_json(run / 'budget_state.json', {'used': budget['used'], 'cap': budget['cap']}, overwrite=True)
    ledger = completeness_ledger(run, cfg)
    if not ledger['complete']:
        print('INCOMPLETE ledger; see COMPLETENESS_LEDGER.json', flush=True)
        return EXIT_FAILED
    acceptance = rep.pause_identity_contract(cfg, {'status': 'PREPARED_NOT_EXECUTED', 'run': str(run)})
    acceptance['verdict'] = 'EXERCISED' if (run / 'pause_events.json').is_file() else 'NOT_EXERCISED'
    acceptance['pause_events'] = n9.read_json(run / 'pause_events.json') if (run / 'pause_events.json').is_file() else []
    write_new(run / 'PAUSE_AND_IDENTITY_ACCEPTANCE.json', acceptance)
    write_json(run / 'heartbeat.json', {'status': 'COMPLETE', 'updated': n9.now()}, overwrite=True)
    print('COMPLETE repeat-home diagnostic; run the repeat-analysis command for the diagnostics files', flush=True)
    return EXIT_DONE


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--confirm-frozen', action='store_true')
    parser.add_argument('--config', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--control-root', required=True)
    args = parser.parse_args(argv)
    if not args.launch:
        parser.error('this runner only launches; preparation lives in research.generalization.repeatability')
    try:
        return launch(args)
    except (batched.Paused, Paused) as paused:
        print(f'PAUSED: {paused}', flush=True)
        return EXIT_PAUSED
    except (ValueError, RuntimeError) as error:
        print(f'FAILED: {error}', flush=True)
        return EXIT_FAILED


if __name__ == '__main__':
    raise SystemExit(main())
