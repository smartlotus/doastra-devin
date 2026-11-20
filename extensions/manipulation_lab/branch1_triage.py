"""Bounded B1-3A CPU teacher-forced replay. No simulation or optimizer.

Exact frozen endpoints and selected expert trajectories; separate from old P2.
Human control: named BATs. Observe-only monitor; detached native worker.
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

LAB = Path(__file__).resolve().parent
PROJECT = LAB.parents[1]
RUN = LAB / '.runtime/branch1_triage_20261020_v2'
sys.path[:0] = [str(LAB), str(LAB / 'src')]
from manipulation_lab.storage import file_hash, digest, read_json, write_json


class Paused(Exception):
    pass


def frozen():
    contract = read_json(RUN / 'CONTRACT.json')
    if digest(contract['payload']) != contract['sha256']:
        raise ValueError('Triage contract mismatch')
    for path, expected in contract['payload']['files'].items():
        if file_hash(PROJECT / path) != expected:
            raise ValueError('Frozen triage input changed: ' + path)
    return contract['payload'], contract['sha256']


def prepare():
    import psutil
    from manipulation_lab.operator import fingerprint
    if RUN.exists():
        frozen()
        return {'status': 'EXISTING_EXACT_PREPARATION', 'run': str(RUN)}
    started = time.monotonic()
    data = LAB / 'datasets/c_base_v2_pool_20261001'
    envelope = read_json(data / 'bundle.json')
    bundle = envelope['payload']
    if digest(bundle) != envelope['sha256']:
        raise ValueError('Dataset manifest changed')
    selected = {'validation': bundle['splits']['validation'],
                'train': [bundle['splits']['train'][i] for i in (0, 5, 10, 15, 20, 25)]}
    rows = {r['id']: r for r in bundle['episodes']}
    files = {str((LAB / p).relative_to(PROJECT)).replace('\\', '/'): h for p, h in fingerprint().items()}
    paths = [Path(__file__), data / 'bundle.json',
             PROJECT / 'webhelp/chatgpt_review/b1_next_20261020_v2/response.md']
    for ids in selected.values():
        for ident in ids:
            row = rows[ident]
            for receipt in row['files'].values():
                path = data / receipt['path']
                if file_hash(path) != receipt['sha256']:
                    raise ValueError('Selected array bytes changed')
                paths.append(path)
            paths.append(Path(row['source_run']) / 'episodes' / f"{row['source_index']:03d}/trace.npz")
    models = []
    for seed in (886101, 886102):
        training = LAB / f'runs/training/cubeplace_memory_20261009_B_seed{seed}'
        endpoint = training / 'checkpoints/step_010000'
        manifest = read_json(training / 'manifest.json')
        receipt = read_json(endpoint / 'checkpoint.json')
        if file_hash(endpoint / 'state.pt') != receipt['sha256'] or receipt['step'] != 10000:
            raise ValueError('Final checkpoint changed')
        if manifest['identity_hash'] != receipt['identity']:
            raise ValueError('Base training identity mismatch')
        report = read_json(training / 'TRAINING_REPORT.json')
        models.append({'seed': seed, 'checkpoint': str(endpoint), 'checkpoint_sha256': receipt['sha256'],
                       'training_identity': manifest['identity_hash'],
                       'historical_validation_l1': report['final_validation_l1']})
        paths += [endpoint / 'state.pt', endpoint / 'checkpoint.json', training / 'manifest.json', training / 'TRAINING_REPORT.json']
    for path in paths:
        files[path.relative_to(PROJECT).as_posix()] = file_hash(path)
    payload = {'schema': 'B1_3_NOMINAL_FAILURE_TRIAGE_V1', 'created_at': datetime.now(timezone.utc).isoformat(),
               'authority': 'USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016 + user20261019two_endpoint_continue',
               'web_task': 'b1_next_20261020_v2', 'models': models, 'dataset': str(data), 'selected_ids': selected,
               'files': files, 'device': 'cpu', 'cpu_threads': 2, 'max_active_seconds': 2700,
               'original_validation_parity_abs_tolerance': .0001,
               'parity_rationale': 'Fixed before replay; historical CUDA vs CPU mean normalized L1, not outcome tolerance',
               'horizon': 16, 'execution_steps': 4, 'early_close_margin_steps': 4,
               'early_rule': 'any predicted clipped gripper>0.5 at t<first_expert_command_gripper_gt_.5 -4',
               'F_rule': {'101_only_early_min': 3, '102_only_early_max': 1, '101_pregrasp_mae_worse_min': 6},
               'branches': {'F': 'new paired two-seed raw-vs-EMA beta.995 training, separate frozen contract',
                            'S': 'new teacher-prefix-handoff max20episodes/1200seconds, separate frozen contract',
                            'E': 'identity/parity failure: noF/S; resolve concrete replay path in versioned audit'},
               'new_training': 0, 'simulation_steps': 0, 'renders': 0, 'test_payloads_opened': False,
               'validation_use': 'Previously exposed development; not independent confirmation',
               'safe_pause_boundary': 'One model query or validation batch; initialization may finish before pause',
               'recovery': 'Retain completed episode/model units and cumulative budget; interrupted unclean worker refuses automatic replay',
               'preparation_elapsed_seconds': time.monotonic() - started,
               'prior_engineering_cost_reserved_seconds': 60,
               'parent_attempt': '.runtime/branch1_triage_20261020_v1: launcher PID forwarding mismatch; zero model replay, unchanged records',
               'resource_observation': {'available_RAM_bytes': psutil.virtual_memory().available}}
    RUN.mkdir(parents=True)
    write_json(RUN / 'CONTRACT.json', {'payload': payload, 'sha256': digest(payload)})
    write_json(RUN / 'STATE.json', {'status': 'PREPARED', 'run': str(RUN), 'contract_digest': digest(payload)})
    return {'status': 'PREPARED', 'run': str(RUN), 'contract_digest': digest(payload)}


def check_live():
    import psutil
    path = RUN / 'owner.json'
    if not path.exists():
        return False
    owner = read_json(path)
    try:
        p = psutil.Process(owner['pid'])
        return abs(p.create_time() - owner['created']) < .01
    except psutil.NoSuchProcess:
        return False


def launch(resume=False):
    import psutil
    launch_started = time.monotonic()
    plan, key = frozen()
    if check_live():
        raise ValueError('Exact triage worker already live')
    state = read_json(RUN / 'STATE.json')
    if state['status'] in ('COMPLETE', 'FAILED', 'INCOMPLETE'):
        raise ValueError('Terminal triage cannot be replayed')
    if state['status'] not in ('PREPARED', 'PAUSED') or (state['status'] == 'PAUSED' and not resume):
        raise ValueError('Unclean/unknown worker requires evidence review; no blind replay')
    if any(p.exists() for p in (PROJECT / 'STOP', LAB / '.runtime/STOP', RUN / 'STOP')):
        if resume and state['status'] == 'PAUSED' and not (PROJECT / 'STOP').exists() and not (LAB / '.runtime/STOP').exists():
            (RUN / 'STOP').unlink(missing_ok=True)
        else:
            raise ValueError('Scoped/global STOP remains active')
    if psutil.virtual_memory().available < 1400 * 1024**2:
        raise ValueError('CPU replay requires at least1.4GiB freeRAM')
    if (RUN / 'dispatch.claim').exists():
        raise ValueError('Dispatch claim already exists; inspect owner, do not clear it')
    write_json(RUN / 'dispatch.claim', {'pid': os.getpid(), 'created': psutil.Process().create_time(), 'contract_digest': key})
    from manipulation_lab.cubeplace_operation import worker_environment
    env = worker_environment()
    env['OMP_NUM_THREADS'] = env['MKL_NUM_THREADS'] = '2'
    ledger_path = RUN / 'BUDGET.json'
    ledger = read_json(ledger_path) if ledger_path.exists() else {'active_seconds': plan['preparation_elapsed_seconds'] + plan['prior_engineering_cost_reserved_seconds']}
    write_json(ledger_path, {**ledger, 'active_seconds': ledger['active_seconds'] + time.monotonic() - launch_started,
                            'dispatch_epoch': time.time(), 'status': 'DISPATCHING', 'contract_digest': key}, replace=True)
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_BREAKAWAY_FROM_JOB
    with (RUN / 'worker.log').open('ab', buffering=0) as log:
        proc = subprocess.Popen([psutil.Process().exe(), '-u', '-B', str(Path(__file__)), 'worker'],
                                cwd=LAB, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                close_fds=True, creationflags=flags)
    token = {'pid': proc.pid, 'created': psutil.Process(proc.pid).create_time(), 'run': str(RUN), 'contract_digest': key}
    write_json(RUN / 'owner.json', token, replace=True)
    return {'status': 'DISPATCHED', **token}


def classify(rows101, rows102, identity_pass=True):
    if not identity_pass:
        return {'branch': 'E', 'reason': 'identity_or_validation_parity_failed'}
    a, b = {r['id']: r for r in rows101}, {r['id']: r for r in rows102}
    if len(a) != 9 or set(a) != set(b):
        raise ValueError('All nine matched validation roots are required')
    only101 = sum(a[k]['early_close'] and not b[k]['early_close'] for k in a)
    only102 = sum(b[k]['early_close'] and not a[k]['early_close'] for k in a)
    worse = sum(a[k]['pregrasp_gripper_mae'] > b[k]['pregrasp_gripper_mae'] for k in a)
    return {'branch': 'F' if only101 >= 3 and only102 <= 1 and worse >= 6 else 'S',
            '101_only_early': only101, '102_only_early': only102, '101_pregrasp_mae_worse': worse,
            'paired_rows': [{'id': k, 'root': a[k]['root'], 'early101': a[k]['early_close'],
                            'early102': b[k]['early_close'], 'pregrasp_mae101': a[k]['pregrasp_gripper_mae'],
                            'pregrasp_mae102': b[k]['pregrasp_gripper_mae']} for k in a],
            'scope': 'Exploratory routing on9oldvalidationroots, not statistical confirmation'}


def episode_replay(policy, data, index, base, check):
    import numpy as np
    import torch
    row, arrays = data.rows[index], data.arrays[index]
    n = row['frames']
    truth = np.asarray(arrays['action'])
    starts = np.flatnonzero(truth[:, 3] > .5)
    if not len(starts):
        raise ValueError('Expert episode lacks valid closing command')
    close = int(starts[0])
    predictions = []
    mean, std = np.asarray(base['stats']['action']['mean']), np.asarray(base['stats']['action']['std'])
    for t in range(0, n, 4):
        check(f"replay {row['seed']} frame{t}/{n}")
        with torch.no_grad():
            chunk = policy.predict_action_chunk(data.batch([(index, t)], 'cpu'))[0].cpu().numpy()
        if chunk.shape != (16, 4) or not np.isfinite(chunk).all():
            raise ValueError('Nonfinite or mismatched H16 prediction')
        predictions.extend(np.clip(chunk[:min(4, n - t)] * std + mean, -1, 1).tolist())
    predicted = np.asarray(predictions)
    early_stop = max(0, close - 4)
    error = np.abs(predicted - truth)
    return {'id': row['id'], 'root': row['seed'], 'n': n, 'expert_close_t': close,
            'predicted_first_close_t': int(np.flatnonzero(predicted[:, 3] > .5)[0]) if (predicted[:, 3] > .5).any() else None,
            'early_close': bool((predicted[:early_stop, 3] > .5).any()),
            'pregrasp_gripper_mae': float(error[:close, 3].mean()) if close else 0.,
            'pregrasp_xyz_mae': error[:close, :3].mean(0).tolist() if close else [0., 0., 0.],
            'per_lane_mae': {str(lane): error[lane::4].mean(0).tolist() for lane in range(4)},
            'predicted_commands': predicted.tolist(), 'expert_commands': truth.tolist(),
            'scope': 'Teacher-forced on saved expert states; no environment actions executed'}


def worker():
    import psutil
    import numpy as np
    import torch
    from manipulation_lab.dataset import ChunkDataset, verify_dataset
    from manipulation_lab.learning import load_checkpoint, model, TrainSpec, validation
    plan, key = frozen()
    for _ in range(100):
        if (RUN / 'owner.json').exists() and read_json(RUN / 'owner.json')['pid'] == os.getpid():
            break
        time.sleep(.05)
    else:
        raise ValueError('No matching dispatched owner')
    previous = read_json(RUN / 'BUDGET.json') if (RUN / 'BUDGET.json').exists() else {}
    prior = previous.get('active_seconds', plan['preparation_elapsed_seconds']) + max(0, time.time() - previous.get('dispatch_epoch', time.time()))
    started = time.monotonic()
    status = 'RUNNING'
    torch.set_num_threads(plan['cpu_threads'])
    def check(stage):
        elapsed = prior + time.monotonic() - started
        write_json(RUN / 'BUDGET.json', {'active_seconds': elapsed, 'cap_seconds': 2700, 'stage': stage, 'status': status,
                                       'contract_digest': key, 'updated_at': time.time()}, replace=True)
        write_json(RUN / 'STATE.json', {'status': 'RUNNING', 'stage': stage, 'contract_digest': key,
                                       'active_seconds': elapsed, 'updated_at': time.time()}, replace=True)
        if any(p.exists() for p in (PROJECT / 'STOP', LAB / '.runtime/STOP', RUN / 'STOP')):
            raise Paused('Scoped/global pause requested')
        if elapsed >= plan['max_active_seconds']:
            raise TimeoutError('Triage45minuteCPUcapreached')
    try:
        check('verify train+validation inputs')
        bundle = verify_dataset(plan['dataset'], partitions=('train', 'validation'), verify_sources=True)
        outputs = {}
        for fixed in plan['models']:
            seed = fixed['seed']
            done = RUN / 'models' / f'{seed}.json'
            if done.exists():
                outputs[str(seed)] = read_json(done)
                continue
            check(f'load frozen model{seed}')
            base = load_checkpoint(fixed['checkpoint'])
            spec = replace(TrainSpec(**base['train_spec']), device='cpu')
            if (spec.chunk_size, spec.action_steps, spec.task_reference, spec.control_memory) != (16, 4, 'goal_position_v1', 'executed_target_v1'):
                raise ValueError('Base inference semantics mismatch')
            policy = model(spec, bundle['task_contract']['spec']['image_size'])
            policy.load_state_dict(base['model'])
            policy.eval()
            valid = ChunkDataset(plan['dataset'], 'validation', 16, bundle=bundle,
                                 task_reference=spec.task_reference, control_memory=spec.control_memory)
            check(f'original validation{seed}')
            actual_l1 = validation(policy, valid, 'cpu')
            policy.eval()
            parity = abs(actual_l1 - fixed['historical_validation_l1']) <= plan['original_validation_parity_abs_tolerance']
            if not np.isfinite(actual_l1):
                raise ValueError('Nonfinite original validation')
            unit = {'seed': seed, 'validation_l1_recomputed_cpu': actual_l1,
                    'validation_l1_historical_cuda': fixed['historical_validation_l1'],
                    'parity_abs_difference': abs(actual_l1 - fixed['historical_validation_l1']), 'parity_pass': bool(parity),
                    'partitions': {}}
            for partition in ('validation', 'train'):
                data = valid if partition == 'validation' else ChunkDataset(plan['dataset'], 'train', 16, bundle=bundle,
                    episode_ids=plan['selected_ids']['train'], task_reference=spec.task_reference, control_memory=spec.control_memory)
                if [r['id'] for r in data.rows] != plan['selected_ids'][partition]:
                    raise ValueError('Selected input order changed')
                unit['partitions'][partition] = []
                for i, row in enumerate(data.rows):
                    path = RUN / 'episodes' / str(seed) / f"{partition}_{row['id']}.json"
                    if path.exists():
                        record = read_json(path)
                    else:
                        record = episode_replay(policy, data, i, base, check)
                        write_json(path, record)
                    unit['partitions'][partition].append(record)
            write_json(done, unit)
            outputs[str(seed)] = unit
            del data, valid, policy, base
        parity = all(r['parity_pass'] for r in outputs.values())
        result = {'schema': plan['schema'], 'contract_digest': key, 'complete': True, 'models': outputs,
                  'routing': classify(outputs['886101']['partitions']['validation'], outputs['886102']['partitions']['validation'], parity),
                  'active_seconds': prior + time.monotonic() - started, 'new_training': 0, 'simulation_steps': 0,
                  'renders': 0, 'test_payloads_opened': False, 'next': 'Freeze and execute selected F/S contract if valid; E must resolve concrete validation mismatch'}
        write_json(RUN / 'RESULT.json', result)
        status = 'COMPLETE'
    except Paused as error:
        status = 'PAUSED'
        write_json(RUN / 'PAUSE_RECEIPT.json', {'reason': str(error), 'contract_digest': key}, replace=True)
    except Exception as error:
        status = 'INCOMPLETE'
        write_json(RUN / 'FAILURE.json', {'type': type(error).__name__, 'error': str(error), 'contract_digest': key}, replace=True)
        raise
    finally:
        elapsed = prior + time.monotonic() - started
        write_json(RUN / 'BUDGET.json', {'active_seconds': elapsed, 'cap_seconds': 2700, 'status': status,
                                       'contract_digest': key, 'updated_at': time.time()}, replace=True)
        write_json(RUN / 'STATE.json', {'status': status, 'contract_digest': key, 'updated_at': time.time()}, replace=True)
        claim = RUN / 'dispatch.claim'
        if claim.exists():
            claim.unlink()


def status():
    return {'run': str(RUN), 'owner_alive': check_live(),
            'state': read_json(RUN / 'STATE.json') if (RUN / 'STATE.json').exists() else {'status': 'NOT_PREPARED'},
            'budget': read_json(RUN / 'BUDGET.json') if (RUN / 'BUDGET.json').exists() else {},
            'pause_requested': (RUN / 'STOP').exists(), 'result_present': (RUN / 'RESULT.json').exists(),
            'readonly': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'start', 'resume', 'worker', 'pause', 'status', 'monitor'))
    action = parser.parse_args().action
    if action == 'prepare': result = prepare()
    elif action == 'start': result = launch()
    elif action == 'resume': result = launch(True)
    elif action == 'worker': return worker()
    elif action == 'pause':
        frozen()
        write_json(RUN / 'STOP', {'scope': str(RUN), 'at': time.time()}, replace=True)
        result = {'pause_requested': True, 'safe_boundary': 'query/batch boundary'}
    elif action == 'status': result = status()
    else:
        while True:
            print('\033[2J\033[H支线01 B1-3A | 专家状态重放 | 只读 Q/Esc退出，不控制任务')
            print(json.dumps(status(), ensure_ascii=False, indent=2), flush=True)
            for _ in range(20):
                import msvcrt
                if msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in ('\x00', '\xe0'): msvcrt.getwch()
                    elif key.lower() == 'q' or key == '\x1b': return
                time.sleep(.1)
        return
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
