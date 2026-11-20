"""One conditional D branch: matched teacher-only versus corrected head updates.

The two arms start from the same full FTE head and use the same action
coordinates, optimizer and update budget. Corrected batches use half teacher
trajectory windows and half student-state labels balanced by phase/episode.
No final evaluation resets participate in caching or training.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from research.skill_recovery import common, teacher_feature_bridge as bridge

DEFAULT_RUN = ROOT / 'runs/fte_correction_20261008'
DEFAULT_BRIDGE = ROOT / 'runs/fte_bridge_20261007'
DEFAULT_LABELS = ROOT / 'runs/rbc_relabel_20261007'


def correction_rows(label_run):
    """Committed queries only; invalid labels never become training targets."""
    rows = []
    for receipt in sorted((Path(label_run) / 'units/relabel').glob('*.json')):
        saved = common.read_json(receipt)
        verified = common.episode_unit(label_run, 'relabel', saved['key'])
        if verified is None or verified[0] != saved['row']:
            raise ValueError('student episode receipt drift')
        for row in saved['row']['queries']:
            if row.get('label_valid') and row.get('error') is None:
                path = Path(label_run) / f"correction_{int(row['query_index']):04d}.npz"
                if common.sha256_file(path) != row['query_file_sha256']:
                    raise ValueError('student-state observation/teacher-label file drift')
                rows.append(row)
    return sorted(rows, key=lambda row: int(row['query_index']))


def balanced_indices(rows, rng, count):
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row['phase'], {}).setdefault(int(row['episode_index']), []).append(index)
    phases = sorted(groups)
    if not phases:
        raise ValueError('no valid student-state query groups')
    indices = []
    for _ in range(count):
        phase = phases[int(rng.integers(len(phases)))]
        episodes = sorted(groups[phase])
        episode = episodes[int(rng.integers(len(episodes)))]
        candidates = groups[phase][episode]
        indices.append(candidates[int(rng.integers(len(candidates)))])
    return indices


def freeze(run, bridge_run, label_run, updates):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    bridge_run, label_run = Path(bridge_run), Path(label_run)
    config = bridge.read_json(bridge_run / 'BRIDGE_CONFIG.json')
    head = bridge.selected_head_checkpoint(bridge_run)
    contract = {'schema': 'fte-correction-comparison-v1', 'bridge_run': str(bridge_run.resolve()),
        'label_run': str(label_run.resolve()), 'source_head': str(head),
        'source_head_sha256': common.sha256_file(head),
        'source_bridge_digest': config['config_digest'],
        'source_feature_manifest_sha256': common.sha256_file(bridge_run / 'FEATURES_MANIFEST.json'),
        'action_stats_sha256': common.sha256_file(bridge_run / 'ACTION_STATS.json'),
        'label_receipt_sha256': common.sha256_file(label_run / 'RELABEL_RECEIPT.json'),
        'query_files': {str(row['query_index']): row['query_file_sha256'] for row in correction_rows(label_run)},
        'module_sha256': common.sha256_file(__file__),
        'arms': ['teacher_only_continuation', 'student_state_correction'],
        'updates': int(updates), 'batch': 64, 'seed': 6101,
        'lr': config['training']['lr'], 'beta': config['training']['beta_normalized'],
        'correction_fraction': .5, 'sampling': 'uniform phase, uniform episode within phase, uniform query',
        'interpretation': 'conditional development comparison, not independent confirmation',
        'selected_before_training': True}
    contract['digest'] = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    path = run / 'CORRECTION_CONFIG.json'
    if path.exists() and common.read_json(path) != contract:
        raise ValueError('correction contract drift')
    if not path.exists():
        common.write_json(path, contract)
    return contract


def cache(run, contract, budget):
    label_run = Path(contract['label_run'])
    rows = correction_rows(label_run)
    server = bridge.TeacherConditioningServer(bridge.load_protocol(), device='cuda')
    server.load()
    features, labels, kept = [], [], []
    try:
        for row in rows:
            key = str(row['query_index'])
            saved = common.episode_unit(run, 'correction_features', key)
            if saved:
                features.append(saved[1]['z'])
                labels.append(saved[1]['label'])
                kept.append(saved[0])
                continue
            if (Path(run) / 'STOP').exists() or budget.exhausted():
                common.write_json(Path(run) / ('PAUSE_REQUEST.json' if (Path(run) / 'STOP').exists()
                                              else 'BUDGET_EXHAUSTED.json'), {'stage': 'correction-cache'})
                return None
            start = budget.clock()
            with np.load(label_run / f'correction_{int(key):04d}.npz', allow_pickle=False) as source:
                observation = []
                for suffix in ('_prev', ''):
                    observation.append({'cam_top': source['cam_top'+suffix],
                        'cam_side': source['cam_side'+suffix],
                        **dict(zip(common.STATE_NAMES, map(float, source['joint_state'+suffix])))})
                z = server.conditioning(observation)
                label = source['label'].copy()
            if label.shape != (6, 2) or not np.isfinite(label).all():
                raise ValueError('invalid correction target')
            budget.charge('correction-feature', budget.clock()-start)
            common.episode_unit(run, 'correction_features', key, row=row, arrays={'z': z, 'label': label})
            features.append(z)
            labels.append(label)
            kept.append(row)
    finally:
        server.close()
    if not kept:
        raise ValueError('no committed valid labels to train on')
    common.atomic_npz(Path(run) / 'CORRECTION_FEATURES.npz', z=np.asarray(features), labels=np.asarray(labels))
    common.write_json(Path(run) / 'CORRECTION_ROWS.json', kept)
    return kept


def train_arm(run, contract, arm, budget, device='cuda', limit=None):
    import torch
    run = Path(run)
    source = Path(contract['bridge_run'])
    config = bridge.read_json(source / 'BRIDGE_CONFIG.json')
    stats_doc = bridge.read_json(source / 'ACTION_STATS.json')
    stats = bridge.ActionStats(stats_doc)
    teacher, manifest = bridge.load_cache(source)
    correction = np.load(run / 'CORRECTION_FEATURES.npz', allow_pickle=False)
    rows = common.read_json(run / 'CORRECTION_ROWS.json')
    arm_run = run / arm
    arm_run.mkdir(exist_ok=True)
    serving_config = copy.deepcopy(config)
    serving_config['feature_dim'] = int(manifest['feature_dim'])
    serving_config['config_id'] += '-' + arm
    serving_config['training']['correction_comparison'] = contract['digest']
    serving_config['config_digest'] = bridge.bridge_config_digest(serving_config)
    common.write_json(arm_run / 'BRIDGE_CONFIG.json', serving_config)
    common.write_json(arm_run / 'ACTION_STATS.json', stats_doc)
    torch.manual_seed(contract['seed'])
    head = bridge.build_head(int(manifest['feature_dim']), config).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=contract['lr'], weight_decay=0.)
    rng = np.random.default_rng(contract['seed'])
    step = 0
    if (arm_run / 'HEAD_POINTER.json').exists():
        state = bridge.load_head(arm_run, head, optimizer)
        if state['extra']['comparison_digest'] != contract['digest'] or state['extra']['stage'] != arm:
            raise ValueError('correction head belongs to another comparison')
        step = state['step']
        rng.bit_generator.state = state['rng_state']
        torch.set_rng_state(state['torch_rng'])
        if state.get('cuda_rng') and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    else:
        if common.sha256_file(contract['source_head']) != contract['source_head_sha256']:
            raise ValueError('source head drift')
        original = torch.load(contract['source_head'], map_location='cpu', weights_only=False)
        head.load_state_dict(original['head'])
        optimizer.load_state_dict(original['optimizer'])
    planned = contract['updates']
    target = min(planned, step+limit) if limit else planned
    start_time = time.monotonic()
    teacher_z, teacher_y = teacher['train']['z'], teacher['train']['labels']
    while step < target:
        if budget.exhausted() or (run / 'STOP').exists():
            common.write_json(run / ('BUDGET_EXHAUSTED.json' if budget.exhausted() else 'PAUSE_REQUEST.json'),
                              {'stage': arm, 'step': step})
            break
        started = budget.clock()
        # Draw the same teacher indices in both arms; the intervention replaces
        # half the batch, preserving the matched teacher stream in the first half.
        indices = rng.integers(len(teacher_z), size=contract['batch'])
        z, labels = teacher_z[indices].copy(), teacher_y[indices].copy()
        if arm == 'student_state_correction':
            chosen = balanced_indices(rows, rng, contract['batch']//2)
            z[len(z)//2:] = correction['z'][chosen]
            labels[len(labels)//2:] = correction['labels'][chosen]
        else:
            balanced_indices(rows, rng, contract['batch']//2)  # matched RNG consumption
        optimizer.zero_grad(set_to_none=True)
        prediction = head(torch.from_numpy(z).to(device))
        target_u = torch.from_numpy(stats.normalize(labels)).to(device)
        loss = torch.nn.functional.smooth_l1_loss(prediction, target_u, beta=contract['beta'])
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite correction loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        step += 1
        budget.charge(arm, budget.clock()-started)
        if step % 25 == 0:
            common.write_json(run / 'heartbeat.json', {'status': 'RUNNING', 'stage': arm,
                         'step': step, 'updates_target': planned, 'loss': float(loss.detach()),
                         'updated_utc': common.now_utc()})
        if step % 250 == 0 or step == target:
            bridge.save_head(arm_run, head, optimizer, step, rng.bit_generator.state, 0,
                             {'stage': arm, 'comparison_digest': contract['digest']})
    bridge.save_head(arm_run, head, optimizer, step, rng.bit_generator.state, 0,
                     {'stage': arm, 'comparison_digest': contract['digest']})
    head.eval()
    result = {'status': 'COMPLETE' if step == planned else 'PARTIAL', 'arm': arm,
        'updates': step, 'updates_planned': planned, 'source_head': contract['source_head'],
        'teacher_train_metrics': bridge.evaluate_head(head, teacher_z, teacher_y, stats, device=device),
        'teacher_validation_metrics': bridge.evaluate_head(head, teacher['validation']['z'],
                        teacher['validation']['labels'], stats, device=device),
        'student_state_fit_metrics': bridge.evaluate_head(head, correction['z'],
                        correction['labels'], stats, device=device),
        'elapsed_seconds': time.monotonic()-start_time,
        'scientific_scope': 'offline fit, not closed-loop correction benefit'}
    common.write_json(arm_run / 'RESULT_CORRECTION.json', result)
    return result


def main(argv=None):
    args_list = list(sys.argv[1:] if argv is None else argv)
    if common.detach_entry('research.fte_followup.correction', args_list, DEFAULT_RUN):
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['cache', 'train'])
    parser.add_argument('--run', default=str(DEFAULT_RUN))
    parser.add_argument('--bridge-run', default=str(DEFAULT_BRIDGE))
    parser.add_argument('--label-run', default=str(DEFAULT_LABELS))
    parser.add_argument('--updates', type=int, default=1000)
    parser.add_argument('--cap-hours', type=float, default=1.)
    parser.add_argument('--user-note', required=True)
    args = parser.parse_args(args_list)
    if not 0 < args.updates <= 1000:
        raise SystemExit('conditional continuation budget is 1..1000 updates per arm')
    with common.worker_session(args.run, stage='correction-'+args.command, device='cuda'):
        contract = freeze(args.run, args.bridge_run, args.label_run, args.updates)
        budget = common.StageBudget(args.run, 'correction-'+args.command, args.cap_hours,
                                    contract['digest'], args.user_note, 'correction-'+args.command)
        if args.command == 'cache':
            cache(Path(args.run), contract, budget)
        else:
            for arm in contract['arms']:
                result = train_arm(args.run, contract, arm, budget)
                print(json.dumps(result), flush=True)
                if result['status'] != 'COMPLETE':
                    break
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
