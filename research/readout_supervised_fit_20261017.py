"""Bounded CPU inference on cached maps for eight immutable readout endpoints."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile

ENTRY = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
OUT = ROOT / 'reports/readout_supervised_fit_20261017'
PLAN = ROOT / 'plans/20261017_readout_supervised_fit'
OLD = ROOT / 'runs/readout_formal_pilot_20261017'
CACHE = ROOT / 'reports/readout_full_cost_20261017'
ART = ROOT / 'data/standalone_fte_20261017'
INPUTS = {}
COUNT = 0
BATCHES = 0
RESERVED = 0
ATTEMPTED_BATCHES = 0
CONTRACT_FILE = PLAN / 'CONTRACT_v3.json'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    bounded_bytes(path, (json.dumps(value, indent=2, allow_nan=False)+'\n').encode())


def bounded_bytes(path, data):
    current = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    terminal = Path(path).name in {'INCOMPLETE.json', 'INCOMPLETE_TIMEOUT.json', 'DISPATCH_RECEIPT.json'}
    limit = 64 * 1024**2 if terminal else 64 * 1024**2 - 4096
    if current + len(data) > limit:
        raise ValueError('Serialization would exceed output cap')
    with Path(path).open('xb') as f:
        f.write(data)
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) > 64 * 1024**2:
        raise ValueError('Post-write output cap')


def guard():
    if time.monotonic() - ENTRY >= 570:
        raise TimeoutError('570-second execution cap plus30-second conservative preparation charge')
    if RESERVED > 9344:
        raise ValueError('Window-endpoint inference cap')
    if (ROOT / 'STOP').exists() or (PLAN / 'STOP').exists():
        raise RuntimeError('User STOP')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) >= 64 * 1024**2:
        raise ValueError('64 MiB derived-output cap')


def pin(path, expected):
    guard()
    path = Path(path)
    h = digest(path)
    if h != expected:
        raise ValueError('Input identity mismatch: ' + str(path))
    INPUTS[str(path)] = h


def smooth_elements(prediction, target, beta=.02):
    import numpy as np
    diff = np.abs(prediction.astype(np.float64) - target.astype(np.float64))
    return np.where(diff < beta, .5 * diff**2 / beta, diff - .5 * beta)


def aggregate(prediction, normalized_target, physical_prediction, physical_target, trajectory):
    import numpy as np
    element = smooth_elements(prediction, normalized_target)
    distance = np.linalg.norm(physical_prediction.astype(np.float64) - physical_target.astype(np.float64), axis=-1)
    groups = []
    for episode in sorted(set(trajectory.tolist())):
        take = trajectory == episode
        groups.append(dict(trajectory=str(episode), windows=int(take.sum()),
                           normalized_smooth_l1=float(element[take].mean()),
                           physical_l2_mean_m=float(distance[take].mean()),
                           physical_first_lane_l2_mean_m=float(distance[take, 0].mean())))
    return dict(windows=len(prediction), trajectories=len(groups), action_elements=int(element.size),
                normalized_smooth_l1=float(element.sum() / element.size),
                equal_trajectory_normalized_smooth_l1=float(np.mean([g['normalized_smooth_l1'] for g in groups])),
                physical_l2_mean_m=float(distance.mean()),
                physical_first_lane_l2_mean_m=float(distance[:, 0].mean()),
                physical_lane_l2_mean_m=distance.mean(0).tolist()), groups


def csv_write(path, rows):
    buffer = io.StringIO(newline='')
    w = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    bounded_bytes(path, buffer.getvalue().encode())


def execute_with_deadline(command, timeout_s, log):
    # subprocess.run kills and waits for only this owned child on timeout.
    with Path(log).open('xb') as f:
        return subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                              timeout=timeout_s, check=False).returncode


def dispatch():
    if any((OUT / p).exists() for p in ('RESULT.json', 'INCOMPLETE.json', 'EXECUTION.log')):
        raise FileExistsError('Existing attempt; no automatic re-dispatch')
    started = time.monotonic()
    try:
        code = execute_with_deadline([sys.executable, '-u', '-B', str(Path(__file__).resolve()), 'worker'],
                                     max(.001, 570-(time.monotonic()-ENTRY)), OUT / 'EXECUTION.log')
        write(OUT / 'DISPATCH_RECEIPT.json', dict(child_exit_code=code, execution_wall_s=time.monotonic()-started,
              conservative_preparation_charge_s=30, charged_activity_s=30+time.monotonic()-ENTRY,
              activity_cap_s=600, zero_gpu=True))
        seal_terminal_outputs()
        if code:
            raise SystemExit(code)
    except subprocess.TimeoutExpired:
        write(OUT / 'INCOMPLETE_TIMEOUT.json', dict(status='INCOMPLETE', reason='owned child deadline exceeded',
              conservative_preparation_charge_s=30, charged_activity_s=30+time.monotonic()-ENTRY,
              completed_forward_count='UNKNOWN at forced deadline; inspect saved arrays/log, do not impute9344',
              reserved_window_upper_bound=9344, automatic_resume=False))
        seal_terminal_outputs()
        raise


def seal_terminal_outputs():
    # Only the parent calls this after the child and its stdout file are closed.
    files = {p.name: digest(p) for p in OUT.iterdir() if p.is_file() and p.name != 'FINAL_MANIFEST.json'}
    write(OUT / 'FINAL_MANIFEST.json', dict(files_sha256=files, excludes=['FINAL_MANIFEST.json self-hash'],
          sealed_after_child_exit_and_log_close=True))


def run():
    global COUNT, BATCHES, RESERVED, ATTEMPTED_BATCHES
    if (OUT / 'RESULT.json').exists() or (OUT / 'INCOMPLETE.json').exists():
        raise FileExistsError('Measurement already has a terminal outcome')
    c = read(CONTRACT_FILE)
    try:
        for name, expected in c['input_sha256'].items():
            pin(name, expected)
        import numpy as np
        import torch
        from research.readout_full_cost_20261017 import make_readout
        from research.skill_recovery import teacher_feature_bridge as bridge
        from research.readout_recovery_20261017 import tensor_hash
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_initialized():
            raise RuntimeError('CPU-only package must not initialize CUDA')
        metadata = read(ROOT / 'plans/20261017_readout_pilot_preparation/FULL_CACHE_CONTRACT.json')
        identities = read(ROOT / 'reports/readout_recovery_audit_20261017/NUMERICAL_IDENTITY.json')['checks']
        stats = bridge.ActionStats(read(ART / 'action_stats_6101.json'))
        if read(ART / 'head_config_6101.json')['head']['hidden'] != 256:
            raise ValueError('Head configuration differs from original shared training constructor')
        base_contract_sha = digest(OLD / 'CONTRACT_FROZEN.json')
        base_aux = {}
        output_arrays = []
        direct_sums = {}
        parameter_counts = {}
        for origin in ('task', 'random42001'):
            models = {}
            for kind in ('GAP', 'spatial'):
                for seed in (6101, 6102):
                    guard()
                    name = f'{origin}_{kind}_seed{seed}'
                    folder = OLD / 'models' / name
                    ptr = read(folder / 'CHECKPOINT.json')
                    payload = torch.load(folder / ptr['current'], map_location='cpu', weights_only=False)
                    if payload['update'] != 3000 or payload['contract_sha256'] != base_contract_sha or payload['model_name'] != name:
                        raise ValueError('Endpoint contract/name/update mismatch')
                    readout = make_readout(kind).cpu().float().eval()
                    head = bridge.build_head(266, read(ART / 'head_config_6101.json')).cpu().float().eval()
                    readout.load_state_dict(payload['readout'], strict=True)
                    head.load_state_dict(payload['head'], strict=True)
                    expected = next(v['identity'] for v in identities if (v['origin'], v['readout'], v['seed']) == (origin, kind, seed))
                    if tensor_hash(readout.state_dict()) != expected['readout_tensor_sha256'] or tensor_hash(head.state_dict()) != expected['head_tensor_sha256']:
                        raise ValueError('Endpoint tensor identity mismatch')
                    for p in (*readout.parameters(), *head.parameters()):
                        p.requires_grad_(False)
                    models[name] = (readout, head)
                    parameter_counts[name] = sum(p.numel() for m in (readout, head) for p in m.parameters())
                    del payload
            normal = torch.nn.LayerNorm(64, elementwise_affine=False, eps=1e-5).cpu().float().eval()
            for split, count, trajectories in (('train', 945, 24), ('validation', 223, 4)):
                guard()
                windows = metadata[split + '_windows']
                if len(windows) != count:
                    raise ValueError('Window identity count')
                trajectory = np.array([str(w['episode_id']) for w in windows])
                anchors = np.array([w['anchor'] for w in windows], dtype=np.int64)
                if len(set(trajectory.tolist())) != trajectories:
                    raise ValueError('Trajectory count')
                path = CACHE / f'{origin}_{split}_backbone_cache.npz'
                with np.load(path, allow_pickle=False) as z:
                    states, labels = z['states'].copy(), z['labels'].copy()
                if states.shape != (count, 2, 5) or labels.shape != (count, 6, 2) or states.dtype != np.float32 or labels.dtype != np.float32:
                    raise ValueError('Auxiliary cache shape')
                if not np.isfinite(states).all() or not np.isfinite(labels).all():
                    raise ValueError('Nonfinite auxiliary input')
                for i, window in enumerate(windows):
                    if i % 64 == 0:
                        guard()
                    # The original cache exporter appended maps/states/labels in
                    # this exact frozen window order; independently join labels.
                    action_file = Path(window['folder']) / 'action_xy.npy'
                    source_actions = np.load(action_file, mmap_mode='r', allow_pickle=False)
                    expected_label = np.asarray(source_actions[window['anchor']:window['anchor']+6], dtype=np.float32)
                    if not np.array_equal(labels[i], expected_label):
                        raise ValueError('Cache row-to-window label alignment differs')
                    del source_actions
                if split not in base_aux:
                    base_aux[split] = (states.copy(), labels.copy())
                elif not all(np.array_equal(a, b) for a, b in zip(base_aux[split], (states, labels))):
                    raise ValueError('Task/random supervision or joints differ')
                target = stats.normalize(labels).astype(np.float32)
                predictions = {name: np.empty((count, 6, 2), dtype=np.float32) for name in models}
                # Stream compressed map batches; no full 380MB tensor or scratch extraction.
                with zipfile.ZipFile(path) as archive, archive.open('maps.npy') as stream:
                    version = np.lib.format.read_magic(stream)
                    if version != (1, 0):
                        raise ValueError('Unexpected NPY format')
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                    if shape != (count, 4, 512, 7, 7) or fortran or dtype != np.dtype('float32'):
                        raise ValueError('Map stream shape/dtype/order')
                    width = 4 * 512 * 7 * 7
                    for start in range(0, count, 4):
                        guard()
                        end = min(start + 4, count)
                        data = stream.read((end - start) * width * 4)
                        fmap = np.frombuffer(data, dtype=np.float32).copy().reshape(end-start, 4, 512, 7, 7)
                        if not np.isfinite(fmap).all():
                            raise ValueError('Nonfinite cached maps')
                        x = torch.from_numpy(fmap).reshape(-1, 512, 7, 7)
                        state = torch.from_numpy(states[start:end])
                        truth = torch.from_numpy(target[start:end])
                        with torch.inference_mode():
                            for name, (readout, head) in models.items():
                                guard()
                                if RESERVED + end - start > 9344:
                                    raise ValueError('Inference cap before forward')
                                RESERVED += end - start
                                ATTEMPTED_BATCHES += 1
                                features = normal(readout(x)).reshape(end-start, 2, 128)
                                prediction = head(torch.cat([state, features], dim=-1).flatten(1))
                                if tuple(prediction.shape) != (end-start, 6, 2) or prediction.dtype != torch.float32:
                                    raise ValueError('Exact H6 XY prediction shape/dtype required')
                                if not torch.isfinite(prediction).all():
                                    raise ValueError('Nonfinite prediction')
                                COUNT += end - start
                                BATCHES += 1
                                predictions[name][start:end] = prediction.numpy()
                                loss_sum = torch.nn.functional.smooth_l1_loss(prediction, truth, beta=.02, reduction='none').double().sum().item()
                                direct_sums[name+'|'+split] = direct_sums.get(name+'|'+split, 0.) + loss_sum
                        print(json.dumps(dict(origin=origin, split=split, windows_done=end, total_inferences=COUNT)), flush=True) if end == count else None
                    if stream.read(1):
                        raise ValueError('Unexpected trailing map data')
                for name, predicted in predictions.items():
                    physical = stats.unnormalize(predicted).astype(np.float32)
                    file = OUT / (name + '_' + split + '.npz')
                    buffer = io.BytesIO()
                    np.savez_compressed(buffer, prediction_normalized=predicted, target_normalized=target,
                                            prediction_physical_m=physical, target_physical_m=labels,
                                            trajectory=trajectory, anchor=anchors)
                    bounded_bytes(file, buffer.getvalue())
                    output_arrays.append(dict(model=name, split=split, path=file.name, sha256=digest(file)))
                del states, labels, target, predictions
            del models
        if COUNT != 9344:
            raise ValueError('Incomplete inference grid')
        # Independent formula and saved-array pass; no second model forward.
        aggregates, group_rows, lane_rows = [], [], []
        for item in output_arrays:
            guard()
            file = OUT / item['path']
            if digest(file) != item['sha256']:
                raise ValueError('Saved output drift')
            with np.load(file, allow_pickle=False) as z:
                a, groups = aggregate(z['prediction_normalized'], z['target_normalized'],
                                      z['prediction_physical_m'], z['target_physical_m'], z['trajectory'])
            measured = direct_sums[item['model']+'|'+item['split']] / a['action_elements']
            if abs(measured - a['normalized_smooth_l1']) > 1e-7:
                raise ValueError('Independent saved-array aggregate mismatch')
            a.update(model=item['model'], split=item['split'], direct_torch_smooth_l1=measured)
            aggregates.append(a)
            group_rows.extend(dict(model=item['model'], split=item['split'], **g) for g in groups)
            lane_rows.extend(dict(model=item['model'], split=item['split'], lane=i,
                                  physical_l2_mean_m=v) for i, v in enumerate(a['physical_lane_l2_mean_m']))
        lookup = {(v['model'], v['split']): v for v in aggregates}
        differences, paired_groups, heterogeneity = [], [], []
        group_lookup = {(g['model'], g['split'], g['trajectory']): g for g in group_rows}
        for split in ('train', 'validation'):
            comparisons = []
            for origin in ('task', 'random42001'):
                for kind in ('GAP', 'spatial'):
                    comparisons.append((f'{origin}_{kind}_seed6102', f'{origin}_{kind}_seed6101', '6102_minus_6101'))
                for seed in (6101, 6102):
                    comparisons.append((f'{origin}_spatial_seed{seed}', f'{origin}_GAP_seed{seed}', 'spatial_minus_GAP'))
            for left, right, label in comparisons:
                l, r = lookup[left, split], lookup[right, split]
                differences.append(dict(split=split, comparison=label, left=left, right=right,
                    normalized_smooth_l1=l['normalized_smooth_l1']-r['normalized_smooth_l1'],
                    physical_l2_mean_m=l['physical_l2_mean_m']-r['physical_l2_mean_m']))
                paired = []
                for trajectory in sorted(g['trajectory'] for g in group_rows if g['model']==left and g['split']==split):
                    lg, rg = group_lookup[left, split, trajectory], group_lookup[right, split, trajectory]
                    if lg['windows'] != rg['windows']:
                        raise ValueError('Paired trajectory window counts differ')
                    delta = lg['normalized_smooth_l1']-rg['normalized_smooth_l1']
                    paired.append(delta)
                    paired_groups.append(dict(split=split, comparison=label, left=left, right=right,
                        trajectory=trajectory, windows=lg['windows'], normalized_smooth_l1_difference=delta,
                        physical_l2_difference_m=lg['physical_l2_mean_m']-rg['physical_l2_mean_m'],
                        physical_first_lane_l2_difference_m=lg['physical_first_lane_l2_mean_m']-rg['physical_first_lane_l2_mean_m']))
                heterogeneity.append(dict(split=split, comparison=label, left=left, right=right,
                    trajectories=len(paired), min_difference=min(paired), max_difference=max(paired),
                    population_std_difference=float(np.std(paired)), negative=sum(v<0 for v in paired),
                    zero=sum(v==0 for v in paired), positive=sum(v>0 for v in paired)))
        csv_write(OUT / 'PER_TRAJECTORY.csv', group_rows)
        csv_write(OUT / 'PER_LANE.csv', lane_rows)
        csv_write(OUT / 'FIXED_COMPARISONS.csv', differences)
        csv_write(OUT / 'PAIRED_TRAJECTORY_DIFFS.csv', paired_groups)
        # Inputs checked before use and again after inference, no model rerun.
        for name, expected in c['input_sha256'].items():
            pin(name, expected)
        guard()
        write(OUT / 'INPUT_SHA256.json', INPUTS)
        result = dict(status='COMPLETE', device='cpu', dtype='float32', inference_mode=True,
                      window_endpoint_inferences=COUNT, endpoint_batch_calls=BATCHES,
                      reserved_window_endpoint_inferences=RESERVED, attempted_endpoint_batch_calls=ATTEMPTED_BATCHES,
                      backbone_forward_calls=0, optimizer_updates=0, physics=0, renders=0, teacher_queries=0, new_roots=0,
                      elapsed_s=time.monotonic()-ENTRY, contract_sha256=digest(CONTRACT_FILE),
                      normalized_metric='SmoothL1 beta0.02, reduction mean over all actual scalar action elements',
                      physical_metric='XY action-label residual L2 in meters, not tracking or object error',
                      parameter_counts=parameter_counts, aggregates=aggregates, fixed_differences=differences,
                      paired_trajectory_heterogeneity=heterogeneity,
                      saved_array_recomputation_pass=True, outputs=output_arrays,
                      cuda_initialized=torch.cuda.is_initialized(),
                      limitations=['fixed endpoints, demonstration windows only', 'validation has4 trajectories',
                                   'CPU FP32 inference is not bitwise CUDA-serving replication',
                                   'cached preprocessed states/maps; no new online preprocessing equivalence test',
                                   'no model selection, no causality or independent-control claim'])
        write(OUT / 'RESULT.json', result)
        print(json.dumps(dict(status='COMPLETE', window_endpoint_inferences=COUNT, elapsed_s=result['elapsed_s']), indent=2))
    except BaseException as error:
        write(OUT / 'INCOMPLETE.json', dict(status='INCOMPLETE', error_type=type(error).__name__, error=str(error),
                                          elapsed_s=time.monotonic()-ENTRY, window_endpoint_inferences=COUNT,
                                          reserved_window_endpoint_inferences=RESERVED,
                                          endpoint_batch_calls=BATCHES, attempted_endpoint_batch_calls=ATTEMPTED_BATCHES,
                                          no_budget_extension=True))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'worker'])
    command = parser.parse_args().command
    dispatch() if command == 'run' else run()
