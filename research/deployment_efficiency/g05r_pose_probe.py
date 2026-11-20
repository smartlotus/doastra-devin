"""G05R Phase-5 pose probe: does the pooled visual representation carry pose?

The integrated plan makes redesign candidate (b) - replace global pooling with
spatial tokens - conditional on one measurement:

    the pooled representation recovers xy but has lost yaw (sin/cos)

This tool measures exactly that. It takes an image feature (the student's 512-d
ResNet18 global-pooled output, per camera), fits ridge regressions on *train*
episodes and scores them on *validation* episodes:

* ``xy``   - target ``(block_x - target_x, block_y - target_y)``
* ``yaw``  - target ``(sin(dYaw), cos(dYaw))``

Both use the same features and the same estimator, so the comparison is
like-for-like. A shuffled-target control runs through the identical pipeline: if
it does not come out at ~0, the pipeline is leaking and the real numbers mean
nothing.

The decision thresholds below are pre-registered in this file (written before the
first run; the tool hash is recorded in the report). Like every other diagnostic
here, a fired trigger only *permits* considering a candidate - it never selects
one, and the measurement rounds still come first.

Run (needs a GPU and its own authorization):
    python -B research/deployment_efficiency/g05r_pose_probe.py \
        --checkpoint runs/g05_bc_only_seed5101_65eab85e9e4a/checkpoints/step_005000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

DATASET = ROOT / 'runs/campaign_20260906_133552_3b44e6f2/expert_collection/dataset.json'
PROTOCOL = ROOT / 'reports/deployment_direction_20261004/G05R_PROTOCOL.json'
OUT = ROOT / 'reports/deployment_direction_20261004/G05R_POSE_PROBE.json'
DEFAULT_CHECKPOINT = ROOT / 'runs/g05_bc_only_seed5101_65eab85e9e4a/checkpoints/step_005000'
CAMERAS = ('cam_top', 'cam_side')

#: Pre-registered decision rule for candidate (b). Frozen on first write.
TRIGGER_RULE = {
    'rule': 'candidate (b) opens only when xy is recoverable and yaw is not',
    'xy_r2_min': 0.50,
    'yaw_r2_max': 0.20,
    'shuffled_control_r2_max': 0.05,
    'note': 'the control must pass before the other two numbers are read at all',
}
RIDGE_ALPHA = 1.0
MAX_TRAIN_FRAMES = 1500
MAX_EVAL_FRAMES = 600
RESIZE = 224


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def pose_targets(block_xy, target_xy, block_yaw, target_yaw):
    import numpy as np
    delta = np.asarray(block_yaw, dtype=np.float64) - np.asarray(target_yaw, dtype=np.float64)
    xy = np.asarray(block_xy, dtype=np.float64) - np.asarray(target_xy, dtype=np.float64)
    return xy, np.stack([np.sin(delta), np.cos(delta)], axis=1)


def collect(dataset, split, *, limit):
    """Frames of one split, deterministically strided, with their pose labels."""
    import numpy as np
    rows = [row for row in dataset['episodes'] if row['split'] == split]
    frames, labels = [], []
    for row in rows:
        with np.load(row['path'], allow_pickle=True) as payload:
            images = {camera: np.asarray(payload[camera]) for camera in CAMERAS}
            xy, yaw = pose_targets(payload['block_xy'], payload['target_xy'],
                                   payload['block_yaw'], payload['target_yaw'])
            for index in range(len(xy)):
                frames.append((row['id'], index))
                labels.append(np.concatenate([xy[index], yaw[index]]))
                if len(frames) >= limit:
                    break
        if len(frames) >= limit:
            break
    return rows, frames, np.asarray(labels, dtype=np.float64)


def features_for(model, contract, dataset, frames, *, device, batch=16):
    """The student's pooled per-camera features for the requested frames."""
    import numpy as np
    import torch
    index = {row['id']: row for row in dataset['episodes']}
    loaded = {}
    out = {camera: [] for camera in CAMERAS}
    with torch.inference_mode():
        for start in range(0, len(frames), batch):
            block = frames[start:start + batch]
            tensors = {camera: [] for camera in CAMERAS}
            for episode_id, position in block:
                row = index[episode_id]
                if episode_id not in loaded:
                    with np.load(row['path'], allow_pickle=True) as payload:
                        loaded[episode_id] = {
                            camera: np.asarray(payload[camera]) for camera in CAMERAS}
                for camera in CAMERAS:
                    tensors[camera].append(loaded[episode_id][camera][position])
            for camera in CAMERAS:
                raw = np.stack(tensors[camera]).astype(np.float32) / 255.0
                tensor = torch.from_numpy(np.ascontiguousarray(
                    raw.transpose(0, 3, 1, 2))).to(device)
                normalized = contract.normalize_images(camera, tensor)
                out[camera].append(model.backbone(normalized).float().cpu().numpy())
            if len(loaded) > 8:  # keep the decoded-image cache bounded
                loaded.clear()
    return {camera: np.concatenate(blocks, axis=0) for camera, blocks in out.items()}


def ridge_r2(train_x, train_y, eval_x, eval_y, *, alpha=RIDGE_ALPHA):
    """Closed-form ridge, standardised on the training split, scored by R^2."""
    import numpy as np
    mean = train_x.mean(axis=0, keepdims=True)
    scale = train_x.std(axis=0, keepdims=True)
    scale[scale == 0] = 1.0
    train_z = (train_x - mean) / scale
    eval_z = (eval_x - mean) / scale
    gram = train_z.T @ train_z + alpha * np.eye(train_z.shape[1])
    weights = np.linalg.solve(gram, train_z.T @ train_y)
    prediction = eval_z @ weights
    residual = ((eval_y - prediction) ** 2).sum()
    total = ((eval_y - eval_y.mean(axis=0, keepdims=True)) ** 2).sum()
    return float(1.0 - residual / total), weights


def probe(model, contract, dataset, *, device, limit_train=MAX_TRAIN_FRAMES,
          limit_eval=MAX_EVAL_FRAMES, shuffled_control=True, seed=20261005):
    import numpy as np
    _train_rows, train_frames, train_labels = collect(dataset, 'train', limit=limit_train)
    _eval_rows, eval_frames, eval_labels = collect(dataset, 'validation', limit=limit_eval)
    train_feats = features_for(model, contract, dataset, train_frames, device=device)
    eval_feats = features_for(model, contract, dataset, eval_frames, device=device)

    report = {'frames': {'train': len(train_frames), 'eval': len(eval_frames)},
              'feature_dim': {camera: int(train_feats[camera].shape[1]) for camera in CAMERAS},
              'estimator': {'kind': 'ridge', 'alpha': RIDGE_ALPHA,
                            'standardised_on': 'train split'},
              'per_camera': {}}
    for camera in CAMERAS:
        train_x, eval_x = train_feats[camera], eval_feats[camera]
        xy_r2, _ = ridge_r2(train_x, train_labels[:, :2], eval_x, eval_labels[:, :2])
        yaw_r2, _ = ridge_r2(train_x, train_labels[:, 2:], eval_x, eval_labels[:, 2:])
        entry = {'xy_r2': xy_r2, 'yaw_r2': yaw_r2,
                 'xy_recoverable': bool(xy_r2 >= TRIGGER_RULE['xy_r2_min']),
                 'yaw_lost': bool(yaw_r2 <= TRIGGER_RULE['yaw_r2_max'])}
        if shuffled_control:
            generator = np.random.default_rng(seed)
            shuffled_train = train_labels[generator.permutation(len(train_labels))]
            control_xy, _ = ridge_r2(train_x, shuffled_train[:, :2], eval_x,
                                     eval_labels[:, :2])
            control_yaw, _ = ridge_r2(train_x, shuffled_train[:, 2:], eval_x,
                                      eval_labels[:, 2:])
            entry['shuffled_control'] = {'xy_r2': control_xy, 'yaw_r2': control_yaw,
                                        'passes': bool(max(control_xy, control_yaw)
                                                       <= TRIGGER_RULE[
                                                           'shuffled_control_r2_max'])}
        report['per_camera'][camera] = entry
    return report


def require_authorization(run, digest, *, device):
    """The GPU path needs a user decision; the CPU path does not.

    Returns a refusal message, or None when the probe may proceed. Kept as a
    function rather than inline in ``main`` so the gate is testable in-process.
    """
    if device != 'cuda':
        return None
    auth_path = Path(run) / 'authorization.json'
    if not auth_path.is_file():
        return (f'REFUSED: no authorization at {auth_path}\n'
                f'This probe runs the vision backbone on a GPU. It needs a structured '
                f'authorization bound to protocol digest {digest} with '
                f"authorized_actions containing 'pose-linear-probe'.")
    from research.deployment_efficiency import execution
    try:
        execution.check_authorization(json.loads(auth_path.read_text(encoding='utf-8-sig')),
                                      action='pose-linear-probe',
                                      protocol_digest=digest, run_root=run)
    except PermissionError as error:
        return f'REFUSED: {error}'
    return None


def main(argv=None):
    from research.deployment_efficiency import g05_protocol as protocol_mod
    from research.deployment_efficiency import g05_student as student_mod
    from research.deployment_efficiency.g05_contract import NormalizationContract

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    parser.add_argument('--protocol', default=str(PROTOCOL))
    parser.add_argument('--dataset', default=str(DATASET))
    parser.add_argument('--run', default=None, help='run directory holding authorization.json')
    parser.add_argument('--out', default=str(OUT))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--limit-train', type=int, default=MAX_TRAIN_FRAMES)
    parser.add_argument('--limit-eval', type=int, default=MAX_EVAL_FRAMES)
    args = parser.parse_args(argv)

    protocol = protocol_mod.load_protocol(args.protocol)
    digest = protocol_mod.protocol_digest(protocol)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise SystemExit(f'no checkpoint at {checkpoint}')
    if not Path(args.dataset).is_file():
        raise SystemExit(f'no dataset at {args.dataset}')

    run = Path(args.run) if args.run else ROOT / 'runs/g05r_pose_probe'
    refusal = require_authorization(run, digest, device=args.device)
    if refusal:
        print(refusal, file=sys.stderr)
        return 6

    import torch
    dataset = json.loads(Path(args.dataset).read_text(encoding='utf-8-sig'))
    contract = NormalizationContract.from_protocol(protocol)
    model = student_mod.build_student(protocol['student'], contract, device=args.device)
    student_mod.load_checkpoint(checkpoint, model)
    model.eval()
    started = time.monotonic()
    report = probe(model, contract, dataset, device=args.device,
                   limit_train=args.limit_train, limit_eval=args.limit_eval)
    report.update({
        'schema': 'g05r-pose-probe-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'protocol_id': protocol['protocol_id'], 'protocol_digest': digest,
        'checkpoint': str(checkpoint),
        'dataset': str(Path(args.dataset).relative_to(ROOT).as_posix()),
        'device': args.device, 'elapsed_seconds': round(time.monotonic() - started, 2),
        'trigger_rule': TRIGGER_RULE,
        'tool': {'path': 'research/deployment_efficiency/g05r_pose_probe.py',
                 'sha256': sha256_file(Path(__file__).resolve())},
        'targets': {'xy': 'block_xy - target_xy', 'yaw': '(sin, cos) of block_yaw - target_yaw'},
        'interpretation_bounds': (
            'a probe reads what the frozen features already contain; it does not say a '
            'spatial encoder would help, only whether the pooled one has dropped yaw. '
            'Candidate (b) additionally requires the pose probe to pass its control.'),
    })
    best = None
    for camera, entry in report['per_camera'].items():
        control_ok = (entry.get('shuffled_control') or {}).get('passes')
        fired = bool(entry['xy_recoverable'] and entry['yaw_lost'] and control_ok)
        entry['candidate_b_trigger_fired'] = fired
        best = fired if best is None else (best or fired)
    report['verdict'] = {'candidate_b_trigger_fired': bool(best),
                         'rule': TRIGGER_RULE['rule']}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'out': str(out), 'per_camera': {
        camera: {'xy_r2': round(entry['xy_r2'], 4), 'yaw_r2': round(entry['yaw_r2'], 4),
                 'control': (entry.get('shuffled_control') or {}).get('passes'),
                 'trigger': entry['candidate_b_trigger_fired']}
        for camera, entry in report['per_camera'].items()},
        'verdict': report['verdict']}, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
