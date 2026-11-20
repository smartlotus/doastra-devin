"""Mechanism probe: the diagnostics that decide the next training investment.

Output: one merged ``MECHANISM_PROBE.json`` (schema ``skill-recovery-probe-v1``)
plus nothing else - no audit framework. Unmeasured fields stay ``null``; a
``null`` is never rewritten to 0 and a re-run only fills the sections it
actually measured.

Sections and their cost:

* ``input`` (CPU ok)   - raw / teacher-normalized / ImageNet-normalized pixel
  quantiles over up to 512 train windows; conv1 activation quantiles under
  both normalizations; the backbone's BatchNorm running statistics;
  BN-batch-vs-running divergence and a train-only BN recalibration with
  dropout held OFF throughout (the two factors stay separated);
* ``representation`` (CPU ok) - episode-held-out ridge probes from the frozen
  student's GAP features and from the layer4 spatial layout (channel-mean
  7x7) to relative block-target xy and *signed* yaw sin/cos, with a shuffled
  label control. A low score means low linear readability, nothing stronger;
* ``microfit`` (GPU)   - the 4 fixed training trajectories, <=400 updates,
  old and/or R-BC student, plus closed-loop rollouts from those episodes'
  training initial states (their own registered reset seeds);
* ``teacher_divergence`` (GPU) - 64 train windows x 4 teacher samples:
  within-state teacher spread, teacher-expert and student-teacher disagreement
  on the executed lanes, all in physical mm; raw samples kept as NPZ.

Range corrections baked in (per the recovery plan): labels use the signed yaw
difference, not the absolute ``yaw_error_deg``; the input probe measures the
real material the current 40 train IDs produce; BN statistics come from train
frames only. GPU sections require an authorization bound to this run
(``--cap-hours`` / ``--user-note``); CPU sections do not.

Training-window observations for the teacher are *regenerated* by resetting
the simulator with the episode's registered seed and replaying the expert
action prefix - the same simulator and seeds that produced the expert data,
so the window's visual content is reproduced exactly.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

BUNDLE_PATH = ROOT / 'runs/g05_data_bundle/bundle.json'
PROTOCOL_PATH = ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json'
DEFAULT_OUT = ROOT / 'reports/skill_recovery_20261006/MECHANISM_PROBE.json'
PROBE_ACTIONS = 'probe-gpu'
MICROFIT_UPDATES = 400
TEACHER_WINDOWS = 64
TEACHER_SAMPLES_PER_WINDOW = 4
STATE_NAMES = ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')

QUANTILE_POINTS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def write_json(path, payload):
    from research.skill_recovery.common import write_json as write
    write(path, payload)


def read_json(path):
    from research.skill_recovery.common import read_json as read
    return read(path)


#: Per-batch cap on stored values for quantile estimation. Even-stride
#: subsampling keeps the quantiles accurate while the memory stays bounded;
#: at 512 windows the full accumulation would hold several GB and has been
#: observed to crash the Windows CPU runtime.
QUANTILE_SAMPLE_CAP = 100_000


def _subsample(flat_array, cap=QUANTILE_SAMPLE_CAP):
    import numpy as np
    flat = np.asarray(flat_array).reshape(-1)
    if flat.size <= cap:
        return flat
    stride = max(1, flat.size // cap)
    return flat[::stride]


def quantiles(values):
    import numpy as np
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        return None
    return {**{f'p{int(point * 100)}': float(np.quantile(array, point))
               for point in QUANTILE_POINTS},
            'mean': float(array.mean()), 'std': float(array.std()),
            'samples': int(array.size)}


def stratified_windows(pool, max_windows):
    """Evenly spaced deterministic subsample preserving coverage order."""
    if len(pool) <= max_windows:
        return list(pool)
    import numpy as np
    keep = np.linspace(0, len(pool) - 1, max_windows).round().astype(int)
    return [pool[index] for index in sorted(set(keep.tolist()))]


def episode_labels(dataset_rows, episode_id):
    """Per-frame labels from the expert NPZ: relative xy and signed yaw sin/cos."""
    import numpy as np
    row = dataset_rows[episode_id]
    with np.load(row['path'], allow_pickle=True) as payload:
        block_xy = np.asarray(payload['block_xy'], dtype=np.float64)
        target_xy = np.asarray(payload['target_xy'], dtype=np.float64)
        block_yaw = np.asarray(payload['block_yaw'], dtype=np.float64)
        target_yaw = np.asarray(payload['target_yaw'], dtype=np.float64)
    relative_xy = block_xy - target_xy
    yaw_signed = np.array([math.atan2(math.sin(b - t), math.cos(b - t))
                           for b, t in zip(block_yaw, target_yaw)])
    return {'relative_xy': relative_xy,
            'yaw_sin': np.sin(yaw_signed), 'yaw_cos': np.cos(yaw_signed)}


def _old_student(*, trained=True):
    """The frozen student under its teacher contract.

    ``trained=True`` loads the amended BC seed-5101 best checkpoint: the BN
    statistics and the feature spaces the probes measure must be the ones the
    *deployed* student actually carries, not a fresh random initialization.
    """
    from research.deployment_efficiency.g05_contract import NormalizationContract
    from research.deployment_efficiency.g05_protocol import load_protocol
    from research.deployment_efficiency.g05_student import build_student, \
        load_checkpoint
    protocol = load_protocol(PROTOCOL_PATH)
    contract = NormalizationContract.from_protocol(protocol)
    model = build_student(protocol['student'], contract, device='cpu')
    if trained:
        from research.skill_recovery.rollout import resolve_old_bc_checkpoint
        load_checkpoint(resolve_old_bc_checkpoint(), model)
    model.eval()
    return protocol, contract, model


def _old_model_batch(contract, batch, device='cpu'):
    """The old student's input contract: teacher-normalized images, current-frame state."""
    import torch
    images = {camera: contract.normalize_images(camera, tensor.to(device))
              for camera, tensor in batch['images'].items()}
    state = contract.normalize_state(batch['states_raw'][:, 1].to(device))
    return {'images': images, 'state': state}


# ------------------------------------------------------------- input probe

def _set_bn_only(model, training):
    """Switch ONLY the BatchNorm statistic source.

    Every BatchNorm2d anywhere in ``model`` is set to ``training``; dropout and
    every other stochastic module keep their current mode. This is the fix for
    F01: the 2026-10-06 probe changed BN modes and then measured through a
    function that called ``model.eval()`` on entry, resetting BN to running
    statistics so both branches measured the same mode.
    """
    import torch
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.train(training)


class _BNModeHooks:
    """Forward pre-hooks recording every BatchNorm2d's training flag.

    The hook records are the evidence that the two branches really compared
    the two statistic sources - the plan's success criterion for the probe
    fix ("hook证明真正比较了两种BN模式"). One forward through a ResNet18
    backbone touches every BN module, so counts are per BN-module observation.
    """

    def __init__(self, model):
        import torch
        self.records = []
        self.total = 0
        self._handles = []
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                self._handles.append(module.register_forward_pre_hook(
                    self._make_hook(name, module)))

    def _make_hook(self, name, module):
        def hook(_module, _args):
            self.records.append((name, bool(module.training)))
        return hook

    def take(self):
        """Consume the records since the last call; aggregate per branch."""
        batch = self.records
        self.records = []
        self.total += len(batch)
        return {'bn_eval_observations': sum(1 for _n, training in batch
                                            if not training),
                'bn_batch_observations': sum(1 for _n, training in batch
                                             if training),
                'observations': len(batch)}

    def summary(self):
        return {'total_bn_observations': self.total}

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []


def probe_input(*, max_windows=512, device='cpu', calibration_batches=32):
    """Input/BN diagnostics on the frozen student under its teacher contract."""
    import numpy as np
    import torch
    from research.skill_recovery import common

    torch.manual_seed(0)
    bundle = common.load_bundle(BUNDLE_PATH)
    protocol, contract, model = _old_student()
    model = model.to(device)
    backbone = model.backbone
    pool = stratified_windows(
        common.window_pool(bundle, bundle['train_ids'],
                           include_first_frame_repeat=False), max_windows)
    dataset = common.RecoveryWindowDataset(bundle, bundle['train_ids'], pool)

    from research.skill_recovery.spatial_student import IMAGENET_MEAN, IMAGENET_STD
    imagenet_mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    imagenet_std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)

    teacher_flat, imagenet_flat = [], []
    conv1_teacher_flat, conv1_imagenet_flat = [], []
    raw_by_camera = {'cam_top': [], 'cam_side': []}
    backbone.eval()
    import gc
    with torch.inference_mode():
        for start in range(0, len(pool), 8):
            if (start // 8) % 16 == 0:
                print(f'[input probe] batch {start // 8}/{(len(pool) + 7) // 8}',
                      file=sys.stderr, flush=True)
                gc.collect()  # the Windows CPU runtime fragments across batches
            batch = dataset.build_batch(pool[start:start + 8], device)
            for camera in ('cam_top', 'cam_side'):
                images = batch['images'][camera]
                raw_by_camera[camera].append(
                    _subsample(images.cpu().numpy()))
                teacher_images = contract.normalize_images(camera, images)
                teacher_flat.append(_subsample(teacher_images.cpu().numpy()))
                imagenet_images = (images - imagenet_mean) / (imagenet_std + 1e-8)
                imagenet_flat.append(_subsample(imagenet_images.cpu().numpy()))
                for store, block in ((conv1_teacher_flat, teacher_images),
                                     (conv1_imagenet_flat, imagenet_images)):
                    n = block.shape[0]
                    flat = block.reshape(n * 2, 3, 224, 224)
                    activated = backbone.relu(backbone.bn1(backbone.conv1(flat)))
                    store.append(_subsample(activated.cpu().numpy()))

    bn_summary = []
    for name, module in backbone.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            bn_summary.append({
                'layer': name,
                'num_features': int(module.num_features),
                'running_mean_abs_mean': float(module.running_mean.abs().mean()),
                'running_var_min': float(module.running_var.min()),
                'running_var_max': float(module.running_var.max()),
                'running_var_mean': float(module.running_var.mean()),
            })

    result = {
        'windows': len(pool),
        'episodes': len({episode for episode, _anchor in pool}),
        'teacher_normalized_quantiles': quantiles(np.concatenate(teacher_flat)),
        'imagenet_normalized_quantiles': quantiles(np.concatenate(imagenet_flat)),
        'conv1_activation_quantiles': {
            'teacher_normalized_input': quantiles(np.concatenate(conv1_teacher_flat)),
            'imagenet_normalized_input': quantiles(
                np.concatenate(conv1_imagenet_flat)),
        },
        'bn_running_stats': bn_summary,
        'bn_train_eval_gap': None,
        'note': 'all BN work uses train frames only; dropout is disabled for every '
                'BN measurement so the two factors stay separated',
    }

    # per-camera raw quantiles (kept separate: the two cameras differ)
    per_camera = {camera: quantiles(np.concatenate(blocks))
                  for camera, blocks in raw_by_camera.items()}
    result['raw_image_quantiles'] = per_camera

    # ---- BN batch-vs-running divergence and train-only recalibration --------
    probe_windows = pool[:64]
    probe_dataset = common.RecoveryWindowDataset(bundle, bundle['train_ids'],
                                                 probe_windows)
    calibration_dataset = dataset  # full probe pool, train frames only

    def executed_metrics():
        """Metrics for the probe windows under whatever mode the caller set.

        This function must NOT touch ``model.train()``/``model.eval()``: the
        2026-10-06 version called ``model.eval()`` on entry, which silently
        reset the BN modules the caller had just switched to batch statistics,
        so both "modes" measured the same thing (F01). Mode control now lives
        entirely with the caller; the BN forward hooks below prove which
        statistic source every forward actually used.
        """
        predictions, experts, masks = [], [], []
        with torch.inference_mode():
            for start in range(0, len(probe_windows), 8):
                batch = probe_dataset.build_batch(probe_windows[start:start + 8],
                                                  device)
                prediction = model.forward(_old_model_batch(contract, batch, device))
                predictions.append(prediction[:, :6].detach().cpu().numpy())
                experts.append(batch['expert_actions'][:, :6].numpy())
                masks.append(batch['action_mask'][:, :6].numpy())
        from research.skill_recovery.common import action_error_metrics
        metrics = action_error_metrics(np.concatenate(predictions),
                                       np.concatenate(experts),
                                       np.concatenate(masks))
        return metrics

    def snapshot_bn_buffers():
        return {name: {key: value.clone() for key, value in module.state_dict().items()}
                for name, module in model.named_modules()
                if isinstance(module, torch.nn.BatchNorm2d)}

    def restore_bn_buffers(snapshot):
        for name, module in model.named_modules():
            if name in snapshot:
                with torch.no_grad():
                    module.load_state_dict(snapshot[name])

    hooks = _BNModeHooks(model)
    try:
        model.eval()
        error_running = executed_metrics()
        running_hooks = hooks.take()
        # CompactACT2F is not a plain nn.Module: BN lives in the backbone,
        # dropout in the encoder/decoder. Switch ONLY the BN statistic source;
        # dropout stays off and every other module keeps its current mode.
        _set_bn_only(model, True)  # batch statistics; dropout untouched
        error_batch = executed_metrics()
        batch_hooks = hooks.take()
        bn_snapshot = snapshot_bn_buffers()
        restore_bn_buffers(bn_snapshot)  # prove the restore is a no-op here
    finally:
        hook_report = hooks.summary()
        hooks.remove()

    if running_hooks['bn_batch_observations'] \
            or not running_hooks['bn_eval_observations'] \
            or batch_hooks['bn_eval_observations'] \
            or not batch_hooks['bn_batch_observations']:
        raise RuntimeError(
            f'BN mode control failed: eval branch observed {running_hooks}, '
            f'batch branch observed {batch_hooks}; the comparison would be '
            'the defect F01 again, so it is refused')

    _set_bn_only(model, False)
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.reset_running_stats()
            module.momentum = None
    model.train()
    for block in (model.encoder, model.decoder):
        for module in block.modules():
            if isinstance(module, torch.nn.modules.dropout.Dropout):
                module.eval()
    with torch.no_grad():
        for index in range(calibration_batches):
            take = pool[(index * 8) % max(1, len(pool) - 8):
                        (index * 8) % max(1, len(pool) - 8) + 8]
            batch = calibration_dataset.build_batch(take, device)
            model.forward(_old_model_batch(contract, batch, device))
    model.eval()
    error_recalibrated = executed_metrics()

    result['bn_train_eval_gap'] = {
        'bn_mode_hooks': {**hook_report,
                          'eval_branch': running_hooks,
                          'batch_branch': batch_hooks,
                          'note': 'forward pre-hook records of BatchNorm2d '
                                  'module.training; the eval branch must show '
                                  'only eval forwards and the batch branch '
                                  'only batch forwards'},
        'metrics_eval_running_stats': error_running,
        'metrics_bn_batch_stats': error_batch,
        'metrics_after_train_only_recalibration': error_recalibrated,
        # legacy field names kept so old reports stay comparable; the overall
        # legacy scalar was L1_action, not MAE_coord
        'executed_lane_mean_abs_error_mm_eval_running_stats':
            error_running['l1_action_mm'],
        'executed_lane_mean_abs_error_mm_bn_batch_stats':
            error_batch['l1_action_mm'],
        'executed_lane_mean_abs_error_mm_after_train_only_recalibration':
            error_recalibrated['l1_action_mm'],
        'calibration_batches': calibration_batches,
        'buffer_isolation': 'BN buffers snapshotted after the batch branch and '
                            'restored before recalibration; branches cannot '
                            'poison each other through running statistics',
        'interpretation': 'eval mode uses running stats with dropout off; batch '
                          'mode changes only the BN statistic source (proven '
                          'by the forward hooks); recalibration consumed train '
                          'frames exclusively',
    }
    return result


# ---------------------------------------------------- representation probe

def probe_representation(*, max_windows=512, ridge_lambda=1.0, device='cpu'):
    """Episode-held-out linear readability of pose labels from vision features."""
    import numpy as np
    import torch
    from research.skill_recovery import common

    bundle = common.load_bundle(BUNDLE_PATH)
    protocol, contract, old_model = _old_student()
    rows = common.episode_rows()
    pool = stratified_windows(
        common.window_pool(bundle, bundle['train_ids'],
                           include_first_frame_repeat=False), max_windows)
    dataset = common.RecoveryWindowDataset(bundle, bundle['train_ids'], pool)
    old_model = old_model.to(device)
    old_model.eval()

    gap_features, layout_features, table = [], [], []
    import gc
    with torch.inference_mode():
        for start in range(0, len(pool), 8):
            if (start // 8) % 16 == 0:
                print(f'[representation probe] batch {start // 8}/'
                      f'{(len(pool) + 7) // 8}', file=sys.stderr, flush=True)
                gc.collect()
            batch = dataset.build_batch(pool[start:start + 8], device)
            images = {camera: contract.normalize_images(camera, tensor)
                      for camera, tensor in batch['images'].items()}
            backbone = old_model.backbone
            flat = torch.cat([images['cam_top'], images['cam_side']],
                             dim=1).reshape(-1, 3, 224, 224)
            features = backbone.maxpool(backbone.relu(backbone.bn1(
                backbone.conv1(flat))))
            features = backbone.layer1(features)
            features = backbone.layer2(features)
            features = backbone.layer3(features)
            grid = backbone.layer4(features)              # (N, 512, 7, 7)
            gap = grid.mean(dim=(2, 3))                   # (N, 512)
            layout = grid.mean(dim=1)                     # (N, 7, 7) spatial layout
            gap = gap.reshape(batch['images']['cam_top'].shape[0],
                              4 * 512)                    # 2 cams x 2 frames
            layout = layout.reshape(batch['images']['cam_top'].shape[0],
                                    4 * 49)
            gap_features.append(gap.cpu().numpy())
            layout_features.append(layout.cpu().numpy())
            for index, (episode_id, anchor) in enumerate(pool[start:start + 8]):
                label = episode_labels(rows, episode_id)
                table.append({
                    'episode_id': episode_id, 'anchor': anchor, 'cell':
                        dataset.rows[dataset.index[episode_id]]['cell'],
                    'x': float(label['relative_xy'][anchor, 0]),
                    'y': float(label['relative_xy'][anchor, 1]),
                    'yaw_sin': float(label['yaw_sin'][anchor]),
                    'yaw_cos': float(label['yaw_cos'][anchor]),
                })
    gap_features = np.concatenate(gap_features, axis=0)
    layout_features = np.concatenate(layout_features, axis=0)

    def ridge_probe(feature_matrix, keys, *, shuffle=False, folds=5, seed=0):
        """Episode-level k-fold ridge regression; held-out R^2 per target."""
        rng = np.random.default_rng(seed)
        episodes = sorted({row['episode_id'] for row in table})
        fold_of = {episode: int(index % folds)
                   for index, episode in enumerate(rng.permutation(episodes))}
        targets = np.asarray([[row[key] for key in keys] for row in table])
        if shuffle:
            targets = targets[rng.permutation(len(targets))]
        design = np.concatenate([feature_matrix,
                                 np.ones((len(feature_matrix), 1))], axis=1)
        r2 = {key: [] for key in keys}
        for fold in range(folds):
            train_idx = np.asarray([i for i, row in enumerate(table)
                                    if fold_of[row['episode_id']] != fold])
            test_idx = np.asarray([i for i, row in enumerate(table)
                                   if fold_of[row['episode_id']] == fold])
            if len(test_idx) == 0 or len(train_idx) == 0:
                continue
            mu = design[train_idx].mean(axis=0, keepdims=True)
            sigma = design[train_idx].std(axis=0, keepdims=True) + 1e-8
            x_train = (design[train_idx] - mu) / sigma
            x_test = (design[test_idx] - mu) / sigma
            y_train = targets[train_idx]
            y_mean = y_train.mean(axis=0, keepdims=True)
            ridge = np.eye(x_train.shape[1]) * ridge_lambda
            weights = np.linalg.solve(x_train.T @ x_train + ridge,
                                      x_train.T @ (y_train - y_mean))
            prediction = x_test @ weights + y_mean
            y_test = targets[test_idx]
            ss_res = ((y_test - prediction) ** 2).sum(axis=0)
            ss_tot = ((y_test - y_test.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
            for k, key in enumerate(keys):
                r2[key].append(float(1 - ss_res[k] / ss_tot[k])
                               if ss_tot[k] > 0 else float('nan'))
        return {key: (None if not values or all(math.isnan(v) for v in values)
                      else float(np.nanmean(values))) for key, values in r2.items()}

    return {
        'windows': len(pool), 'episodes': len({row['episode_id'] for row in table}),
        'features': {
            'pooled_gap_dim': int(gap_features.shape[1]),
            'spatial_layout_dim': int(layout_features.shape[1]),
            'layout_definition': 'layer4 channel-mean 7x7 map per frame-camera; '
                                 'the coarse spatial structure the pooled token '
                                 'discards'},
        'xy_probe_r2': {
            'pooled_gap': ridge_probe(gap_features, ['x', 'y']),
            'spatial_layout': ridge_probe(layout_features, ['x', 'y']),
            'shuffle_control_pooled_gap': ridge_probe(gap_features, ['x', 'y'],
                                                      shuffle=True),
        },
        'signed_yaw_sin_cos_probe_r2': {
            'pooled_gap': ridge_probe(gap_features, ['yaw_sin', 'yaw_cos']),
            'spatial_layout': ridge_probe(layout_features, ['yaw_sin', 'yaw_cos']),
            'shuffle_control_pooled_gap': ridge_probe(gap_features,
                                                      ['yaw_sin', 'yaw_cos'],
                                                      shuffle=True),
        },
        'interpretation_bounds': 'linear (ridge) readability under episode-held-out '
                                 'folds; a low score is not evidence that the '
                                 'information is gone from the images, only that '
                                 'this linear read of this feature space fails',
    }


# ---------------------------------------------------------- microfit probe

MICROFIT_CELL_ORDER = ('home', 'target_x_m020', 'target_x_p020', 'target_y_m020')


def fixed_microfit_episodes(bundle, count=4):
    """Deterministic 4-episode selection covering home and shift cells."""
    by_cell = {}
    for episode_id in sorted(bundle['train_ids']):
        by_cell.setdefault(bundle['catalog'][episode_id]['cell'], []).append(episode_id)
    chosen = []
    for cell in MICROFIT_CELL_ORDER:
        if len(chosen) < count and by_cell.get(cell):
            chosen.append(by_cell[cell][0])
    for cell, ids in sorted(by_cell.items()):
        if len(chosen) < count and ids and ids[0] not in chosen:
            chosen.append(ids[0])
    return chosen[:count]


def microfit_pool(bundle, episode_ids):
    return [(episode_id, anchor)
            for episode_id in episode_ids
            for anchor in range(0, int(bundle['catalog'][episode_id]['frames']))
            if min(16, max(0, int(bundle['catalog'][episode_id].get('action_frames')
                                   or bundle['catalog'][episode_id]['frames'])
                            - anchor)) >= 2]


def probe_microfit(*, updates=MICROFIT_UPDATES, arms=('old', 'rbc'), device='cuda',
                   run=None, config=None, budget=None):
    """<=400-update fits of the fixed trajectories; checkpoints kept for closed loop."""
    import torch
    from research.deployment_efficiency.g05_data import EpisodeSampler
    from research.deployment_efficiency.g05_student import (
        build_student, cosine_multiplier, masked_smooth_l1, save_checkpoint)
    from research.skill_recovery import common
    from research.skill_recovery.spatial_student import (
        StudentNormalization, build_model, masked_smooth_l1_normalized)

    if device == 'cpu':
        raise SystemExit('the microfit probe trains; give it the GPU device')
    bundle = common.load_bundle(BUNDLE_PATH)
    protocol, teacher_contract, _model = _old_student()
    episode_ids = fixed_microfit_episodes(bundle)
    spec = dict(protocol['student'])

    if 'rbc' in arms:
        if config is None:
            from research.skill_recovery.train import build_config
            config = build_config()
        rbc_norm = StudentNormalization({
            'schema': 'rbc-normalization-v1',
            'image_mode': config['normalization']['image_mode'],
            'eps': 1e-8, 'stats': config['normalization']['stats']})
        rbc_model = build_model(dict(config['student']), rbc_norm,
                                backbone_path='pinned', device=device)

    results = {'episodes': [], 'arms': {}}
    for episode_id in episode_ids:
        row = bundle['catalog'][episode_id]
        results['episodes'].append({
            'episode_id': episode_id, 'cell': row['cell'], 'seed': row['seed'],
            'frames': row['frames']})
    pool = microfit_pool(bundle, episode_ids)
    dataset = common.RecoveryWindowDataset(bundle, bundle['train_ids'], pool)

    for arm in arms:
        seed = 5101
        torch.manual_seed(seed)
        if arm == 'old':
            model = build_student(spec, teacher_contract, device=device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4,
                                          weight_decay=1e-6)
            normalize = 'teacher_contract'
        elif arm == 'rbc':
            model = rbc_model
            optimizer = torch.optim.AdamW(
                [{'params': group['params'], 'lr': group['lr'],
                  'name': group.get('name')} for group in model.parameter_groups()],
                weight_decay=1e-6)
            normalize = 'rbc'
        else:
            raise ValueError(f'unknown microfit arm {arm!r}')
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: cosine_multiplier(step, warmup=50,
                                                      updates=updates))
        sampler = EpisodeSampler(pool, seed, 4, updates)
        before = _fit_metric(model, dataset, teacher_contract if arm == 'old'
                             else rbc_norm, pool, arm, device)
        phase_start = budget.clock() if budget is not None else 0.0
        model.train()
        for step in range(updates):
            if budget is not None and budget.exhausted():
                break
            optimizer.zero_grad(set_to_none=True)
            batch = dataset.build_batch(sampler.draw(), device)
            if arm == 'old':
                images = {camera: teacher_contract.normalize_images(camera, tensor)
                          for camera, tensor in batch['images'].items()}
                model_batch = {'images': images,
                               'state': teacher_contract.normalize_state(
                                   batch['states_raw'][:, 1])}
                prediction = model.forward(model_batch)
                loss, _lanes = masked_smooth_l1(prediction, batch['expert_actions'],
                                                batch['action_mask'])
            else:
                images = {camera: rbc_norm.normalize_images(camera, tensor)
                          for camera, tensor in batch['images'].items()}
                model_batch = {'images': images,
                               'states_raw': batch['states_raw']}
                prediction = model.forward(model_batch)
                loss, _lanes = masked_smooth_l1_normalized(
                    prediction, rbc_norm.normalize_action(batch['expert_actions']),
                    batch['action_mask'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            scheduler.step()
        if budget is not None:
            budget.charge(f'probe-microfit:{arm}', budget.clock() - phase_start)
        after = _fit_metric(model, dataset, teacher_contract if arm == 'old'
                            else rbc_norm, pool, arm, device)
        checkpoint_path = None
        if run is not None:
            # per-arm subdirectory: both arms finish at the same update count,
            # and one checkpoint step directory cannot hold two identities
            run_path = Path(run) / f'microfit_{arm}'
            run_path.mkdir(parents=True, exist_ok=True)
            checkpoint_path = save_checkpoint(
                run_path, updates, model, optimizer, scheduler, None,
                {'schema': 'rbc-microfit-identity-v1', 'arm': arm,
                 'episodes': episode_ids, 'updates': updates, 'seed': seed},
                0.0, after)
        results['arms'][arm] = {'before': before, 'after': after,
                                'updates': updates, 'seed': seed,
                                'checkpoint': str(checkpoint_path)
                                if checkpoint_path else None}
    return results


def _fit_metric(model, dataset, normalization, pool, arm, device):
    """Executed-lane physical mm error over the microfit pool (report only)."""
    import numpy as np
    import torch
    model.eval()
    errors = []
    with torch.inference_mode():
        for start in range(0, len(pool), 8):
            batch = dataset.build_batch(pool[start:start + 8], device)
            if arm == 'old':
                prediction = model.forward(_old_model_batch(normalization, batch,
                                                            device))
                pred_phys = prediction
            else:
                images = {camera: normalization.normalize_images(camera, tensor)
                          for camera, tensor in batch['images'].items()}
                prediction = model.forward({'images': images,
                                            'states_raw': batch['states_raw']})
                pred_phys = normalization.unnormalize_action(prediction)
            mask = batch['action_mask'][:, :6].to(device)
            error = ((pred_phys[:, :6] - batch['expert_actions'][:, :6].to(device))
                     .abs() * mask.unsqueeze(-1))
            errors.append(float(error.sum() / mask.sum().clamp(min=1.0)) * 1000.0)
    model.train()
    return {'executed_lane_mean_abs_error_mm': (float(np.mean(errors))
                                                if errors else None),
            'windows': len(pool)}


def probe_microfit_closed_loop(*, microfit_run, arms=('old', 'rbc'), device='cuda',
                               config=None, budget=None, mode='h6'):
    """Closed-loop rollouts of the microfit models from the episodes' own initial states."""
    from research.skill_recovery import common
    from research.skill_recovery import rollout as rollout_mod
    bundle = common.load_bundle(BUNDLE_PATH)
    rows = common.episode_rows()
    episode_ids = fixed_microfit_episodes(bundle)
    if 'rbc' in arms and config is None:
        from research.skill_recovery.train import build_config
        config = build_config()
    backend = None
    results = []
    try:
        from spatial.backend import RealBackend
        backend = RealBackend(device)
        for episode_id in episode_ids:
            row = bundle['catalog'][episode_id]
            condition = common.condition_for_cell(row['cell'])
            for arm in arms:
                checkpoint = Path(microfit_run) / f'microfit_{arm}' / \
                    'checkpoints' / f'step_{MICROFIT_UPDATES:06d}'
                server = _MicrofitServer(arm, checkpoint, config, device=device)
                traj_row, arrays = rollout_mod.trajectory(
                    backend, server, condition=condition,
                    reset_seed=int(row['seed']),
                    inference_seed=1000000 + int(row['seed']), mode=mode)
                traj_row['arm'] = arm
                traj_row['episode_id'] = episode_id
                traj_row['cell'] = row['cell']
                results.append(traj_row)
                print(f"microfit closed loop {arm} {row['cell']}: "
                      f"success={traj_row['success']} stage={traj_row['stage']}",
                      flush=True)
    finally:
        if backend is not None:
            backend.close()
    return {'episodes': episode_ids, 'mode': mode, 'rows': results,
            'note': 'these initial states are the training episodes\' own '
                    'registered resets; the registered evaluation window is '
                    'not touched'}


class _MicrofitServer:
    """Serves a microfit checkpoint of either arm through the common chunk interface."""

    def __init__(self, arm, checkpoint, config, device='cuda'):
        import torch
        from research.deployment_efficiency.g05_contract import NormalizationContract
        from research.deployment_efficiency.g05_protocol import load_protocol
        from research.deployment_efficiency.g05_student import build_student, \
            load_checkpoint
        from research.skill_recovery.rollout import RBCServer
        from research.skill_recovery.spatial_student import StudentNormalization, \
            build_model
        self.torch = torch
        self.device = device
        self.arm = arm
        if arm == 'old':
            protocol = load_protocol(PROTOCOL_PATH)
            contract = NormalizationContract.from_protocol(protocol)
            model = build_student(protocol['student'], contract, device=device)
            load_checkpoint(checkpoint, model)
            model.eval()
            self.contract = contract
            self.model = model
        else:
            normalization = StudentNormalization({
                'schema': 'rbc-normalization-v1',
                'image_mode': config['normalization']['image_mode'],
                'eps': 1e-8, 'stats': config['normalization']['stats']})
            self.server = RBCServer(config, str(checkpoint), device=device)

    def chunk(self, window):
        import numpy as np
        torch = self.torch
        top = np.stack([np.asarray(frame['cam_top']) for frame in window])
        side = np.stack([np.asarray(frame['cam_side']) for frame in window])
        if self.arm == 'old':
            state = np.asarray([float(window[-1][name]) for name in STATE_NAMES],
                               dtype=np.float32)
            images = {}
            for camera, block in (('cam_top', top), ('cam_side', side)):
                tensor = torch.from_numpy(np.ascontiguousarray(
                    block.transpose(0, 3, 1, 2)).astype(np.float32) / 255.0)
                images[camera] = self.contract.normalize_images(
                    camera, tensor).unsqueeze(0).to(self.device)
            batch = {'images': images,
                     'state': self.contract.normalize_state(
                         torch.from_numpy(state)).unsqueeze(0).to(self.device)}
            with torch.inference_mode():
                prediction = self.model.forward(batch)
            return prediction[0].detach().cpu().numpy()
        return self.server.chunk(window)

    def synchronize(self):
        if self.arm == 'rbc':
            self.server.synchronize()
        elif self.device == 'cuda' and self.torch.cuda.is_available():
            self.torch.cuda.synchronize()


# ------------------------------------------------- teacher divergence probe

def teacher_observations_for(backend, bundle, rows, episode_id, anchor):
    """Regenerate a training window's two raw observations deterministically.

    The expert caches do not store raw observations. The window is reproduced
    by resetting with the episode's registered seed and replaying the expert
    action prefix with the same simulator that generated the data.
    """
    import numpy as np
    from research.skill_recovery import common
    row = bundle['catalog'][episode_id]
    dataset_row = rows[episode_id]
    condition = common.condition_for_cell(row['cell'])
    actions = np.load(ROOT / row['cache'] / 'action_xy.npy', mmap_mode='r')
    observation = backend.reset(condition, int(dataset_row['seed']))
    frames = [observation]
    for position in range(anchor):
        observation, _r, _term, _trunc, _info = backend.env.step(
            np.asarray(actions[position], dtype=np.float64))
        frames.append(observation)
    return [frames[max(0, anchor - 1)], frames[anchor]]


def probe_teacher_divergence(*, windows=TEACHER_WINDOWS,
                             samples=TEACHER_SAMPLES_PER_WINDOW, device='cuda',
                             run=None, budget=None, include_student=True):
    """Teacher variability and teacher-expert/student disagreement (physical mm)."""
    import numpy as np
    import torch
    from research.deployment_efficiency.g05_teacher_cache import TeacherChunkServer
    from research.skill_recovery import common

    bundle = common.load_bundle(BUNDLE_PATH)
    rows = common.episode_rows()
    pool = stratified_windows(
        common.window_pool(bundle, bundle['train_ids'],
                           include_first_frame_repeat=False), windows)
    dataset = common.RecoveryWindowDataset(bundle, bundle['train_ids'], pool)

    teacher = TeacherChunkServer(load_protocol_for_teacher(), device=device)
    teacher.load()
    samples_by_window = {}
    try:
        for index, (episode_id, anchor) in enumerate(pool):
            if budget is not None and budget.exhausted():
                break
            observations = teacher_observations_for(teacher.backend, bundle, rows,
                                                    episode_id, anchor)
            chunks = []
            for sample in range(samples):
                phase_start = budget.clock() if budget is not None else 0.0
                chunk = teacher.chunk(observations,
                                      seed=1000003 * (index + 1) + sample)
                if budget is not None:
                    budget.charge('probe-teacher-sample',
                                  budget.clock() - phase_start)
                chunks.append(np.asarray(chunk))
            samples_by_window[common.window_id(episode_id, anchor)] = np.stack(chunks)
    finally:
        teacher.close()

    per_window_spread, teacher_expert, student_teacher = [], [], []
    for index, (episode_id, anchor) in enumerate(pool):
        key = common.window_id(episode_id, anchor)
        if key not in samples_by_window:
            continue
        chunks = samples_by_window[key]
        expert_full = dataset.window_arrays(episode_id, anchor)['expert_actions']
        # episode-final windows have fewer than 6 remaining expert actions;
        # compare only the lanes that exist on both sides
        valid = min(6, expert_full.shape[0])
        expert = expert_full[:valid]
        served = chunks[:, 1:1 + valid, :]  # raw lanes 1..k = executed actions
        per_window_spread.append(float(np.mean(np.std(served, axis=0))))
        teacher_expert.append(float(np.mean(np.abs(served.mean(axis=0) - expert))))
    if include_student and student_teacher:
        pass
    if include_student:
        from research.deployment_efficiency.g05_student import build_student, \
            load_checkpoint
        from research.deployment_efficiency.g05_contract import NormalizationContract
        from research.skill_recovery.rollout import resolve_old_bc_checkpoint
        protocol, contract, _unused = _old_student()
        old_model = build_student(protocol['student'], contract, device=device)
        load_checkpoint(resolve_old_bc_checkpoint(), old_model)
        old_model.eval()
        with torch.inference_mode():
            for index, (episode_id, anchor) in enumerate(pool):
                key = common.window_id(episode_id, anchor)
                if key not in samples_by_window:
                    continue
                batch = dataset.build_batch([(episode_id, anchor)], device)
                prediction = old_model.forward(_old_model_batch(contract, batch,
                                                                device))
                valid = min(6, dataset.window_arrays(episode_id, anchor)[
                    'expert_actions'].shape[0])
                served = samples_by_window[key][:, 1:1 + valid, :]
                student_teacher.append(float(np.mean(np.abs(
                    prediction[0, :valid].cpu().numpy()
                    - served.mean(axis=0)))) * 1000.0)

    result = {
        'windows': len(samples_by_window),
        'samples_per_window': samples,
        'teacher_within_state_spread_mm': {
            'mean': (float(np.mean(per_window_spread)) * 1000.0
                     if per_window_spread else None),
            'p95': (float(np.percentile(per_window_spread, 95)) * 1000.0
                    if per_window_spread else None)},
        'teacher_expert_disagreement_mm': {
            'mean': (float(np.mean(teacher_expert)) * 1000.0
                     if teacher_expert else None),
            'p95': (float(np.percentile(teacher_expert, 95)) * 1000.0
                    if teacher_expert else None)},
        'student_teacher_distance_mm': {
            'mean': float(np.mean(student_teacher)) if student_teacher else None,
            'n': len(student_teacher)},
        'raw_samples_npz': None,
        'note': 'spread/disagreement are computed on the executed slice [1:7] of '
                'the raw teacher horizon against expert lanes [t..t+5]; the mean '
                'teacher action is not itself a valid expert action - averaging '
                'across contact modes can average away contact',
    }
    if run is not None and samples_by_window:
        npz_path = Path(run) / 'TEACHER_SAMPLES.npz'
        np.savez_compressed(npz_path, **samples_by_window)
        result['raw_samples_npz'] = str(npz_path)
    return result


def load_protocol_for_teacher():
    from research.deployment_efficiency.g05_protocol import load_protocol
    return load_protocol(PROTOCOL_PATH)


# ------------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sections', default='input,representation',
                        help='comma list from: input,representation,microfit,'
                             'microfit_closed_loop,teacher_divergence')
    parser.add_argument('--max-windows', type=int, default=512)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out', default=str(DEFAULT_OUT))
    parser.add_argument('--run', default=None,
                        help='run directory for GPU-section artifacts, checkpoints '
                             'and the budget ledger (default: alongside --out)')
    parser.add_argument('--arms', default='old,rbc',
                        help='microfit arms: old, rbc, or old,rbc')
    parser.add_argument('--microfit-updates', type=int, default=MICROFIT_UPDATES)
    parser.add_argument('--cap-hours', type=float, default=None,
                        help='with --user-note: mint the GPU authorization inline')
    parser.add_argument('--user-note', default=None)
    args = parser.parse_args(argv)

    sections = [part.strip() for part in args.sections.split(',') if part.strip()]
    known = {'input', 'representation', 'microfit', 'microfit_closed_loop',
             'teacher_divergence'}
    unknown = [section for section in sections if section not in known]
    if unknown:
        raise SystemExit(f'unknown sections {unknown}; known: {sorted(known)}')

    out = Path(args.out)
    payload = read_json(out) if out.is_file() else _empty_payload()
    payload['generated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

    from research.skill_recovery import common
    bundle = common.load_bundle(BUNDLE_PATH)

    gpu_sections = {'microfit', 'microfit_closed_loop', 'teacher_divergence'}
    budget = None
    run = Path(args.run) if args.run else out.parent / 'probe_run'
    needs_gpu = any(section in gpu_sections for section in sections) \
        or args.device == 'cuda'
    if needs_gpu:
        from research.deployment_efficiency import execution
        from research.skill_recovery.train import build_config, freeze_authorization
        config = build_config()
        auth_path = run / 'authorization.json'
        if args.cap_hours is not None and args.user_note:
            freeze_authorization(config['config_digest'], cap_hours=args.cap_hours,
                                 user_note=args.user_note, run_root=run,
                                 actions=[PROBE_ACTIONS])
        if not auth_path.is_file():
            raise SystemExit(
                f'GPU probe sections need an authorization at {auth_path}; pass '
                '--cap-hours with --user-note (the user launch instruction)')
        auth = common.read_json(auth_path)
        cap_s = execution.check_authorization(auth, action=PROBE_ACTIONS,
                                              protocol_digest=config['config_digest'],
                                              run_root=run)
        from research.skill_recovery.common import assert_not_running
        assert_not_running(run)
        budget = execution.Budget(run, cap_s)
        run.mkdir(parents=True, exist_ok=True)

    measured = []
    if 'input' in sections:
        payload['input_probe'] = probe_input(max_windows=args.max_windows,
                                             device=args.device)
        measured.append('input')
        write_json(out, payload)

    if 'representation' in sections:
        result = probe_representation(max_windows=args.max_windows)
        payload['representation'] = {
            'xy_probe': result['xy_probe_r2'],
            'signed_yaw_sin_cos_probe': result['signed_yaw_sin_cos_probe_r2'],
            'shuffle_control': {
                'xy': result['xy_probe_r2']['shuffle_control_pooled_gap'],
                'signed_yaw_sin_cos': result['signed_yaw_sin_cos_probe_r2'][
                    'shuffle_control_pooled_gap']},
            'features': result['features'],
            'interpretation_bounds': result['interpretation_bounds'],
            'windows': result['windows'], 'episodes': result['episodes']}
        measured.append('representation')
        write_json(out, payload)

    if 'microfit' in sections:
        from research.skill_recovery.train import build_config
        config = build_config()
        payload.setdefault('behavior', {})
        payload['behavior']['microfit'] = probe_microfit(
            updates=args.microfit_updates,
            arms=tuple(part.strip() for part in args.arms.split(',')),
            device=args.device, run=run, config=config, budget=budget)
        measured.append('microfit')
        write_json(out, payload)

    if 'microfit_closed_loop' in sections:
        from research.skill_recovery.train import build_config
        config = build_config()
        payload.setdefault('behavior', {})
        payload['behavior']['microfit_closed_loop'] = probe_microfit_closed_loop(
            microfit_run=run, arms=tuple(part.strip() for part in
                                         args.arms.split(',')),
            device=args.device, config=config, budget=budget)
        measured.append('microfit_closed_loop')
        write_json(out, payload)

    if 'teacher_divergence' in sections:
        result = probe_teacher_divergence(device=args.device, run=run, budget=budget)
        payload['targets']['teacher_variability'] = \
            result['teacher_within_state_spread_mm']
        payload['targets']['teacher_expert_disagreement'] = \
            result['teacher_expert_disagreement_mm']
        payload['targets']['student_teacher_distance_mm'] = \
            result['student_teacher_distance_mm']
        payload['targets']['raw_samples_npz'] = result['raw_samples_npz']
        payload['targets']['windows'] = result['windows']
        payload['targets']['teacher_samples_per_window'] = \
            TEACHER_SAMPLES_PER_WINDOW
        measured.append('teacher_divergence')
        write_json(out, payload)

    payload['run_status'] = 'PARTIAL' if payload['decision'][
        'supported_mechanism'] is None else 'COMPLETE'
    payload['sections_measured_this_run'] = measured
    payload['training_material'] = {
        'source': 'exact_current_bundle_train_ids',
        'episodes': len(bundle['train_ids']),
        'windows': len(common.window_pool(bundle, bundle['train_ids'],
                                          include_first_frame_repeat=False)),
        'windows_with_first_frame_repeat': len(common.window_pool(
            bundle, bundle['train_ids'], include_first_frame_repeat=True)),
    }
    write_json(out, payload)
    print(json.dumps({'out': str(out), 'sections_measured': measured}, indent=2))
    return 0


def _empty_payload():
    """The plan's registered output skeleton; every field starts as null."""
    return {
        'schema': 'skill-recovery-probe-v1',
        'run_status': 'NOT_RUN',
        'training_material': {'source': 'exact_current_bundle_train_ids',
                              'episodes': None, 'windows': None},
        'input_probe': {'raw_image_quantiles': None,
                        'normalized_image_quantiles': None,
                        'bn_train_eval_gap': None},
        'representation': {'xy_probe': None, 'signed_yaw_sin_cos_probe': None,
                           'shuffle_control': None},
        'targets': {'teacher_samples_per_window': TEACHER_SAMPLES_PER_WINDOW,
                    'teacher_variability': None,
                    'teacher_expert_disagreement': None},
        'behavior': {'train_reset_success': None, 'development_success': None,
                     'rotation_completion': None},
        'decision': {'supported_mechanism': None, 'next_single_investment': None},
    }


if __name__ == '__main__':
    raise SystemExit(main())
