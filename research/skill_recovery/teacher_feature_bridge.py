"""FTE-6: frozen teacher encoder + six-step action head (2026-10-07 plan §4/§5.B).

A bridging baseline, not a novelty claim. The teacher's TRAINED visual
representation and its original preprocessing are reused exactly as deployed
and frozen; a small head learns to map the teacher's global conditioning
``z_T(o_{t-1:t})`` to the teacher's actually executed six-step control:

    two frames (2 cameras) + two joint states -> frozen teacher encoder
    -> g_theta(z_T) -> six executed actions (6, 2).

``z_T`` is produced by the SAME code path the deployed teacher uses:
:class:`TeacherChunkServer`'s two-frame queue population followed by the
diffusion model's ``_prepare_global_conditioning``. The conditioning dimension
is read from the cached tensors, never inferred from the architecture name.

What this module registers:

* ``split``              - deterministic teacher-only split of the existing
  qualified teacher episodes (~24 train / 4 diagnostic validation by episode;
  no script-expert data is mixed back in);
* ``cache-features``     - one conditioning tensor per replan-boundary window
  (anchors 0, 6, 12, ... with a full six-step REAL target remaining; the
  terminal pseudo label is excluded by the true action count), resumable per
  episode, extraction time recorded separately from training time;
* ``train``              - stage ``pilot``: fixed 64 windows, <= 1000 updates,
  constant lr 3e-4, batch 16, against a constant-action baseline; stage
  ``full``: all qualifying train windows, <= 3000 updates, batch 64. The
  working thresholds (coord MAE ~2 mm, L2 p95 ~5 mm) are underfitting screens
  on the fixed windows, NOT success guarantees and NOT a fit gate that is
  re-tuned after the fact;
* ``replay``             - replay the recorded executed actions of 4 train
  episodes from their registered resets: if THIS fails, that is a
  material/executability finding, not a student failure (plan §5.C);
* ``closed-loop-train``  - FTE-6 closed loop from those same training initial
  states (only meaningful once the head is trained and the replay is sane);
* ``FTE6Server``         - the deployment shape: teacher conditioning of the
  live two-frame window + frozen head -> (6, 2) physical chunk (train and
  serve share the conditioning path by construction).

Checkpoints are atomic (temp file + os.replace, sha256 pointer) and carry
head + optimizer + RNG + sampler cursor + counters, so resume is exact.
Every GPU entry point requires a user authorization; every loop honours STOP
with a PAUSE_REQUEST record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

PROTOCOL_PATH = ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json'
DEFAULT_RECEIPT = ROOT / 'runs/rbc_teacher_rollouts_20261006/TEACHER_ROLLOUT_RECEIPT.json'
DEFAULT_RUN = ROOT / 'runs/fte_bridge_20261007'

HORIZON = 6
ACTIONS = ('fte-cache-features', 'fte-train', 'fte-replay', 'fte-closed-loop')

#: Exploratory working thresholds from the plan (§5.B): they identify obvious
#: underfitting on the fixed windows; they are not environment success
#: guarantees and are never re-tuned after seeing a result.
WORKING_THRESHOLDS = {'coord_mae_mm': 2.0, 'l2_p95_mm': 5.0}

REPLAY_EPISODES = 4


def write_json(path, payload):
    from research.skill_recovery.common import write_json as write
    write(path, payload)


def read_json(path):
    from research.skill_recovery.common import read_json as read
    return read(path)


def sha256_file(path):
    from research.skill_recovery.common import sha256_file as sha
    return sha(path)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


# ------------------------------------------------------------------- config

def build_bridge_config(*, receipt_path=DEFAULT_RECEIPT, validation_count=4,
                        hidden=256, lr=3e-4, pilot_updates=1000,
                        pilot_batch=16, pilot_windows=64, full_updates=3000,
                        full_batch=64, beta_normalized=0.02, seed=6101,
                        weight_decay=0.0):
    """The bridge recipe document; its digest binds every authorization."""
    receipt_path = Path(receipt_path)
    receipt = read_json(receipt_path)
    qualified = int(receipt['qualified'])
    if qualified < 2 * validation_count:
        raise SystemExit(f'the receipt carries {qualified} qualified episodes; '
                         f'a {validation_count}-episode validation split needs '
                         f'at least {2 * validation_count}')
    config = {
        'schema': 'fte-bridge-config-v1',
        'config_id': 'FTE6-BRIDGE-20261007',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'source': {
            'receipt': str(receipt_path),
            'receipt_sha256': sha256_file(receipt_path),
            'qualified_episodes': qualified,
            'material': 'teacher-executed trajectories only; the 40 script-'
                        'expert episodes are NOT mixed into this baseline',
        },
        'split': {'validation_count': int(validation_count),
                  'rule': 'sorted by (condition, reset_seed, episode_id); '
                          'every stride-th episode to diagnostic validation',
                  'stride': max(1, qualified // int(validation_count))},
        'windows': {'horizon': HORIZON,
                    'rule': 'teacher replan boundaries t=0,6,12,... with a '
                            'full six-step REAL target remaining; anchor 0 '
                            'pads by first-frame repeat like serving'},
        'head': {'input': 'teacher global conditioning z_T (frozen encoder)',
                 'hidden': int(hidden), 'layers': 2,
                 'norm': 'layernorm', 'activation': 'gelu',
                 'output': [HORIZON, 2],
                 'batchnorm': False, 'dropout': 0.0,
                 'note': 'plan §4.2 first version; parameters measured, not '
                         'assumed light'},
        'training': {'lr': float(lr), 'lr_schedule': 'constant',
                     'optimizer': 'adamw', 'weight_decay': float(weight_decay),
                     'beta_normalized': float(beta_normalized),
                     'pilot': {'updates': int(pilot_updates),
                               'batch': int(pilot_batch),
                               'windows': int(pilot_windows)},
                     'full': {'updates': int(full_updates),
                              'batch': int(full_batch)},
                     'action_stats_source': 'train-split teacher episodes, '
                                            'true executed actions only'},
        'working_thresholds': dict(WORKING_THRESHOLDS,
                                   meaning='underfitting screens on the '
                                           'fixed windows, not success '
                                           'guarantees'),
        'seed': int(seed),
        'budget_plan_hours': {'cache_features': 1.0, 'train': 2.0,
                              'replay_and_closed_loop': 2.0},
    }
    config['config_digest'] = digest({key: value for key, value in config.items()
                                      if key != 'config_digest'})
    return config


def bridge_config_digest(config):
    return digest({key: value for key, value in config.items()
                   if key != 'config_digest'})


def freeze_authorization(config, *, cap_hours, user_note, run_root,
                         actions=ACTIONS):
    from research.skill_recovery.common import write_json
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    auth = {'schema': 'deployment-efficiency-authorization-v1',
            'execution_enabled': True,
            'authorized_by_user': user_note,
            'authorized_actions': list(actions),
            'protocol_digest': config['config_digest'],
            'cap_hours': float(cap_hours),
            'granted_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'scope': 'FTE-6 teacher-representation bridge: frozen-encoder '
                     'feature caching, small-head BC training, training-state '
                     'replays and development closed loops; no final-evaluation '
                     'resets, no robot hardware, no distillation claims'}
    write_json(run_root / 'authorization.json', auth)
    return auth


# -------------------------------------------------------------------- split

def teacher_only_split(receipt, *, validation_count=4):
    """Deterministic episode split of the qualified teacher trajectories.

    Sorted by ``(condition, reset_seed, episode_id)``; every stride-th
    episode becomes diagnostic validation so every condition contributes
    proportionally. Four validation episodes are a diagnostic peek, NOT a
    powerful blind test - the split document says so.
    """
    rows = sorted(receipt['qualified_rows'],
                  key=lambda row: (row['condition'], int(row['reset_seed']),
                                   row['episode_id']))
    count = len(rows)
    stride = max(1, count // validation_count)
    validation = [rows[index * stride] for index in range(validation_count)]
    validation_ids = {row['episode_id'] for row in validation}
    train = [row for row in rows if row['episode_id'] not in validation_ids]
    return {
        'schema': 'fte-teacher-only-split-v1',
        'source_receipt_sha256': None,  # filled by the caller
        'train': [{'episode_id': row['episode_id'],
                   'condition': row['condition'],
                   'reset_seed': int(row['reset_seed']),
                   'steps': int(row['steps'])} for row in train],
        'validation': [{'episode_id': row['episode_id'],
                        'condition': row['condition'],
                        'reset_seed': int(row['reset_seed']),
                        'steps': int(row['steps'])} for row in validation],
        'per_condition': _per_condition_counts(train, validation),
        'caveat': 'the 4 validation episodes are diagnostic, not a powerful '
                  'blind test; the registered final-evaluation resets never '
                  'enter training or selection',
    }


def _per_condition_counts(train, validation):
    counts = {}
    for row in train:
        counts.setdefault(row['condition'], {'train': 0, 'validation': 0})['train'] += 1
    for row in validation:
        counts.setdefault(row['condition'], {'train': 0, 'validation': 0})['validation'] += 1
    return counts


# ------------------------------------------------------------------ material

def material_folder(receipt_path, episode_id):
    return Path(receipt_path).parent / 'material' / episode_id


def load_episode_arrays(receipt_path, entry):
    """The episode's arrays with the terminal pseudo label validated away.

    Returns ``(arrays_view, steps)`` where ``steps`` is the TRUE executed
    action count: the collector appends one terminal observation frame and a
    COPY of the last executed action, so ``action_xy`` may hold T or T+1 rows
    while only the first T are real.
    """
    folder = material_folder(receipt_path, entry['episode_id'])
    arrays = {name: np.load(folder / f'{name}.npy', mmap_mode='r')
              for name in ('cam_top', 'cam_side', 'joint_state', 'action_xy')}
    steps = int(entry['steps'])
    if int(arrays['joint_state'].shape[0]) != steps + 1:
        raise ValueError(f"episode {entry['episode_id'][:12]}… carries "
                         f"{arrays['joint_state'].shape[0]} observation frames "
                         f'but the split records steps={steps}')
    if int(arrays['action_xy'].shape[0]) not in (steps, steps + 1):
        raise ValueError(f"episode {entry['episode_id'][:12]}… carries "
                         f"{arrays['action_xy'].shape[0]} action rows but the "
                         f'split records steps={steps}; refusing to guess the '
                         'true executed-action count')
    return arrays, steps


def window_observation(arrays, anchor):
    """The raw two-frame observation dicts for one window (server shape)."""
    from research.skill_recovery.common import STATE_NAMES
    frames = []
    for position in (max(0, anchor - 1), anchor):
        joint = arrays['joint_state'][position]
        frames.append({
            'cam_top': np.asarray(arrays['cam_top'][position]),
            'cam_side': np.asarray(arrays['cam_side'][position]),
            **{name: float(joint[index])
               for index, name in enumerate(STATE_NAMES)}})
    return frames


# ------------------------------------------------- teacher conditioning

class TeacherConditioningServer:
    """The teacher reduced to its frozen conditioning path (no sampling).

    The queue population below must stay byte-consistent with
    ``TeacherChunkServer.chunk`` in ``research/deployment_efficiency/
    g05_teacher_cache.py`` - that is the serving path whose representation we
    are freezing. Only the final sampling step is replaced: conditioning is
    deterministic, so no seed is consumed here.
    """

    def __init__(self, protocol, device='cuda'):
        from research.deployment_efficiency.g05_teacher_cache import TeacherChunkServer
        self._server = TeacherChunkServer(protocol, device=device)

    def load(self):
        info = self._server.load()
        self.policy = self._server.policy
        self.pre = self._server.pre
        self.post = self._server.post
        self.torch = self._server.torch
        self.backend = self._server.backend
        # Keep the trained conditioning encoder; sampling is never used by
        # the bridge. The denoiser must not remain resident in cost reports.
        if hasattr(self.policy.diffusion, 'unet'):
            del self.policy.diffusion.unet
        for parameter in self.policy.parameters():
            parameter.requires_grad_(False)
        self.policy.eval()
        if self.device.startswith('cuda'):
            self.torch.cuda.empty_cache()
        return info

    @property
    def device(self):
        return self._server.device

    def conditioning(self, observation):
        """One global conditioning tensor z_T for a two-frame window."""
        import numpy as np
        observation = [dict(frame, cam_top=np.asarray(frame['cam_top']).copy(),
                             cam_side=np.asarray(frame['cam_side']).copy())
                       for frame in observation]
        torch = self.torch
        from lerobot.policies.utils import build_inference_frame, populate_queues
        from lerobot.utils.constants import ACTION, OBS_IMAGES
        self.policy.reset()
        with torch.inference_mode():
            for frame_observation in observation:
                frame = build_inference_frame(
                    observation=frame_observation,
                    ds_features=self.backend.meta.features,
                    device=self.backend.device)
                tensor = self.pre(frame)
                tensor.pop(ACTION, None)
                if self.policy.config.image_features:
                    tensor = dict(tensor)
                    tensor[OBS_IMAGES] = torch.stack(
                        [tensor[key] for key in self.policy.config.image_features],
                        dim=-4)
                self.policy._queues = populate_queues(self.policy._queues, tensor)
            queued = {key: torch.stack(list(self.policy._queues[key]), dim=1)
                      for key in self.policy._queues
                      if key != ACTION and len(self.policy._queues[key])}
            expected = int(self.policy.config.n_obs_steps)
            for key, value in self.policy._queues.items():
                if key == ACTION:
                    continue
                if len(value) != expected:
                    raise ValueError(
                        f'teacher queue {key} holds {len(value)} frames, '
                        f'expected n_obs_steps={expected}')
            model = self.policy.diffusion
            global_cond = model._prepare_global_conditioning(queued)
        z = global_cond[0].detach().cpu().numpy().astype(np.float32)
        if not np.isfinite(z).all():
            raise ValueError('non-finite teacher conditioning')
        return z

    def close(self):
        self._server.close()


# ------------------------------------------------------------ feature cache

def cache_features(*, run, device='cuda', budget=None, limit_episodes=None):
    """Cache z_T + the real six-step target for every qualifying window.

    Resumable per episode: an episode whose cache file verifies is skipped.
    Extraction time is recorded separately from training time (plan §5.B).
    """
    run = Path(run)
    config = read_json(run / 'BRIDGE_CONFIG.json')
    split = read_json(run / 'FTE_SPLIT.json')
    receipt_path = Path(config['source']['receipt'])
    features_dir = run / 'features'
    features_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run / 'FEATURES_MANIFEST.json'
    manifest = read_json(manifest_path) if manifest_path.is_file() else {
        'schema': 'fte-feature-cache-v1', 'episodes': {}, 'feature_dim': None,
        'extraction_seconds': 0.0}

    from research.skill_recovery.common import replan_boundaries
    server = TeacherConditioningServer(load_protocol(), device=device)
    info = server.load()
    manifest['teacher'] = {'parameters': info['parameters'],
                           'num_train_timesteps': info['num_train_timesteps']}
    started = time.monotonic()
    cached_this_call = 0
    try:
        for split_name in ('train', 'validation'):
            for entry in split[split_name]:
                episode_id = entry['episode_id']
                file_name = f'{split_name}-{episode_id}.npz'
                file_path = features_dir / file_name
                if file_path.is_file() and _verify_cache_file(manifest, episode_id,
                                                              file_path):
                    continue
                if limit_episodes is not None and cached_this_call >= limit_episodes:
                    return manifest
                if budget is not None and budget.exhausted():
                    write_json(run / 'BUDGET_EXHAUSTED.json',
                               {'stage': 'cache-features',
                                'last_episode': episode_id})
                    manifest['extraction_seconds'] += time.monotonic() - started
                    write_json(manifest_path, manifest)
                    return manifest
                if (run / 'STOP').exists():
                    write_json(run / 'PAUSE_REQUEST.json',
                               {'stage': 'cache-features',
                                'last_episode': episode_id,
                                'at': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                    time.gmtime())})
                    manifest['extraction_seconds'] += time.monotonic() - started
                    write_json(manifest_path, manifest)
                    return manifest
                arrays, steps = load_episode_arrays(receipt_path, entry)
                anchors = replan_boundaries(steps, horizon=HORIZON)
                if not anchors:
                    manifest['episodes'][episode_id] = {
                        'file': None, 'windows': 0, 'split': split_name,
                        'note': 'shorter than one full horizon of real actions'}
                    continue
                zs, labels = [], []
                phase_start = budget.clock() if budget is not None else 0.0
                for anchor in anchors:
                    zs.append(server.conditioning(window_observation(arrays, anchor)))
                    labels.append(np.asarray(arrays['action_xy'][anchor:anchor + HORIZON],
                                             dtype=np.float32))
                if budget is not None:
                    budget.charge(f'fte-cache:{episode_id[:12]}',
                                  budget.clock() - phase_start)
                z_array = np.stack(zs).astype(np.float32)
                label_array = np.stack(labels).astype(np.float32)
                window_ids = [f'{episode_id}|{anchor}' for anchor in anchors]
                from research.skill_recovery.common import atomic_npz
                atomic_npz(file_path, z=z_array, labels=label_array,
                           anchors=np.asarray(anchors, dtype=np.int64),
                           episode_ids=np.asarray(window_ids),
                           steps=np.asarray(steps, dtype=np.int64))
                manifest['episodes'][episode_id] = {
                    'file': f'features/{file_name}', 'windows': len(anchors),
                    'split': split_name, 'condition': entry['condition'],
                    'reset_seed': entry['reset_seed'], 'steps': steps,
                    'sha256': sha256_file(file_path),
                    'feature_dim': int(z_array.shape[1])}
                manifest['feature_dim'] = int(z_array.shape[1])
                write_json(manifest_path, manifest)
                cached_this_call += 1
                write_json(run / 'heartbeat.json', {
                    'status': 'RUNNING', 'stage': 'cache-features',
                    'last_episode': episode_id[:12],
                    'episodes_cached': len(manifest['episodes']),
                    'budget_spent_s': round(budget.state['spent_seconds'], 1)
                    if budget is not None else None,
                    'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                 time.gmtime())})
                print(f"cached {episode_id[:12]}… ({len(anchors)} windows, "
                      f"dim={z_array.shape[1]})", flush=True)
    finally:
        server.close()
        manifest['extraction_seconds'] += time.monotonic() - started
    write_json(manifest_path, manifest)
    action_stats = compute_action_stats(run, split, receipt_path)
    write_json(run / 'ACTION_STATS.json', action_stats)
    return manifest


def _verify_cache_file(manifest, episode_id, file_path):
    entry = manifest['episodes'].get(episode_id)
    if not entry or entry.get('sha256') is None:
        return False
    try:
        return sha256_file(file_path) == entry['sha256']
    except OSError:
        return False


def compute_action_stats(run, split, receipt_path):
    """Train-split min/max over the TRUE executed actions (loss coordinates)."""
    minimum, maximum = None, None
    for entry in split['train']:
        arrays, steps = load_episode_arrays(receipt_path, entry)
        actions = np.asarray(arrays['action_xy'][:steps], dtype=np.float64)
        low, high = actions.min(axis=0), actions.max(axis=0)
        minimum = low if minimum is None else np.minimum(minimum, low)
        maximum = high if maximum is None else np.maximum(maximum, high)
    return {
        'schema': 'fte-action-stats-v1',
        'source': 'train-split teacher episodes, true executed actions '
                  '(terminal pseudo label excluded)',
        'episodes': len(split['train']),
        'action': {'min': minimum.tolist(), 'max': maximum.tolist()},
        'meaning': 'loss coordinates only, not physical bounds; serving '
                   'inverts them exactly',
    }


def load_protocol():
    from research.deployment_efficiency.g05_protocol import load_protocol
    return load_protocol(PROTOCOL_PATH)


def load_cache(run):
    """All cached (z, label) pairs, split-tagged, in one table."""
    run = Path(run)
    manifest = read_json(run / 'FEATURES_MANIFEST.json')
    rows = {'train': [], 'validation': []}
    for episode_id, entry in sorted(manifest['episodes'].items()):
        if not entry.get('file'):
            continue
        if sha256_file(run / entry['file']) != entry['sha256']:
            raise ValueError(f'feature cache hash drift: {episode_id}')
        payload = np.load(run / entry['file'], allow_pickle=False)
        rows[entry['split']].append({
            'episode_id': episode_id, 'z': payload['z'],
            'labels': payload['labels'], 'anchors': payload['anchors'],
            'condition': entry['condition']})
    for split_name, blocks in rows.items():
        if blocks:
            rows[split_name] = {
                'z': np.concatenate([block['z'] for block in blocks]),
                'labels': np.concatenate([block['labels'] for block in blocks]),
                'episodes': ([block['episode_id'] for block in blocks
                              for _ in range(len(block['anchors']))]),
                'conditions': np.asarray(
                    [block['condition'] for block in blocks
                     for _ in range(len(block['anchors']))]),
            }
    return rows, manifest


# --------------------------------------------------------------------- head

def _torch():
    import torch
    return torch


def build_head(feature_dim, config):
    """The plan §4.2 first version: two 256-hidden layers, LN + GELU."""
    torch = _torch()
    nn = torch.nn
    hidden = int(config['head']['hidden'])

    class FTEHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(feature_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
                nn.Linear(hidden, HORIZON * 2))

        def forward(self, z):
            return self.net(z).reshape(-1, HORIZON, 2)

        def parameter_count(self):
            return sum(parameter.numel() for parameter in self.parameters())

    return FTEHead()


class ActionStats:
    """Min-max action normalization over the train-split executed actions."""

    def __init__(self, document):
        self.document = document
        self.minimum = np.asarray(document['action']['min'], dtype=np.float32)
        self.maximum = np.asarray(document['action']['max'], dtype=np.float32)
        span = self.maximum - self.minimum
        self.span = np.where(span == 0, np.float32(1e-8), span)

    def normalize(self, actions):
        return 2.0 * (actions - self.minimum) / self.span - 1.0

    def unnormalize(self, normalized):
        return (normalized + 1.0) / 2.0 * self.span + self.minimum


def head_checkpoint_path(run, stage='pilot', step=0):
    return Path(run) / 'checkpoints' / f'fte_head_{stage}_{step:06d}_{time.time_ns()}.pt'


def save_head(run, head, optimizer, step, rng_state, cursor, extra):
    """Atomic head checkpoint + sha256 pointer (runtime-capabilities shape)."""
    import os
    torch = _torch()
    path = head_checkpoint_path(run, extra.get('stage', 'pilot'), step)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'schema': 'fte-head-checkpoint-v1',
               'step': int(step), 'head': head.state_dict(),
               'optimizer': optimizer.state_dict(),
               'rng_state': rng_state, 'sampler_cursor': int(cursor),
               'extra': extra}
    payload['torch_rng'] = torch.get_rng_state()
    payload['cuda_rng'] = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    tmp = path.with_suffix('.pt.tmp')
    torch.save(payload, tmp)
    torch.load(tmp, map_location='cpu', weights_only=False)
    os.replace(tmp, path)
    pointer = {'checkpoint': str(path), 'step': int(step),
               'sha256': sha256_file(path),
               'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    write_json(Path(run) / 'HEAD_POINTER.json', pointer)
    write_json(Path(run) / f"HEAD_POINTER_{extra.get('stage', 'pilot').upper()}.json", pointer)
    return path


def load_head(run, head, optimizer=None):
    """Restore the pointer-referenced checkpoint; returns its payload."""
    torch = _torch()
    pointer = read_json(Path(run) / 'HEAD_POINTER.json')
    path = Path(pointer['checkpoint'])
    if sha256_file(path) != pointer['sha256']:
        raise ValueError('FTE head checkpoint hash drift; refusing to resume')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    head.load_state_dict(payload['head'])
    if optimizer is not None and payload.get('optimizer'):
        optimizer.load_state_dict(payload['optimizer'])
    return payload


def selected_head_checkpoint(run):
    """The pointer-referenced head checkpoint after hash verification."""
    run = Path(run)
    pointer = read_json(run / 'HEAD_POINTER.json')
    path = Path(pointer['checkpoint'])
    if not path.is_file() or sha256_file(path) != pointer['sha256']:
        raise SystemExit(f'FTE head checkpoint missing or drifted: {path}')
    return path


def evaluate_head(head, z, labels, stats, *, device, batch=64):
    """Unified physical metrics of the head against REAL executed actions."""
    torch = _torch()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(z), batch):
            block = torch.from_numpy(z[start:start + batch]).to(device)
            predictions.append(head(block).detach().cpu().numpy())
    prediction = np.concatenate(predictions)
    pred_phys = stats.unnormalize(prediction)
    from research.skill_recovery.common import action_error_metrics
    return action_error_metrics(pred_phys, labels,
                                np.ones(labels.shape[:2]))


def constant_baseline(labels_train, labels_eval):
    """The per-coordinate train-mean predictor, in the same physical metrics."""
    mean = labels_train.reshape(-1, 2).mean(axis=0)
    prediction = np.broadcast_to(mean, labels_eval.shape)
    from research.skill_recovery.common import action_error_metrics
    return action_error_metrics(prediction.astype(np.float64),
                                labels_eval.astype(np.float64),
                                np.ones(labels_eval.shape[:2]))


def train_head(*, run, stage, device='cuda', budget=None, limit=None):
    """Train the small head on cached features (pilot or full stage)."""
    torch = _torch()
    run = Path(run)
    config = read_json(run / 'BRIDGE_CONFIG.json')
    if bridge_config_digest(config) != config['config_digest']:
        raise SystemExit('BRIDGE_CONFIG digest mismatch')
    stats_doc = read_json(run / 'ACTION_STATS.json')
    stats = ActionStats(stats_doc)
    cache, manifest = load_cache(run)
    if not cache['train']:
        raise SystemExit('no cached train features; run cache-features first')
    feature_dim = int(manifest['feature_dim'])
    training = config['training']
    if stage == 'pilot':
        plan = training['pilot']
        pool_z, pool_labels, pool_episodes = _fixed_pilot_windows(cache, plan['windows'])
    elif stage == 'full':
        plan = training['full']
        pool_z, pool_labels, pool_episodes = (cache['train']['z'],
                                              cache['train']['labels'],
                                              np.asarray(cache['train']['episodes']))
    else:
        raise SystemExit("stage must be 'pilot' or 'full'")

    torch.manual_seed(int(config['seed']))
    head = build_head(feature_dim, config).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=training['lr'],
                                  weight_decay=training['weight_decay'])
    seed = int(config['seed'])
    rng = np.random.default_rng(seed)
    step, cursor, elapsed_prior = 0, 0, 0.0
    pointer = run / f'HEAD_POINTER_{stage.upper()}.json'
    order = rng.permutation(len(pool_z))
    if pointer.is_file():
        write_json(run / 'HEAD_POINTER.json', read_json(pointer))
        # resume the SAME stage: the pointer is per-run, the stage is checked
        payload = load_head(run, head, optimizer)
        if payload['extra'].get('stage') != stage:
            raise SystemExit(
                f"the run's head checkpoint belongs to stage "
                f"{payload['extra'].get('stage')!r}; refusing to mix stages in "
                'one pointer (delete the pointer only with a new explicit '
                'decision, never silently)')
        step = int(payload['step'])
        cursor = int(payload['sampler_cursor'])
        rng.bit_generator.state = payload['rng_state']
        order = np.asarray(payload['extra']['sampler_order'], dtype=np.int64)
        elapsed_prior = float(payload['extra'].get('elapsed_seconds', 0.0))
        torch.set_rng_state(payload['torch_rng'])
        if payload.get('cuda_rng') and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload['cuda_rng'])
    target = int(plan['updates']) if limit is None \
        else min(int(plan['updates']), step + int(limit))
    trained_pool = (pool_z, pool_labels)
    if step >= target:
        return _train_result(run, stage, head, stats, cache, trained_pool,
                             plan, step, elapsed_prior, budget, completed=True)

    batch = int(plan['batch'])
    beta = float(training['beta_normalized'])
    z_all = torch.from_numpy(pool_z)
    labels_norm = stats.normalize(pool_labels)
    head.train()
    started = time.monotonic()
    while step < target:
        if budget is not None and budget.exhausted():
            write_json(run / 'BUDGET_EXHAUSTED.json',
                       {'stage': f'train-{stage}', 'step': step})
            break
        if (run / 'STOP').exists():
            write_json(run / 'PAUSE_REQUEST.json',
                       {'stage': f'train-{stage}', 'step': step,
                        'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
            break
        phase_start = budget.clock() if budget is not None else 0.0
        indices = []
        while len(indices) < batch:
            if cursor >= len(order):
                order = rng.permutation(len(pool_z))
                cursor = 0
            take = min(batch - len(indices), len(order) - cursor)
            indices.extend(order[cursor:cursor + take])
            cursor += take
        block_z = z_all[indices].to(device)
        block_u = torch.from_numpy(labels_norm[indices]).to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = head(block_z)
        loss = torch.nn.functional.smooth_l1_loss(prediction, block_u, beta=beta)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite FTE loss at step {step}')
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 10.0,
                                                   error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if str(device).startswith('cuda'):
            torch.cuda.synchronize()
        if budget is not None:
            budget.charge(f'fte-train:{stage}', budget.clock() - phase_start)
        if step % 25 == 0 or step == target:
            elapsed = elapsed_prior + time.monotonic() - started
            write_json(run / 'heartbeat.json', {
                'status': 'RUNNING', 'stage': f'train-{stage}', 'step': step,
                'updates_target': int(plan['updates']),
                'loss_normalized': round(float(loss.detach()), 6),
                'grad_norm': float(grad_norm),
                'budget_spent_s': round(budget.state['spent_seconds'], 1)
                if budget is not None else None,
                'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
            print(f'fte {stage} step={step}/{target} '
                  f'loss={float(loss.detach()):.6f}', flush=True)
        if step % 250 == 0 or step == target:
            head.eval()
            save_head(run, head, optimizer, step, rng.bit_generator.state, cursor,
                      {'stage': stage, 'config_digest': config['config_digest'],
                       'elapsed_seconds': round(elapsed_prior
                                                + time.monotonic() - started, 2),
                       'sampler_order': order.tolist()})
            head.train()
    head.eval()
    # Pause/partial prefixes must commit the exact optimizer and sampler,
    # including updates since the last periodic checkpoint.
    save_head(run, head, optimizer, step, rng.bit_generator.state, cursor,
              {'stage': stage, 'config_digest': config['config_digest'],
               'elapsed_seconds': elapsed_prior + time.monotonic() - started,
               'sampler_order': order.tolist()})
    return _train_result(run, stage, head, stats, cache, trained_pool, plan,
                         step, elapsed_prior + time.monotonic() - started, budget)


def _fixed_pilot_windows(cache, count):
    """The fixed pilot window subset: even stride over the cached train pool."""
    z, labels, episodes = cache['train']['z'], cache['train']['labels'], \
        cache['train']['episodes']
    if len(z) <= count:
        return z, labels, np.asarray(episodes)
    keep = np.linspace(0, len(z) - 1, count).round().astype(int)
    keep = sorted(set(keep.tolist()))
    return z[keep], labels[keep], np.asarray(episodes)[keep]


def _train_result(run, stage, head, stats, cache, trained_pool, plan, step,
                  elapsed, budget, completed=None):
    """Metrics of the trained head + the constant baseline + threshold read.

    ``trained_pool`` is the pool the stage actually trained on (pilot: the
    fixed 64-window subset; full: every qualifying train window) - the fit
    screen reads THAT pool, while the full train pool and the validation
    episodes are reported alongside for context.
    """
    device = next(head.parameters()).device.type
    pool_z, pool_labels = trained_pool
    trained_metrics = evaluate_head(head, pool_z, pool_labels, stats,
                                    device=device)
    train_metrics = evaluate_head(head, cache['train']['z'],
                                  cache['train']['labels'], stats, device=device)
    validation_metrics = None
    if cache['validation']:
        validation_metrics = evaluate_head(head, cache['validation']['z'],
                                           cache['validation']['labels'], stats,
                                           device=device)
    baseline = constant_baseline(pool_labels, pool_labels)
    thresholds = read_json(Path(run) / 'BRIDGE_CONFIG.json')['working_thresholds']
    fit_screen = {
        'coord_mae_mm': {'value': trained_metrics['mae_coord_mm'],
                         'threshold': thresholds['coord_mae_mm'],
                         'below': bool(trained_metrics['mae_coord_mm']
                                       <= thresholds['coord_mae_mm'])},
        'lane_l2_p95_mm': {'value': trained_metrics['lane_l2_p95_mm'],
                           'threshold': thresholds['l2_p95_mm'],
                           'below': bool(trained_metrics['lane_l2_p95_mm']
                                         <= thresholds['l2_p95_mm'])},
        'meaning': 'working underfitting screen on the trained pool; not a '
                   'success guarantee, never re-tuned after the fact',
    }
    result = {
        'schema': f'fte-{stage}-result-v1',
        'stage': stage,
        'status': ('COMPLETE' if step >= int(plan['updates']) or completed
                   else 'PARTIAL'),
        'updates_done': int(step), 'updates_planned': int(plan['updates']),
        'head_parameters': int(head.parameter_count()),
        'head_weight_bytes': int(head.parameter_count() * 4),
        'feature_dim': int(pool_z.shape[1]),
        'trained_pool_windows': int(len(pool_z)),
        'train_windows_total': int(len(cache['train']['z'])),
        'metrics_trained_pool': trained_metrics,
        'metrics_train_pool': train_metrics,
        'metrics_validation_episodes': validation_metrics,
        'constant_baseline_trained_pool': baseline,
        'fit_screen': fit_screen,
        'elapsed_seconds': round(float(elapsed), 2),
        'budget_spent_seconds': round(budget.state['spent_seconds'], 2)
        if budget is not None else None,
        'note': 'training time is measured from CACHED features; feature '
                'extraction time is recorded separately in the cache manifest',
    }
    write_json(Path(run) / f"RESULT_FTE_{stage.upper()}.json", result)
    return result


# ------------------------------------------------------- replay & closed loop

def replay_training_initial_states(*, run, device='cuda', budget=None,
                                   episodes=REPLAY_EPISODES, max_steps=1000):
    """Replay each selected train episode's REAL executed actions.

    A replay failure is a material/executability finding (the recorded
    actions no longer complete the task in the current environment), not a
    student failure (plan §5.C).
    """
    from spatial.backend import RealBackend
    from research.skill_recovery import common
    run = Path(run)
    split = read_json(run / 'FTE_SPLIT.json')
    config = read_json(run / 'BRIDGE_CONFIG.json')
    receipt_path = Path(config['source']['receipt'])
    selected = _select_replay_episodes(split, episodes)
    backend = None
    rows = []
    try:
        backend = RealBackend(device)
        for entry in selected:
            saved = common.episode_unit(run, 'replay', entry['episode_id'])
            if saved is not None:
                rows.append(saved[0])
                continue
            if budget is not None and budget.exhausted():
                write_json(run / 'BUDGET_EXHAUSTED.json',
                           {'stage': 'replay', 'last_episode':
                            entry['episode_id'][:12]})
                break
            if (run / 'STOP').exists():
                write_json(run / 'PAUSE_REQUEST.json',
                           {'stage': 'replay',
                            'last_episode': entry['episode_id'][:12],
                            'at': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                time.gmtime())})
                break
            condition = common.condition_for_cell(entry['condition'])
            arrays, steps = load_episode_arrays(receipt_path, entry)
            phase_start = budget.clock() if budget is not None else 0.0
            observation = backend.reset(condition, int(entry['reset_seed']))
            actions = np.asarray(arrays['action_xy'][:steps], dtype=np.float64)
            success = False
            truth_sequence = [backend.truth(observation)]
            for position, action in enumerate(actions):
                observation, _reward, terminated, truncated, _info = \
                    backend.env.step(action)
                current = backend.truth(observation)
                truth_sequence.append(current)
                success = (current['dxy'] <= 0.015
                           and current['yaw_error_deg'] <= 5)
                if success or truncated:
                    break
            if budget is not None:
                budget.charge(f"replay:{entry['episode_id'][:12]}",
                              budget.clock() - phase_start)
            from research.skill_recovery.common import classify_failure_stage
            stage_row = classify_failure_stage(truth_sequence)
            row = {
                'episode_id': entry['episode_id'],
                'condition': entry['condition'],
                'reset_seed': int(entry['reset_seed']),
                'recorded_steps': steps,
                'replayed_steps': int(min(steps, len(truth_sequence) - 1)),
                'success': bool(success),
                'stage': stage_row['stage'],
                'final_dxy_m': float(truth_sequence[-1]['dxy']),
                'final_yaw_error_deg': float(truth_sequence[-1]['yaw_error_deg'])}
            common.episode_unit(run, 'replay', entry['episode_id'], row=row,
                                arrays={'action_xy': actions[:len(truth_sequence)-1]})
            rows.append(row)
            write_json(run / 'heartbeat.json', {
                'status': 'RUNNING', 'stage': 'replay',
                'episodes_done': len(rows),
                'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
            print(f"replay {entry['condition']} seed={entry['reset_seed']}: "
                  f"success={success}", flush=True)
    finally:
        if backend is not None:
            backend.close()
    payload = {
        'schema': 'fte-replay-train-initial-states-v1',
        'selection_rule': 'evenly spaced over the sorted train split',
        'episodes': rows,
        'replay_successes': sum(1 for row in rows if row['success']),
        'interpretation': 'a replay failure is a material/executability '
                          'finding (recorded actions vs current environment), '
                          'NOT a student failure (plan 2026-10-07 §5.C)',
        'measured_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    write_json(run / 'REPLAY_TRAIN_INITIAL_STATES.json', payload)
    return payload


def _select_replay_episodes(split, count):
    entries = split['train']
    if len(entries) < count:
        raise SystemExit(f'the split carries {len(entries)} train episodes; '
                         f'{count} replay episodes were requested')
    keep = np.linspace(0, len(entries) - 1, count).round().astype(int)
    return [entries[index] for index in sorted(set(keep.tolist()))]


def closed_loop_training_initial_states(*, run, device='cuda', budget=None,
                                        episodes=REPLAY_EPISODES, mode='h6',
                                        max_steps=1000, record_images=True):
    """FTE-6 closed loop from the training initial states (plan §5.C step 2).

    Plan §5.C asks for the full low-dimensional trajectory, the replan
    boundaries, the contact information AND a few images, so the frames are
    recorded by default (cam_top, strided, capped by the rollout). They are
    stored as an NPZ frame pack - explicitly NOT an exported video.
    """
    from spatial.backend import RealBackend
    from research.skill_recovery import common
    from research.skill_recovery import rollout as rollout_mod
    run = Path(run)
    split = read_json(run / 'FTE_SPLIT.json')
    config = read_json(run / 'BRIDGE_CONFIG.json')
    receipt_path = Path(config['source']['receipt'])
    checkpoint = selected_head_checkpoint(run)
    server = FTE6Server(config, checkpoint, device=device, run_dir=run)
    backend = None
    rows, trajectories = [], {}
    try:
        backend = RealBackend(device)
        for entry in _select_replay_episodes(split, episodes):
            saved = common.episode_unit(run, 'closed_loop_train', entry['episode_id'])
            if saved is not None:
                rows.append(saved[0])
                trajectories[entry['episode_id'][:12]] = saved[1]
                continue
            if budget is not None and budget.exhausted():
                write_json(run / 'BUDGET_EXHAUSTED.json',
                           {'stage': 'closed-loop-train',
                            'last_episode': entry['episode_id'][:12]})
                break
            if (run / 'STOP').exists():
                write_json(run / 'PAUSE_REQUEST.json',
                           {'stage': 'closed-loop-train',
                            'last_episode': entry['episode_id'][:12],
                            'at': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                time.gmtime())})
                break
            condition = common.condition_for_cell(entry['condition'])
            phase_start = budget.clock() if budget is not None else 0.0
            row, arrays = rollout_mod.trajectory(
                backend, server, condition=condition,
                reset_seed=int(entry['reset_seed']),
                inference_seed=1000000 + int(entry['reset_seed']),
                mode=mode, horizon=HORIZON, executed_length=HORIZON,
                record_images=record_images, max_steps=max_steps)
            if budget is not None:
                budget.charge(f"closed-loop:{entry['episode_id'][:12]}",
                              budget.clock() - phase_start)
            row['episode_id'] = entry['episode_id']
            common.episode_unit(run, 'closed_loop_train', entry['episode_id'],
                                row=row, arrays=arrays)
            rows.append(row)
            trajectories[f"{entry['episode_id'][:12]}"] = arrays
            print(f"fte closed loop {entry['condition']} "
                  f"seed={entry['reset_seed']}: success={row['success']} "
                  f"stage={row['stage']}", flush=True)
    finally:
        if backend is not None:
            backend.close()
    payload = {
        'schema': 'fte-closed-loop-train-initial-states-v1',
        'mode': mode,
        'episodes': rows,
        'successes': sum(1 for row in rows if row['success']),
        'record_images': bool(record_images),
        'image_artifact': (
            'cam_top_subsampled frames packed inside '
            'FTE_TRAIN_TRAJECTORIES.npz - a frame pack, NOT an exported video'
            if record_images else 'no frames recorded (--no-images)'),
        'note': 'these are the TRAINING episodes\' registered resets; the dev '
                'window (20261301) and the registered evaluation base '
                '(20261201) are not touched',
        'measured_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    write_json(run / 'FTE_CLOSED_LOOP_TRAIN_INITIAL_STATES.json', payload)
    if trajectories:
        flat = {f'{key}|{name}': value for key, arrays in trajectories.items()
                for name, value in arrays.items()}
        common.atomic_npz(run / 'FTE_TRAIN_TRAJECTORIES.npz', **flat)
    return payload


# --------------------------------------------- perturbation sensitivity (§5.C)

#: The plan fixes this grid: 4 training initial states x 4 levels, and says the
#: purpose is only to quantify how sharply success depends on action accuracy.
#: It is not a student-failure test and not a robustness claim.
PERTURBATION_LEVELS_MM = (0, 2, 5, 10)
PERTURBATION_SEED = 20261007


def perturb_replay_actions(actions, *, level_mm, episode_tag):
    """Seeded fixed perturbation of a recorded action sequence (metres).

    ``level_mm`` is used as the sigma of the injected noise so the realized
    displacement is measurable rather than assumed; the caller records the
    actual mean |offset| it injected, because the label alone would overstate
    precision about what the environment saw.
    """
    actions = np.asarray(actions, dtype=np.float64)
    if level_mm < 0:
        raise ValueError('perturbation level must be non-negative')
    if level_mm == 0:
        return actions.copy()
    # default_rng takes ints only, and Python's hash() is salted per process,
    # so the cell seed comes from a stable digest of (run seed, episode, level).
    import hashlib
    entropy = int(hashlib.sha256(
        f'{PERTURBATION_SEED}|{episode_tag}|{level_mm}'.encode('utf-8')
    ).hexdigest()[:16], 16)
    rng = np.random.default_rng(entropy)
    noise = rng.normal(0.0, float(level_mm) / 1000.0, size=actions.shape)
    return actions + noise


def perturbation_sensitivity(*, run, device='cuda', budget=None,
                             episodes=REPLAY_EPISODES,
                             levels=PERTURBATION_LEVELS_MM):
    """How fast does contact/success change as recorded actions get noisier?

    Resumable per (episode, level) cell through the receipt file. Only the
    train episodes' registered resets are used; the dev window is not touched.
    """
    from spatial.backend import RealBackend
    from research.skill_recovery import common
    from research.skill_recovery.common import classify_failure_stage
    run = Path(run)
    split = read_json(run / 'FTE_SPLIT.json')
    config = read_json(run / 'BRIDGE_CONFIG.json')
    receipt_path = Path(config['source']['receipt'])
    out_path = run / 'FTE_ACTION_PERTURBATION.json'
    payload = read_json(out_path) if out_path.is_file() else {
        'schema': 'fte-action-perturbation-v1',
        'levels_mm': list(levels),
        'cells': {},
        'limits': {'episodes': episodes, 'cells_max': episodes * len(levels),
                   'source': 'plan 2026-10-07 §5.C (4 states x 4 levels)'},
        'interpretation': 'quantifies action-accuracy sensitivity of contact '
                          'and success; injected independent noise is NOT '
                          'equivalent to the student systematic error, and no '
                          'rate here is a student capability claim',
        'measured_utc': None}
    done = set(payload['cells'])
    selected = _select_replay_episodes(split, episodes)
    backend = None
    try:
        backend = RealBackend(device)
        for entry in selected:
            arrays, steps = load_episode_arrays(receipt_path, entry)
            recorded = np.asarray(arrays['action_xy'][:steps], dtype=np.float64)
            condition = common.condition_for_cell(entry['condition'])
            for level in levels:
                key = f"{entry['episode_id'][:12]}|{level}"
                if key in done:
                    continue
                if budget is not None and budget.exhausted():
                    write_json(run / 'BUDGET_EXHAUSTED.json',
                               {'stage': 'perturbation', 'last_cell': key})
                    _writePerturbation(run, payload)
                    return payload
                if (run / 'STOP').exists():
                    write_json(run / 'PAUSE_REQUEST.json',
                               {'stage': 'perturbation', 'last_cell': key,
                                'at': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                    time.gmtime())})
                    _writePerturbation(run, payload)
                    return payload
                perturbed = perturb_replay_actions(
                    recorded, level_mm=level,
                    episode_tag=f"{entry['episode_id'][:12]}")
                phase_start = budget.clock() if budget is not None else 0.0
                observation = backend.reset(condition, int(entry['reset_seed']))
                truth_sequence = [backend.truth(observation)]
                success = False
                for action in perturbed:
                    observation, _r, terminated, truncated, _i = \
                        backend.env.step(action)
                    current = backend.truth(observation)
                    truth_sequence.append(current)
                    success = (current['dxy'] <= 0.015
                               and current['yaw_error_deg'] <= 5)
                    if success or truncated:
                        break
                if budget is not None:
                    budget.charge(f'perturbation:{key}',
                                  budget.clock() - phase_start)
                offset = np.abs(perturbed - recorded)
                payload['cells'][key] = {
                    'episode_id': entry['episode_id'],
                    'condition': entry['condition'],
                    'reset_seed': int(entry['reset_seed']),
                    'level_mm': int(level),
                    'sigma_mm': int(level),
                    'realized_mean_abs_offset_mm': round(
                        float(offset.mean() * 1000.0), 3),
                    'realized_max_abs_offset_mm': round(
                        float(offset.max() * 1000.0), 3) if offset.size else 0.0,
                    'success': bool(success),
                    'stage': classify_failure_stage(truth_sequence)['stage'],
                    'final_dxy_m': float(truth_sequence[-1]['dxy']),
                    'final_yaw_error_deg': float(
                        truth_sequence[-1]['yaw_error_deg'])}
                done.add(key)
                _writePerturbation(run, payload)
                write_json(run / 'heartbeat.json', {
                    'status': 'RUNNING', 'stage': 'perturbation',
                    'cells_done': len(done),
                    'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                 time.gmtime())})
                print(f'perturb {entry["condition"]} seed={entry["reset_seed"]} '
                      f'level={level}mm: success={success}', flush=True)
    finally:
        if backend is not None:
            backend.close()
    _writePerturbation(run, payload)
    return payload


def _writePerturbation(run, payload):
    """Keep the name ASCII-free of typos; sort cells so diffs stay stable."""
    payload['summary'] = summarize_perturbation(payload['cells'],
                                                payload['levels_mm'])
    payload['measured_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    write_json(Path(run) / 'FTE_ACTION_PERTURBATION.json', payload)


def summarize_perturbation(cells, levels):
    """Per-level success counts over the cells actually measured."""
    summary = {}
    for level in levels:
        rows = [row for row in cells.values() if row['level_mm'] == level]
        if not rows:
            continue
        summary[str(level)] = {
            'cells': len(rows),
            'successes': sum(1 for row in rows if row['success']),
            'mean_abs_offset_mm': round(
                sum(row['realized_mean_abs_offset_mm'] for row in rows)
                / len(rows), 3)}
    return summary


# --------------------------------------------------- measured cost (§4.3)

def module_parameter_split(module):
    """Parameters by top-level submodule name, so residency is measured, not
    asserted. The bridge consumes the conditioning path only; whether the
    denoiser blocks are still resident is answered by this table."""
    counts = {}
    for name, parameter in module.named_parameters():
        head = name.split('.', 1)[0]
        counts[head] = counts.get(head, 0) + int(parameter.numel())
    return counts


def measure_bridge_cost(*, run, device='cuda', windows=48, budget=None):
    """Parameter/byte/latency measurement of the ACTUAL deployment shape.

    Plan §4.3 requires encoder+head only resident for the formal cost figure
    and forbids letting an idle denoiser sit in memory while claiming the model
    is light. This function does not assume either way: it counts every
    resident parameter block by name, reports whether denoiser blocks are
    resident, and only then quotes latency. If the denoiser is resident the
    lightweight claim is marked unsupported - a measurement, not a hope.
    """
    run = Path(run)
    config = read_json(run / 'BRIDGE_CONFIG.json')
    split = read_json(run / 'FTE_SPLIT.json')
    receipt_path = Path(config['source']['receipt'])
    checkpoint = selected_head_checkpoint(run)
    server = FTE6Server(config, checkpoint, device=device, run_dir=run)
    torch = server.torch

    head_parameters = int(sum(p.numel() for p in server.head.parameters()))
    diffusion = server.teacher.policy.diffusion
    resident = module_parameter_split(diffusion)
    conditioning = int(sum(count for name, count in resident.items()
                           if 'rgb_encoder' in name or 'cond' in name))
    denoiser = int(sum(count for name, count in resident.items()
                       if 'estimator' in name or 'transformer' in name
                       or 'unet' in name or 'scheduler' in name))
    resident_total = int(sum(resident.values())) + head_parameters

    timings, realized = [], []
    episode_entries = split['train']
    per_episode = max(1, windows // max(1, len(episode_entries)))
    measured_windows = 0
    phase_start = budget.clock() if budget is not None else 0.0
    for entry in episode_entries:
        if measured_windows >= windows:
            break
        if (run / 'STOP').exists():
            break
        arrays, steps = load_episode_arrays(receipt_path, entry)
        from research.skill_recovery.common import replan_boundaries
        boundaries = [anchor for anchor in replan_boundaries(steps, horizon=HORIZON)
                      if anchor > 0][:per_episode]
        for anchor in boundaries:
            if measured_windows >= windows:
                break
            window = window_observation(arrays, anchor)
            start = time.perf_counter()
            chunk = server.chunk(window)
            server.synchronize()
            timings.append((time.perf_counter() - start) * 1000.0)
            realized.append(chunk)
            measured_windows += 1
    if budget is not None:
        budget.charge('cost-measure', budget.clock() - phase_start)

    ordered = sorted(timings)
    def percentile(fraction):
        if not ordered:
            return None
        index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
        return round(ordered[index], 3)

    memory = {}
    if str(device).startswith('cuda') and torch.cuda.is_available():
        memory = {'cuda_allocated_mb': round(
            torch.cuda.memory_allocated() / 1024 / 1024, 1),
            'cuda_reserved_mb': round(
                torch.cuda.memory_reserved() / 1024 / 1024, 1)}
    payload = {
        'schema': 'fte-bridge-cost-measurement-v1',
        'windows_measured': measured_windows,
        'head_parameters': head_parameters,
        'head_weight_bytes': int(head_parameters * 4),
        'teacher_resident_parameters_by_module': resident,
        'conditioning_encoder_parameters': conditioning,
        'denoiser_parameters_resident': denoiser,
        'resident_parameters_total': resident_total,
        'weight_bytes_total': int(resident_total * 4),
        'chunk_latency_ms': {'p50': percentile(0.50), 'p95': percentile(0.95),
                             'max': round(ordered[-1], 3) if ordered else None},
        'cuda_memory': memory or 'device is not cuda',
        'denoiser_is_resident': denoiser > 0,
        'lightweight_claim': ('not_supported_yet' if denoiser > 0 else
                              'measured'),
        'claim_note': (
            'the teacher policy object still carries the denoiser blocks, so '
            'this figure is the FULLY RESIDENT cost, not a lightweight cost; '
            'an encoder-only extraction is required before any compression or '
            'sub-50ms claim (plan §4.3)') if denoiser > 0 else (
            'only the conditioning encoder and the head are resident'),
        'latency_scope': 'conditioning forward + head forward for one '
                         'two-frame window, measured with synchronize; it is '
                         'NOT end-to-end loop time',
        'measured_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    server.teacher.close()
    write_json(run / 'FTE_BRIDGE_COST.json', payload)
    return payload


class FTE6Server:
    """Deployment shape of the bridge: live z_T + frozen head -> (6, 2).

    The trained teacher conditioning path produces z_T. Its unused unet is
    released after loading; the cost report counts the modules that remain.
    """

    def __init__(self, bridge_config, checkpoint, *, device='cuda', run_dir=None):
        torch = _torch()
        self.torch = torch
        self.config = dict(bridge_config)
        self.device = device
        run = Path(run_dir or self.config.get('_run_dir') or '.')
        feature_dim = int(self.config.get('feature_dim')
                          or _head_input_dim_from_checkpoint(checkpoint))
        if not feature_dim:
            raise SystemExit('feature_dim unknown; cache features first or '
                             'pass a config carrying feature_dim')
        self.head = build_head(feature_dim, self.config).to(device)
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.head.load_state_dict(payload['head'])
        self.head.eval()
        for parameter in self.head.parameters():
            parameter.requires_grad_(False)
        stats_document = None
        action_stats_path = run / 'ACTION_STATS.json'
        if action_stats_path.is_file():
            stats_document = read_json(action_stats_path)
        if stats_document is None:
            raise SystemExit('ACTION_STATS.json missing next to BRIDGE_CONFIG; '
                             'the serving unnormalization must use the exact '
                             'training loss coordinates')
        self.stats = ActionStats(stats_document)
        self.teacher = TeacherConditioningServer(load_protocol(), device=device)
        self.teacher.load()

    def chunk(self, window):
        torch = self.torch = self.teacher.torch
        z = self.teacher.conditioning(window)
        tensor = torch.from_numpy(z).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            prediction = self.head(tensor)
        physical = self.stats.unnormalize(
            prediction[0].detach().cpu().numpy())
        if not np.isfinite(physical).all():
            raise ValueError('non-finite FTE-6 action chunk')
        return physical.astype(np.float32)

    def synchronize(self):
        if getattr(self.teacher._server, 'device', None) is not None \
                and self.device == 'cuda' and self.teacher.torch.cuda.is_available():
            self.teacher.torch.cuda.synchronize()


def _head_input_dim_from_checkpoint(checkpoint):
    torch = _torch()
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    first = next(value for name, value in payload['head'].items()
                 if name.endswith('0.weight'))
    return int(first.shape[1])


# -------------------------------------------------------------------- CLI

def _ensure_run(run, *, receipt_path, validation_count, cap_hours, user_note):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    config_path = run / 'BRIDGE_CONFIG.json'
    if config_path.is_file():
        config = read_json(config_path)
        if bridge_config_digest(config) != config['config_digest']:
            raise SystemExit('BRIDGE_CONFIG digest mismatch on disk')
    else:
        config = build_bridge_config(receipt_path=receipt_path,
                                     validation_count=validation_count)
        write_json(config_path, config)
    split_path = run / 'FTE_SPLIT.json'
    if not split_path.is_file():
        receipt = read_json(Path(config['source']['receipt']))
        split = teacher_only_split(receipt,
                                   validation_count=int(config['split']['validation_count']))
        split['source_receipt_sha256'] = config['source']['receipt_sha256']
        split['rule'] = config['split']['rule']
        write_json(split_path, split)
    return config


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')

    split_cmd = sub.add_parser('split', help='write BRIDGE_CONFIG + the '
                                             'teacher-only split (CPU only)')
    split_cmd.add_argument('--run', default=str(DEFAULT_RUN))
    split_cmd.add_argument('--receipt', default=str(DEFAULT_RECEIPT))
    split_cmd.add_argument('--validation-count', type=int, default=4)

    cache_cmd = sub.add_parser('cache-features')
    cache_cmd.add_argument('--run', default=str(DEFAULT_RUN))
    cache_cmd.add_argument('--receipt', default=str(DEFAULT_RECEIPT))
    cache_cmd.add_argument('--validation-count', type=int, default=4)
    cache_cmd.add_argument('--device', default='cuda')
    cache_cmd.add_argument('--cap-hours', type=float, default=None)
    cache_cmd.add_argument('--user-note', default=None)

    train_cmd = sub.add_parser('train')
    train_cmd.add_argument('--run', required=True)
    train_cmd.add_argument('--stage', choices=['pilot', 'full'], required=True)
    train_cmd.add_argument('--limit', type=int, default=None)
    train_cmd.add_argument('--device', default='cuda')
    train_cmd.add_argument('--cap-hours', type=float, default=None)
    train_cmd.add_argument('--user-note', default=None)

    replay_cmd = sub.add_parser('replay')
    replay_cmd.add_argument('--run', required=True)
    replay_cmd.add_argument('--episodes', type=int, default=REPLAY_EPISODES)
    replay_cmd.add_argument('--device', default='cuda')
    replay_cmd.add_argument('--cap-hours', type=float, default=None)
    replay_cmd.add_argument('--user-note', default=None)

    loop_cmd = sub.add_parser('closed-loop-train')
    loop_cmd.add_argument('--run', required=True)
    loop_cmd.add_argument('--episodes', type=int, default=REPLAY_EPISODES)
    loop_cmd.add_argument('--mode', default='h6')
    loop_cmd.add_argument('--no-images', action='store_true',
                          help='skip the few cam_top frames plan 5.C asks for')
    loop_cmd.add_argument('--device', default='cuda')
    loop_cmd.add_argument('--cap-hours', type=float, default=None)
    loop_cmd.add_argument('--user-note', default=None)
    perturb_cmd = sub.add_parser('perturb', help='plan 5.C action-accuracy '
                                              'sensitivity grid (4 states x 4 '
                                              'levels, capped)')
    perturb_cmd.add_argument('--run', required=True)
    perturb_cmd.add_argument('--episodes', type=int, default=REPLAY_EPISODES)
    perturb_cmd.add_argument('--device', default='cuda')
    perturb_cmd.add_argument('--cap-hours', type=float, default=None)
    perturb_cmd.add_argument('--user-note', default=None)

    cost_cmd = sub.add_parser('cost', help='plan 4.3 measured resident '
                                          'parameters and chunk latency')
    cost_cmd.add_argument('--run', required=True)
    cost_cmd.add_argument('--windows', type=int, default=48)
    cost_cmd.add_argument('--device', default='cuda')
    cost_cmd.add_argument('--cap-hours', type=float, default=None)
    cost_cmd.add_argument('--user-note', default=None)

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0
    from research.skill_recovery import common

    if args.command == 'split':
        config = _ensure_run(args.run, receipt_path=Path(args.receipt),
                             validation_count=args.validation_count,
                             cap_hours=None, user_note=None)
        split = read_json(Path(args.run) / 'FTE_SPLIT.json')
        print(json.dumps({'run': str(args.run),
                          'config_digest': config['config_digest'],
                          'train_episodes': len(split['train']),
                          'validation_episodes': len(split['validation'])},
                         indent=2))
        return 0

    run = Path(args.run)
    config = read_json(run / 'BRIDGE_CONFIG.json')
    if bridge_config_digest(config) != config['config_digest']:
        raise SystemExit('BRIDGE_CONFIG digest mismatch')
    if args.cap_hours is None or not args.user_note:
        raise SystemExit('pass --cap-hours and --user-note for this stage')
    action = {'cache-features': 'fte-cache-features', 'train': 'fte-train',
              'replay': 'fte-replay', 'perturb': 'fte-perturb',
              'cost': 'fte-cost',
              'closed-loop-train': 'fte-closed-loop'}[args.command]
    stage_name = 'train_' + args.stage if args.command == 'train' else args.command
    budget = common.StageBudget(run, stage_name, args.cap_hours,
                                config['config_digest'], args.user_note, action)

    if args.command == 'cache-features':
        manifest = cache_features(run=run, device=args.device, budget=budget)
        print(json.dumps({'episodes_cached': len(manifest['episodes']),
                          'feature_dim': manifest['feature_dim'],
                          'extraction_seconds': round(manifest['extraction_seconds'], 1)},
                         indent=2))
        return 0
    if args.command == 'train':
        result = train_head(run=run, stage=args.stage, device=args.device,
                            budget=budget, limit=args.limit)
        print(json.dumps({'stage': result['stage'], 'status': result['status'],
                          'updates_done': result['updates_done'],
                          'fit_screen': result['fit_screen']}, indent=2))
        return 0
    if args.command == 'replay':
        payload = replay_training_initial_states(run=run, device=args.device,
                                                 budget=budget,
                                                 episodes=args.episodes)
        print(json.dumps({'replay_successes': payload['replay_successes'],
                          'episodes': len(payload['episodes'])}, indent=2))
        return 0
    if args.command == 'closed-loop-train':
        payload = closed_loop_training_initial_states(
            run=run, device=args.device, budget=budget, episodes=args.episodes,
            mode=args.mode, record_images=not args.no_images)
        print(json.dumps({'successes': payload['successes'],
                          'episodes': len(payload['episodes'])}, indent=2))
        return 0
    if args.command == 'perturb':
        payload = perturbation_sensitivity(run=run, device=args.device,
                                           budget=budget,
                                           episodes=args.episodes)
        print(json.dumps({'cells': len(payload['cells']),
                          'summary': payload['summary']}, indent=2))
        return 0
    if args.command == 'cost':
        payload = measure_bridge_cost(run=run, device=args.device,
                                      windows=args.windows, budget=budget)
        print(json.dumps({key: payload[key] for key in (
            'windows_measured', 'resident_parameters_total',
            'conditioning_encoder_parameters', 'denoiser_parameters_resident',
            'denoiser_is_resident', 'lightweight_claim', 'chunk_latency_ms')},
            indent=2))
        return 0
    return 0


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    from research.skill_recovery.common import detach_entry
    if detach_entry('research.skill_recovery.teacher_feature_bridge', args, DEFAULT_RUN):
        return 0
    if not args or args[0] == 'split' or '--help' in args:
        return _main(args)
    run = Path(args[args.index('--run') + 1]) if '--run' in args else DEFAULT_RUN
    device = args[args.index('--device') + 1] if '--device' in args else 'cuda'
    from research.skill_recovery.common import worker_session
    with worker_session(run, stage=args[0], device=device):
        return _main(args)


if __name__ == '__main__':
    raise SystemExit(main())
