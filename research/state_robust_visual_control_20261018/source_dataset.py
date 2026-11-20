"""Source-aware ACT batch adapter for the two-source P2 candidate."""
from pathlib import Path

import numpy as np

from .masking import condition_inputs


def _normalise(value, stat):
    return (value - np.asarray(stat['mean'], dtype=np.float32)) / np.asarray(stat['std'], dtype=np.float32)


class SourceDataset:
    """Read one immutable source bundle; FULL/MASK changes only normalized state."""

    def __init__(self, bundle, split, condition):
        if split not in ('train', 'validation'):
            raise ValueError('Only train and validation are admitted')
        if condition not in ('FULL', 'MASK'):
            raise ValueError('Only FULL and MASK are registered')
        self.bundle = bundle
        self.condition = condition
        self.stats = bundle['stats']
        self.rows = [dict(row) for row in bundle['rows'] if row['split'] == split]
        for row in self.rows:
            # Reuse the verified ACT validation helper's terminology without
            # changing the immutable source bundle on disk.
            row.setdefault('frames', row['steps'])
            row.setdefault('episode_id', row['id'])
        if not self.rows:
            raise ValueError('Empty source split')
        self.arrays = []
        for row in self.rows:
            base = Path(row.get('folder', row.get('cache')))
            arrays = {name: np.load(base / (name + '.npy'), mmap_mode='r', allow_pickle=False)
                      for name in ('cam_top', 'cam_side', 'joint_state', 'action_xy')}
            steps = int(row['steps'])
            if arrays['cam_top'].shape[0] < steps or arrays['cam_side'].shape[0] < steps:
                raise ValueError('Insufficient RGB observations')
            if arrays['joint_state'].shape[0] < steps or arrays['action_xy'].shape[0] < steps:
                raise ValueError('Insufficient state/action rows')
            if arrays['cam_top'].shape[1:] != (224, 224, 3) or arrays['cam_top'].dtype != np.uint8:
                raise ValueError('RGB source contract')
            if arrays['joint_state'].shape[1:] != (5,) or arrays['action_xy'].shape[1:] != (2,):
                raise ValueError('State/action source contract')
            self.arrays.append(arrays)

    def batch_numpy(self, indices):
        out = {key: [] for key in ('observation.images.cam_top', 'observation.images.cam_side',
                                   'observation.state', 'action', 'action_is_pad')}
        for episode, t in indices:
            row = self.rows[episode]
            arrays = self.arrays[episode]
            steps = int(row['steps'])
            if not 0 <= t < steps:
                raise ValueError('Anchor outside source episode')
            images = {}
            for camera in ('cam_top', 'cam_side'):
                raw = np.asarray(arrays[camera][t])
                images[camera] = (raw.astype(np.float32).transpose(2, 0, 1) / 255.0 -
                                  np.asarray([.485, .456, .406], dtype=np.float32)[:, None, None]) / \
                                 np.asarray([.229, .224, .225], dtype=np.float32)[:, None, None]
            state = _normalise(np.asarray(arrays['joint_state'][t], dtype=np.float32), self.stats['state'])
            normalized = condition_inputs({
                'observation.images.cam_top': images['cam_top'],
                'observation.images.cam_side': images['cam_side'],
                'observation.state': state,
            }, self.condition)
            for key in ('observation.images.cam_top', 'observation.images.cam_side', 'observation.state'):
                out[key].append(normalized[key])
            action_idx = np.arange(t, t + 16)
            pad = action_idx >= steps
            clipped = np.minimum(action_idx, steps - 1)
            actions = np.asarray(arrays['action_xy'][clipped], dtype=np.float32)
            out['action'].append(_normalise(actions, self.stats['action']))
            out['action_is_pad'].append(pad)
        return {key: np.stack(values) for key, values in out.items()}

    def batch(self, indices, device):
        import torch
        return {key: torch.from_numpy(value).to(device)
                for key, value in self.batch_numpy(indices).items()}
