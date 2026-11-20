"""Observation-only pi0 serving seam; environment and checkpoint stay caller-owned."""
from __future__ import annotations
import numpy as np
from research.pi0_min_train_20261021.core import CAMERAS, TASK

STATE_NAMES = ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')


def statistics(stats, key, width):
    mean = np.asarray(stats[key]['mean'], dtype=np.float32)
    std = np.asarray(stats[key]['std'], dtype=np.float32)
    if mean.shape != (width,) or std.shape != (width,):
        raise ValueError('Statistics dimension differs')
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('Nonfinite or nonpositive statistics')
    return mean, std


def observation_batch(raw, stats, tokenizer, device='cpu'):
    """Requires only current raw cameras/state, never action or task truth."""
    import torch
    if set(raw) != {*CAMERAS, 'observation.state'}:
        raise ValueError('Only current cameras and state may enter serving')
    batch = {}
    for key in CAMERAS:
        value = np.asarray(raw[key])
        if value.shape != (1, 224, 224, 3) or value.dtype != np.uint8:
            raise ValueError('Raw RGB224 uint8 required')
        batch[key] = torch.from_numpy(value.copy()).permute(0, 3, 1, 2).float().to(device) / 255
    state = np.asarray(raw['observation.state'], dtype=np.float32)
    if state.shape != (1, 5) or not np.isfinite(state).all():
        raise ValueError('Finite state5 required')
    mean, std = statistics(stats, 'state', 5)
    batch['observation.state'] = torch.from_numpy((state - mean) / std).to(device)
    tokens = tokenizer([TASK], padding='max_length', max_length=48,
                       truncation=True, return_tensors='pt')
    batch['observation.language.tokens'] = tokens['input_ids'].to(device)
    batch['observation.language.attention_mask'] = tokens['attention_mask'].bool().to(device)
    return batch


def physical_chunk(normalized, stats):
    """Native predict_action_chunk already unpads to action2; reject other ABIs."""
    value = np.asarray(normalized, dtype=np.float32)
    if value.shape != (1, 16, 2) or not np.isfinite(value).all():
        raise ValueError('Finite native B1,H16,action2 output required')
    mean, std = statistics(stats, 'action', 2)
    physical = value[0] * std + mean
    if not np.isfinite(physical).all():
        raise ValueError('Nonfinite physical action')
    return physical


class Server:
    """Implements rollout's chunk(window) ABI using only its last observation.

    The existing rollout owns H6 queueing and physical action legality. This
    adapter does not instantiate a model, reset a world, clip, or run training.
    """
    def __init__(self, policy, stats, tokenizer, device='cuda'):
        self.policy, self.stats, self.tokenizer, self.device = policy, stats, tokenizer, device
        self.inputs, self.normalized_chunks, self.physical_chunks = [], [], []

    def reset(self):
        self.policy.reset()
        self.inputs.clear(); self.normalized_chunks.clear(); self.physical_chunks.clear()

    def chunk(self, window):
        import torch
        if not window:
            raise ValueError('Current observation missing')
        frame = window[-1]
        raw = {key: np.asarray(frame[key.rsplit('.', 1)[1]])[None] for key in CAMERAS}
        raw['observation.state'] = np.asarray([[frame[n] for n in STATE_NAMES]], np.float32)
        batch = observation_batch(raw, self.stats, self.tokenizer, self.device)
        with torch.inference_mode():
            value = self.policy.predict_action_chunk(batch).float().cpu().numpy()
        physical = physical_chunk(value, self.stats)
        self.inputs.append({k: v.detach().cpu().clone() for k, v in batch.items()})
        self.normalized_chunks.append(value.copy())
        self.physical_chunks.append(physical.copy())
        return physical

    def synchronize(self):
        import torch
        if str(self.device).startswith('cuda'):
            torch.cuda.synchronize(self.device)
