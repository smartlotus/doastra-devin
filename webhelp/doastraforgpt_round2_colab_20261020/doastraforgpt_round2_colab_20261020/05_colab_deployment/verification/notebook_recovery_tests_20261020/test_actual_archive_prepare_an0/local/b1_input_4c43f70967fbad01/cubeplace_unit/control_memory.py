"""Causal, executed-action control channels for the capacity-matched comparison."""
import numpy as np

RESET_TARGET = np.asarray([.22, -.04, .09], dtype=np.float64)
CHANNEL_SCALE = .1
MODES = ('zero_v1', 'executed_target_v1')


def append_channels(normalized_batch, channels):
    """Append fixed-scale channels after joint and goal normalization."""
    import torch
    batch = dict(normalized_batch)
    state = batch['observation.state']
    value = torch.as_tensor(channels, device=state.device, dtype=state.dtype)
    if state.shape[-1] != 8 or value.shape != (*state.shape[:-1], 3) or not torch.isfinite(value).all():
        raise ValueError('Expected normalized 8D state and aligned 3D control channels')
    batch['observation.state'] = torch.cat([state, value], dim=-1)
    return batch


def causal_channels(actions, *, max_delta=.008, mode='executed_target_v1'):
    """Return n+1 observation channels: row t contains actions strictly before t."""
    if mode not in MODES or not np.isfinite(max_delta) or max_delta <= 0:
        raise ValueError('Invalid control-memory contract')
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 4 or not np.isfinite(actions).all() or (np.abs(actions) > 1).any():
        raise ValueError('Expected executed normalized actions shaped (n,4)')
    result = np.zeros((len(actions) + 1, 3), dtype=np.float64)
    if mode == 'executed_target_v1':
        result[1:] = np.cumsum(actions[:, :3], axis=0) * max_delta / CHANNEL_SCALE
    return result.astype(np.float32)


class ControlMemory:
    """Update only after an accepted env.step; serialize alongside episode state."""

    def __init__(self, mode, *, max_delta=.008):
        causal_channels(np.empty((0, 4)), max_delta=max_delta, mode=mode)
        self.mode, self.max_delta = mode, float(max_delta)
        self.reset()

    def reset(self):
        self.displacement = np.zeros(3, dtype=np.float64)
        self.executed_steps = 0

    def commit(self, executed_action):
        action = np.asarray(executed_action, dtype=np.float64)
        if action.shape != (4,) or not np.isfinite(action).all() or (np.abs(action) > 1).any():
            raise ValueError('Commit requires the clipped, accepted action')
        self.displacement += action[:3] * self.max_delta
        self.executed_steps += 1

    def channel(self):
        if self.mode == 'zero_v1':
            return np.zeros(3, dtype=np.float32)
        return (self.displacement / CHANNEL_SCALE).astype(np.float32)

    def state(self):
        return {'schema': 'control-memory-v1', 'mode': self.mode, 'max_delta': self.max_delta,
                'executed_steps': self.executed_steps, 'displacement': self.displacement.tolist()}

    def restore(self, state):
        if (state['schema'], state['mode'], state['max_delta']) != ('control-memory-v1', self.mode, self.max_delta):
            raise ValueError('Control-memory identity mismatch')
        value = np.asarray(state['displacement'], dtype=np.float64)
        steps = state['executed_steps']
        if value.shape != (3,) or not np.isfinite(value).all() or type(steps) is not int or steps < 0:
            raise ValueError('Invalid control-memory checkpoint')
        if (np.abs(value) > steps * self.max_delta + 1e-12).any():
            raise ValueError('Displacement exceeds executed-action bound')
        self.displacement, self.executed_steps = value.copy(), steps
