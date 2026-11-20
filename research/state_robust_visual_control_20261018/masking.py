"""One normalized-state intervention shared by ACT datasets and serving observations."""
import numpy as np

from research import short01_act_data_20261017 as original

STATE = 'observation.state'
CAMERAS = ('observation.images.cam_top', 'observation.images.cam_side')
TRAIN_KEYS = set(CAMERAS) | {STATE, 'action', 'action_is_pad'}
OBS_KEYS = set(CAMERAS) | {STATE}


def condition_inputs(normalized, condition):
    """Replace only an already-normalized state, without changing the caller's arrays.

    All callers pass through this function after the existing adapter. Zero here
    means the training mean in raw coordinates; raw physical zero is not used.
    No private truth fields may cross this interface, even in FULL mode.
    """
    if condition not in ('FULL', 'MASK'):
        raise ValueError('Condition must be FULL or MASK; no unregistered dropout')
    if set(normalized) not in (OBS_KEYS, TRAIN_KEYS):
        raise ValueError('Unexpected learner input fields, including possible privileged truth')
    state = normalized[STATE]
    if not isinstance(state, np.ndarray) or state.dtype != np.float32:
        raise ValueError('Expected normalized float32 state from the pinned adapter')
    if state.ndim not in (1, 2) or state.shape[-1] != 5 or not np.isfinite(state).all():
        raise ValueError('Invalid state dimensions or values')
    output = dict(normalized)
    if condition == 'MASK':
        output[STATE] = np.zeros_like(state)
    return output


def observation_numpy(images, joints, stats, condition):
    return condition_inputs(original.observation_numpy(images, joints, stats), condition)


class Dataset(original.Dataset):
    def __init__(self, manifest, split, condition):
        if split not in ('train', 'validation'):
            raise ValueError('Only the pinned train/validation splits are admitted')
        if condition not in ('FULL', 'MASK'):
            raise ValueError('Unregistered state-input condition')
        super().__init__(manifest, split)
        self.condition = condition

    def batch_numpy(self, indices):
        return condition_inputs(super().batch_numpy(indices), self.condition)
