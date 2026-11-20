"""Pure input and action checks for the original SO100 AB-B interface."""

import hashlib
import struct

import numpy as np


CAMERAS = ('cam_top', 'cam_side')
RGB_SHAPE = (224, 224, 3)
# Native observation order from env_gym_ee.PushT and skill_recovery.common.
STATE_NAMES = ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')


def prepare_history(previous, current, *, previous_step, current_step):
    """Copy the allowed inputs and identify the declared control-step window.

    The caller assigns step labels when capturing native observations. At
    reset the input is a repeated frame at (0, 0). Thereafter use (t-1, t).
    """
    if type(previous_step) is not int or type(current_step) is not int:
        raise ValueError('history steps must be integers')
    if current_step < 0 or previous_step != max(0, current_step - 1):
        raise ValueError('expected adjacent control steps or a reset repeat')

    frames = []
    frame_hashes = []
    for observation in (previous, current):
        frame = {}
        frame_hash = hashlib.sha256()
        for name in CAMERAS:
            image = np.asarray(observation.get(name))
            if image.shape != RGB_SHAPE or image.dtype != np.uint8:
                raise ValueError(f'{name} must be native 224x224 uint8 RGB')
            frame[name] = image.copy(order='C')
            frame_hash.update(frame[name].tobytes())
        for name in STATE_NAMES:
            value = np.asarray(observation.get(name))
            if value.shape != () or value.dtype.kind not in 'fiu':
                raise ValueError(f'{name} must be a finite joint scalar')
            joint = float(value)
            if not np.isfinite(joint):
                raise ValueError(f'{name} must be a finite joint scalar')
            frame[name] = joint
            frame_hash.update(struct.pack('<d', joint))
        frames.append(frame)
        frame_hashes.append(frame_hash.digest())

    if current_step == 0 and frame_hashes[0] != frame_hashes[1]:
        raise ValueError('reset history must repeat the same RGB and joints')
    identity = hashlib.sha256(b'ab-b-so100-history-v1\0')
    identity.update(f'{previous_step},{current_step}\0'.encode('ascii'))
    for frame_hash in frame_hashes:
        identity.update(frame_hash)
    return frames, identity.hexdigest()


def executed_absolute_xy(source, postprocessed_xy, *, lower_m, upper_m):
    """Return a private float32 H6 block of absolute mocap targets in metres.

    Call after the source-specific inverse normalization. The frozen bounds
    apply to executed lanes. Out-of-envelope actions are rejected whole.
    """
    if source == 'ddim25':
        raw_shape, executed = (16, 2), slice(1, 7)
    elif source == 'fte6':
        raw_shape, executed = (6, 2), slice(None)
    else:
        raise ValueError('unknown AB-B action source')

    raw = np.asarray(postprocessed_xy)
    if raw.shape != raw_shape or raw.dtype.kind != 'f' or not np.isfinite(raw).all():
        raise ValueError(f'{source} must provide a finite physical {raw_shape} block')

    lower = np.asarray(lower_m)
    upper = np.asarray(upper_m)
    for bound in (lower, upper):
        if bound.shape != (2,) or bound.dtype.kind not in 'fiu' or not np.isfinite(bound).all():
            raise ValueError('action envelope must have two finite bounds per side')
    if np.any(lower >= upper):
        raise ValueError('action envelope must have positive span on each axis')

    with np.errstate(over='ignore'):
        chunk = raw[executed].astype(np.float32, copy=True, order='C')
    if not np.isfinite(chunk).all() or np.any(chunk < lower) or np.any(chunk > upper):
        raise ValueError('executed H6 exceeds the absolute XY envelope')
    return chunk
