"""L1_VISUAL_SHIFT_PILOT_V1: the frozen training-only whole-image translation.

This module holds the pure transform, the private augmentation RNG and the border-fixture
renderer. It imports no torch, no policy, no simulator and starts no GPU work, so the admission
session and the test suite can exercise the exact operator that training uses.

Frozen specification (webhelp/r6/NEXT_CANDIDATE_CHARTER_AFTER_P0.md section 3 and
plans/20260928_visual_shift/LOCAL_RESEARCH_PLAN.md section 3). Nothing here may be tuned after a
pilot outcome: amplitude, probability, padding mode and offset range are engineering constants of
this one comparison.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

PROTOCOL = 'l1-visual-shift-pilot-v1'
SCHEMA = 'l1-visual-shift-spec-v1'

# --- frozen transform constants -------------------------------------------------------------
IMAGE_HW = (224, 224)
PAD_PIXELS = 8
MAX_OFFSET = 8
ENABLE_PROBABILITY = 0.5
PADDING = 'replicate'
PLACEMENT = 'after_255_chw_conversion_before_image_normalization'
CAMERAS = ('cam_top', 'cam_side')
# The r6 charter places the augmentation after the deterministic 224x224 conversion and any
# inherited non-spatial augmentation, but before image normalization. The local pipeline normalizes
# inside the lerobot pre-processor, so the operator sees [0,1] float images.
INPUT_DOMAIN = '[0,1]_float32_CHW'
RNG_ALGORITHM = 'numpy.random.Generator(PCG64) seeded from a protocol-bound digest'

SHIFTED_CONDITIONS = ('joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020')
EVALUATION_CONDITIONS = ('home',) + SHIFTED_CONDITIONS


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def spec():
    """The machine-readable augmentation specification, bound to the exact local call chain."""
    return {
        'schema': SCHEMA,
        'protocol': PROTOCOL,
        'arm': 'T',
        'training_only': True,
        'probability_per_sample': ENABLE_PROBABILITY,
        'shared_enable_across_cameras': True,
        'pad_pixels': PAD_PIXELS,
        'padding': PADDING,
        'offset_range_inclusive': [-MAX_OFFSET, MAX_OFFSET],
        'offsets_per_camera_when_enabled': (2 * MAX_OFFSET + 1) ** 2,
        'camera_offsets': 'independent',
        'history_offsets': 'shared_per_camera',
        'crop_origin': '[pad+dy, pad+dx]',
        'output_hw': list(IMAGE_HW),
        'output_dtype': 'float32',
        'input_domain': INPUT_DOMAIN,
        'placement': PLACEMENT,
        'action_targets': 'unchanged_absolute_mocap_xy',
        'interpolation': 'none',
        'resize': 'none',
        'reflection_rotation': 'none',
        'evaluation_augmentation': 'always_disabled',
        'test_time_crop_averaging': 'none',
        'rng': RNG_ALGORITHM,
        'draw_order': 'one Bernoulli per sampled example; offsets are drawn only when enabled',
        'central_region_retained': [224 - 2 * PAD_PIXELS, 224 - 2 * PAD_PIXELS],
        'not_invertible_border_loss': True,
        'perturbs_robot_and_background': True,
    }


# --- pure operators --------------------------------------------------------------------------
def _check_image(image, pad):
    if image.shape[-2:] != IMAGE_HW:
        raise ValueError('the frozen transform is only defined on 224x224 images')
    if image.ndim not in (2, 3, 4):
        raise ValueError('expected (H,W), (C,H,W) or (T,C,H,W)')
    if not (-pad <= pad and pad >= 0):
        raise ValueError('padding must be nonnegative')


def shift_image(image, dy, dx, pad=PAD_PIXELS):
    """Replicate-pad `image` by `pad` on every side and crop from the origin (pad+dy, pad+dx).

    `image` is a (H,W) or (C,H,W) array. Positive dy/dx move the crop origin, so visible content
    moves in the opposite direction. Shape and dtype are preserved; replicate padding copies border
    pixels, so no value outside the original range is introduced.
    """
    image = np.asarray(image)
    _check_image(image, pad)
    if not (-pad <= dy <= pad and -pad <= dx <= pad):
        raise ValueError('offset outside the frozen [-%d,+%d] range' % (pad, pad))
    padded = np.pad(image, ((0, 0),) * (image.ndim - 2) + ((pad, pad), (pad, pad)), mode='edge')
    out = padded[..., pad + dy:pad + dy + IMAGE_HW[0], pad + dx:pad + dx + IMAGE_HW[1]]
    return np.ascontiguousarray(out)


def reference_pad_and_slice(image, dy, dx, pad=PAD_PIXELS):
    """An independent pad-and-slice reference used only to check `shift_image`.

    Built from explicit edge-replication columns instead of np.pad so a fault in the implementation
    cannot silently agree with itself.
    """
    image = np.asarray(image)
    _check_image(image, pad)
    if not (-pad <= dy <= pad and -pad <= dx <= pad):
        raise ValueError('offset outside the frozen range')
    padded = np.concatenate([image[..., :, :1]] * pad + [image] + [image[..., :, -1:]] * pad, axis=-1)
    padded = np.concatenate([padded[..., :1, :]] * pad + [padded] + [padded[..., -1:, :]] * pad, axis=-2)
    out = padded[..., pad + dy:pad + dy + IMAGE_HW[0], pad + dx:pad + dx + IMAGE_HW[1]]
    return np.ascontiguousarray(out)


def all_offsets(pad=MAX_OFFSET):
    """Every allowed (dy,dx) pair in a fixed order: 17x17 = 289 per camera."""
    return [(dy, dx) for dy in range(-pad, pad + 1) for dx in range(-pad, pad + 1)]


def shift_history(frames, dy, dx, pad=PAD_PIXELS):
    """Apply one camera-specific offset to every history frame of one example (rule 6)."""
    frames = np.asarray(frames)
    if frames.ndim == 3:
        return shift_image(frames, dy, dx, pad)
    if frames.ndim == 4:
        return np.stack([shift_image(frame, dy, dx, pad) for frame in frames])
    raise ValueError('expected (C,H,W) or (T,C,H,W)')


# --- private RNG -----------------------------------------------------------------------------
def augmentation_seed(*parts):
    """A protocol-bound integer seed. It is derived, never taken from a global stream."""
    return int(digest(list(parts))[:16], 16)


class AugmentationRNG:
    """A dedicated, checkpointable offset generator that touches no global RNG stream.

    The generator is a private numpy Generator (PCG64). Python's, NumPy's and torch's global
    streams, the sample stream and the policy's dropout/CVAE streams are never advanced, so adding
    the augmentation cannot move the control's sampling or the treatment's initialization.
    """

    def __init__(self, seed, label='augmentation'):
        if type(seed) is not int or seed < 0:
            raise ValueError('augmentation seed must be a nonnegative integer')
        self.seed = int(seed)
        self.label = str(label)
        self.generator = np.random.default_rng(self.seed)

    def state(self):
        return {'schema': 'augmentation-rng-state-v1', 'label': self.label, 'seed': self.seed,
                'algorithm': 'PCG64',
                'bit_generator_state': copy.deepcopy(self.generator.bit_generator.state)}

    def restore(self, state):
        if not isinstance(state, dict) or state.get('schema') != 'augmentation-rng-state-v1':
            raise ValueError('not an augmentation RNG state')
        if state.get('seed') != self.seed or state.get('label') != self.label:
            raise ValueError('augmentation RNG identity differs')
        restored = np.random.Generator(np.random.PCG64())
        restored.bit_generator.state = copy.deepcopy(state['bit_generator_state'])
        self.generator = restored

    def draw_batch(self, count):
        """Offsets for `count` sampled examples, in example order.

        One Bernoulli per sampled example. If it is false, both cameras are preserved exactly and
        no offset is drawn for that example. If it is true, each camera independently draws its own
        (dy,dx) uniformly from the frozen inclusive range, zero included. Offsets are attached to
        sampled-example occurrences, not to demonstrations.
        """
        if type(count) is not int or count < 1:
            raise ValueError('a positive sample count is required')
        enabled = self.generator.random(count) < ENABLE_PROBABILITY
        cam_top = {}
        cam_side = {}
        for index in np.flatnonzero(enabled):
            dy_top, dx_top, dy_side, dx_side = self.generator.integers(
                -MAX_OFFSET, MAX_OFFSET + 1, size=4)
            cam_top[int(index)] = (int(dy_top), int(dx_top))
            cam_side[int(index)] = (int(dy_side), int(dx_side))
        return {'count': int(count), 'enabled': [bool(v) for v in enabled],
                'cam_top': cam_top, 'cam_side': cam_side}


class VisualShift:
    """The training-only transform bound to one private RNG, plus its checkpointable identity."""

    def __init__(self, rng, enabled=True):
        if not isinstance(rng, AugmentationRNG):
            raise ValueError('an AugmentationRNG is required')
        self.rng = rng
        self.enabled = bool(enabled)

    def identity(self):
        return {'augmentation': spec(), 'rng_label': self.rng.label, 'rng_seed': self.rng.seed,
                'rng_algorithm': RNG_ALGORITHM, 'enabled': self.enabled}

    def state(self):
        return self.rng.state()

    def restore(self, state):
        self.rng.restore(state)

    def offsets(self, count):
        """Offsets for one micro-batch of `count` sampled examples."""
        if not self.enabled:
            raise ValueError('offsets are only defined while augmentation is enabled')
        return self.rng.draw_batch(count)

    def apply_batch(self, images_by_camera):
        """Shift both cameras of one micro-batch and return a new {camera: array} mapping.

        `images_by_camera` maps each camera name to an array shaped [B,3,H,W] (or [B,T,3,H,W]); each
        camera uses its own offset, shared across that example's history frames. Exactly one draw
        of the private RNG is consumed per micro-batch.
        """
        drawn = self.offsets(images_by_camera[CAMERAS[0]].shape[0]) \
            if set(images_by_camera) == set(CAMERAS) else None
        if drawn is None or images_by_camera[CAMERAS[1]].shape[0] != drawn['count']:
            raise ValueError('both cameras must be present with a matching batch size')
        return self.apply_with(drawn, images_by_camera)

    def apply_with(self, drawn, images_by_camera):
        """Apply an already-drawn offset set, so no further RNG draw happens."""
        if drawn['count'] != images_by_camera[CAMERAS[0]].shape[0]:
            raise ValueError('the drawn offset count differs from the batch size')
        result = {}
        for camera, offsets in (('cam_top', drawn['cam_top']), ('cam_side', drawn['cam_side'])):
            images = np.asarray(images_by_camera[camera])
            if images.shape[-2:] != IMAGE_HW or images.dtype != np.float32:
                raise ValueError('the frozen transform expects float32 224x224 images')
            out = np.array(images, copy=True)
            for index, (dy, dx) in offsets.items():
                out[index] = shift_history(images[index], dy, dx)
            result[camera] = out
        return result


# --- border fixtures ------------------------------------------------------------------------
def render_border_fixtures(demo_ids, cache_of, out_dir, pad=PAD_PIXELS,
                           frames=('first', 'middle', 'last')):
    """Render original plus the four extreme offsets for the fixed admission fixture set.

    Only existing cached demonstration images are read; no simulator, renderer or policy is used.
    """
    try:
        from PIL import Image
    except Exception as exc:  # pragma: no cover - PIL ships with the runtime
        raise RuntimeError('PIL is required to write border fixtures') from exc
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extremes = [(-pad, -pad), (-pad, pad), (pad, -pad), (pad, pad)]
    manifest = {'schema': 'l1-visual-shift-border-fixtures-v1', 'protocol': PROTOCOL,
                'fixture_selection': {'demo_ids': list(demo_ids), 'frames': list(frames),
                                      'cameras': list(CAMERAS)},
                'pad_pixels': pad,
                'variants': ['original'] + [f'dy{dy:+d}_dx{dx:+d}' for dy, dx in extremes],
                'files': [], 'limits': [
                    'Limited engineering inspection of fixed frames; not a proof that every task cue '
                    'survives every allowed offset, and not an annotation dataset.',
                    'Rendered from existing cached demonstration images only; no simulator work.']}
    for demo in demo_ids:
        cache = Path(cache_of(demo))
        for camera in CAMERAS:
            with open(cache / (camera + '.npy'), 'rb') as handle:
                array = np.load(handle)
            n = array.shape[0]
            picks = {'first': 0, 'middle': n // 2, 'last': n - 1}
            for label in frames:
                index = picks[label]
                # The cache stores HWC; the operator is defined on (C,H,W).
                base = np.ascontiguousarray(np.asarray(array[index]).transpose(2, 0, 1)).astype(np.float32) / 255.0
                stem = f'{demo[:12]}_{camera}_{label}{index:04d}'
                variants = [('original', base)] + [
                    (f'dy{dy:+d}_dx{dx:+d}', shift_image(base, dy, dx, pad)) for dy, dx in extremes]
                for name, image in variants:
                    path = out_dir / f'{stem}_{name}.png'
                    shown = np.clip(np.ascontiguousarray(image.transpose(1, 2, 0)) * 255.0 + 0.5, 0, 255)
                    Image.fromarray(shown.astype(np.uint8)).save(path)
                    manifest['files'].append({'demo_id': demo, 'camera': camera, 'frame_label': label,
                                              'frame_index': int(index), 'variant': name,
                                              'path': str(path.relative_to(ROOT))})
    manifest['file_count'] = len(manifest['files'])
    return manifest
