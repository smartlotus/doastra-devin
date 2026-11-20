"""G05 normalization contract and the compact student's input pipeline.

The compact student has no LeRobot processor graph of its own. Rather than
inventing a second normalization, this module re-implements *exactly* the
teacher preprocessor's arithmetic and provides a parity check against the real
``NormalizerProcessorStep``:

* ``MEAN_STD`` vision: ``(x - mean) / (std + eps)``
* ``MIN_MAX`` state/action: ``2 * (x - min) / (max - min) - 1`` with a zero-range
  denominator replaced by ``eps``

A probe on this machine reproduced the teacher preprocessor on a fixed
observation with max absolute difference 0.0 for both cameras and the state, so
"the student sees what the teacher sees" is a verified statement, not an
assumption. ``verify_preprocessor_parity`` re-runs that comparison on demand.

Everything here is numpy/torch only: no MuJoCo, no LeRobot import at module
level, so the CPU test suite can exercise it directly.
"""
from __future__ import annotations

import json
from pathlib import Path

EPS = 1e-8


def _require(condition, message):
    if not condition:
        raise ValueError(message)


class NormalizationContract:
    """The frozen normalization the student and the teacher targets share."""

    def __init__(self, document):
        self.document = document
        _require(document.get('source') == 'teacher_preprocessor',
                 'the contract source must be the teacher preprocessor')
        _require(document.get('eps') == EPS, 'the contract eps must be 1e-8')
        _require(document.get('modes') == {'VISUAL': 'MEAN_STD', 'STATE': 'MIN_MAX',
                                           'ACTION': 'MIN_MAX'},
                 'unregistered normalization mapping')
        _require(document.get('apply_once') is True,
                 'normalization must be applied exactly once')
        stats = document.get('stats') or {}
        images = stats.get('images') or {}
        _require(set(images) == {'cam_top', 'cam_side'},
                 'the contract must carry both camera channels')
        for camera, entry in images.items():
            _require(len(entry['mean']) == 3 and len(entry['std']) == 3,
                     f'{camera} must carry three per-channel mean/std values')
        for key, width in (('state', 5), ('action', 2)):
            entry = stats.get(key) or {}
            _require(len(entry.get('min', [])) == width
                     and len(entry.get('max', [])) == width,
                     f'{key} min/max must have width {width}')
        self.stats = stats
        self.eps = float(document['eps'])

    # ------------------------------------------------------------------ data
    @classmethod
    def from_protocol(cls, protocol):
        return cls(protocol['normalization'])

    @classmethod
    def from_file(cls, path):
        return cls(json.loads(Path(path).read_text(encoding='utf-8-sig')))

    # ------------------------------------------------------------- rendering
    def _as_tensor(self, values, device, dtype):
        import torch
        return torch.as_tensor(values, dtype=dtype, device=device)

    def image_shape(self, camera):
        return (3, 1, 1)

    def normalize_images(self, camera, tensor):
        """``(x - mean) / (std + eps)`` on a ``(..., 3, H, W)`` float tensor."""
        import torch
        mean = self._as_tensor(self.stats['images'][camera]['mean'],
                               tensor.device, tensor.dtype).view(3, 1, 1)
        std = self._as_tensor(self.stats['images'][camera]['std'],
                              tensor.device, tensor.dtype).view(3, 1, 1)
        return (tensor - mean) / (std + self.eps)

    def normalize_state(self, tensor):
        minimum = self._as_tensor(self.stats['state']['min'], tensor.device, tensor.dtype)
        maximum = self._as_tensor(self.stats['state']['max'], tensor.device, tensor.dtype)
        return 2 * (tensor - minimum) / self._range(minimum, maximum) - 1

    def normalize_action(self, tensor):
        minimum = self._as_tensor(self.stats['action']['min'], tensor.device, tensor.dtype)
        maximum = self._as_tensor(self.stats['action']['max'], tensor.device, tensor.dtype)
        return 2 * (tensor - minimum) / self._range(minimum, maximum) - 1

    def unnormalize_action(self, tensor):
        minimum = self._as_tensor(self.stats['action']['min'], tensor.device, tensor.dtype)
        maximum = self._as_tensor(self.stats['action']['max'], tensor.device, tensor.dtype)
        return (tensor + 1) / 2 * self._range(minimum, maximum) + minimum

    def _range(self, minimum, maximum):
        import torch
        span = maximum - minimum
        return torch.where(span == 0, torch.full_like(span, self.eps), span)

    def to_dict(self):
        return {'source': 'teacher_preprocessor', 'eps': self.eps,
                'modes': {'VISUAL': 'MEAN_STD', 'STATE': 'MIN_MAX', 'ACTION': 'MIN_MAX'},
                'apply_once': True, 'stats': self.stats}


def verify_teacher_files(protocol, hasher):
    """Re-hash every pinned teacher file. Returns the drifted file names."""
    drifted = []
    root = Path(protocol['teacher']['weights_path'])
    for name, pin in protocol['teacher']['files'].items():
        path = root / name
        if not path.is_file() or hasher(path) != pin['sha256']:
            drifted.append(name)
    if not drifted:
        pre = root / 'policy_preprocessor_step_3_normalizer_processor.safetensors'
        if hasher(pre) != protocol['teacher']['preprocessor_state']['sha256']:
            drifted.append(pre.name)
    return drifted


def verify_contract_against_teacher(protocol, contract):
    """The numeric contract must equal the teacher normalizer state on disk."""
    from safetensors.torch import load_file
    root = Path(protocol['teacher']['weights_path'])
    state = load_file(str(root / 'policy_preprocessor_step_3_normalizer_processor.safetensors'))
    wanted = {
        'observation.images.cam_top.mean': contract.stats['images']['cam_top']['mean'],
        'observation.images.cam_top.std': contract.stats['images']['cam_top']['std'],
        'observation.images.cam_side.mean': contract.stats['images']['cam_side']['mean'],
        'observation.images.cam_side.std': contract.stats['images']['cam_side']['std'],
        'observation.state.min': contract.stats['state']['min'],
        'observation.state.max': contract.stats['state']['max'],
        'action.min': contract.stats['action']['min'],
        'action.max': contract.stats['action']['max'],
    }
    mismatches = []
    for key, values in wanted.items():
        if key not in state:
            mismatches.append(f'{key}:missing')
            continue
        actual = [float(v) for v in state[key].flatten().tolist()]
        if any(abs(a - b) > 0 for a, b in zip(actual, values)):
            mismatches.append(f'{key}:value')
    return mismatches


def verify_preprocessor_parity(preprocessor, contract, observations, meta,
                               device='cpu', tolerance=0.0):
    """Compare the contract arithmetic with the real teacher preprocessor.

    ``observations`` is the raw environment frame produced by the PushT
    simulator (``cam_top``/``cam_side`` uint8 RGB plus the five joint scalars);
    ``meta`` is the LeRobot dataset metadata that defines the feature layout.
    Returns a dict of per-key max absolute differences. The measured value on
    this machine is 0.0 for both cameras and the state.
    """
    import numpy as np
    import torch
    from lerobot.policies.utils import build_inference_frame

    target = torch.device(device)
    frame = build_inference_frame(observation=observations, ds_features=meta.features,
                                  device=target)
    produced = preprocessor(frame)
    diffs = {}
    for camera in ('cam_top', 'cam_side'):
        raw = np.asarray(observations[camera], dtype=np.float32).transpose(2, 0, 1) / 255.0
        tensor = torch.from_numpy(raw).to(target).unsqueeze(0)
        mine = contract.normalize_images(camera, tensor)
        reference = produced[f'observation.images.{camera}']
        diffs[camera] = float((mine - reference).abs().max())
    state_names = ['Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll']
    state = torch.tensor([float(observations[name]) for name in state_names],
                         dtype=torch.float32, device=target).unsqueeze(0)
    mine = contract.normalize_state(state)
    reference = produced['observation.state']
    diffs['state'] = float((mine - reference).abs().max())
    if any(value > tolerance for value in diffs.values()):
        raise AssertionError(f'normalization parity failed: {diffs}')
    return diffs


def build_normalization_contract_document(protocol):
    """The standalone contract document written next to the protocol."""
    return {
        'schema': 'g05-normalization-contract-v1',
        'protocol_id': protocol['protocol_id'],
        'protocol_digest': None,
        'source': 'teacher_preprocessor',
        'eps': protocol['normalization']['eps'],
        'modes': protocol['normalization']['modes'],
        'apply_once': True,
        'stats': protocol['normalization']['stats'],
        'parity_evidence': protocol['normalization']['parity_evidence'],
        'note': 'generated from the frozen teacher checkpoint; the G05 protocol embeds the '
                'same numbers so the student input pipeline has one source of truth',
    }
