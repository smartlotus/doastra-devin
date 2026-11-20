"""B1 legal-view adapter. Inputs are already normalized once, before Smol.

No model loading, provider calls, simulator imports, or environment stepping.
Use IDENTITY state/action/visual processor normalization downstream. Smol's
internal VLM image transform remains its model recipe, not ACT preprocessing.
"""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
# Existing B1 modules use the portable_unit absolute namespace. Select one
# explicit existing implementation, and reject a preloaded different version.
PORTABLE = ROOT / 'research/pusht_formal_act_20261024'
if str(PORTABLE) not in sys.path:
    sys.path.insert(0, str(PORTABLE))
from portable_unit import manifest as identity
if Path(identity.__file__).resolve() != PORTABLE / 'portable_unit/manifest.py':
    raise ImportError('Unexpected portable manifest implementation')
from research.b1_formal30_20261024.cubeplace_unit import adapter as b1
from research.b1_formal30_20261024.cubeplace_unit import vendor_data as data
from research.b1_formal30_20261024.cubeplace_unit.control_memory import ControlMemory
from research.smolvla_repair_20261018.core import masked_task_loss

TASK = 'Pick up the cube, place it on the target marker, release it, and withdraw the gripper.'
IMAGE_KEYS = data.FEATURES[1:3]
STATE_DIM, ACTION_DIM, HORIZON, EXECUTE = 11, 4, 16, 4


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _stats(stats):
    for key, width in [('observation.state', 6), ('action', 4)]:
        for name in ('mean', 'std'):
            value = np.asarray(stats[key][name], dtype=np.float64)
            if value.shape != (width,) or not np.isfinite(value).all():
                raise ValueError('Invalid statistics: ' + key)
            if name == 'std' and (value < 1e-3).any():
                raise ValueError('Statistics floor differs')


def _smol_images(batch):
    """Undo only the shared ACT ImageNet transform, retaining exact raw cameras."""
    result = dict(batch)
    for key in IMAGE_KEYS:
        x = result[key]
        mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
        std = x.new_tensor([.229, .224, .225])[None, :, None, None]
        result[key] = (x * std + mean).clamp(0, 1)
    return result


def canonical_batch(batch):
    allowed = {'observation.state', *IMAGE_KEYS, 'action', 'action_is_pad', 'task'}
    if set(batch) - allowed:
        raise ValueError('Unknown inputs or stale language tokens are forbidden')
    state = batch['observation.state']
    if state.ndim != 2 or state.shape[1] != 11 or not torch.isfinite(state).all():
        raise ValueError('Expected finite B x 11 normalized state')
    size = state.shape[0]
    if size < 1:
        raise ValueError('Empty batch')
    task = batch.get('task', TASK)
    if task != TASK and task != [TASK] * size:
        raise ValueError('Task text differs; never silently relabel PushT')
    for key in IMAGE_KEYS:
        x = batch[key]
        if x.shape != (size, 3, 128, 128) or not x.is_floating_point() or not torch.isfinite(x).all() or (x < 0).any() or (x > 1).any():
            raise ValueError('Expected RGB128 CHW float [0,1]')
    if ('action' in batch) != ('action_is_pad' in batch):
        raise ValueError('Labels require explicit time mask')
    if 'action' in batch:
        if batch['action'].shape != (size, 16, 4) or not torch.isfinite(batch['action']).all():
            raise ValueError('Expected finite B x 16 x 4 normalized actions')
        pad = batch['action_is_pad']
        if pad.shape != (size, 16) or pad.dtype != torch.bool or pad.all(1).any():
            raise ValueError('Invalid/all-padded time mask')
    return {**batch, 'task': [TASK] * size}


class BoundDataset:
    """Read-only consumer of an exact B1 manifest and fully checked legal arrays.

    expected_contract_id and expected_parent_sha256 must come from the owner's
    frozen input receipt, not be inferred from an arbitrary selected directory.
    Full verify includes base30 statistics reproduction and every declared file;
    a one-root ABI receipt cannot satisfy this constructor.
    """
    def __init__(self, root, manifest, *, expected_contract_id, expected_parent_sha256,
                 dose=30, partition='train'):
        self.root = Path(root).resolve()
        self.manifest = deepcopy(manifest)
        m = self.manifest
        if not _sha(expected_contract_id) or not _sha(expected_parent_sha256):
            raise ValueError('Explicit frozen contract/parent SHA required')
        if m['contract_id'] != expected_contract_id or m['parent_bundle_sha256'] != expected_parent_sha256:
            raise ValueError('Raw parent or split contract differs')
        if m.get('source_profile') != 'FRESH_SAME_CLOUD120_MAX133':
            raise ValueError('This adapter requires the fresh B1 source profile')
        if partition not in ('train', 'validation') or dose not in (30, 120):
            raise ValueError('Reserved test/unregistered dose forbidden')
        b1.metadata(m)
        _stats(m['stats'])
        for row in m['episodes']:
            if not _sha(row['source_manifest_sha256']) or not _sha(row['trace_sha256']):
                raise ValueError('Missing raw/source identity')
        self.verification = b1.verify(self.root, m)
        self.view = b1.dataset(self.root, m, dose=dose, partition=partition)
        self.binding = dict(contract_id=m['contract_id'], parent_bundle_sha256=m['parent_bundle_sha256'],
                            stats_sha256=m['data']['stats_sha256'], dose=dose, partition=partition,
                            episodes=[dict(id=r['id'], root=r['seed'], group=r['group'],
                              source_manifest_sha256=r['source_manifest_sha256'], trace_sha256=r['trace_sha256'])
                              for r in self.view.rows])

    def batch(self, indices, device='cpu'):
        if self.view is None:
            raise ValueError('Dataset is closed')
        if not indices:
            raise ValueError('Empty sample')
        for episode, t in indices:
            if type(episode) is not int or type(t) is not int or not 0 <= episode < len(self.view.rows):
                raise ValueError('Invalid episode index')
            row = self.view.rows[episode]
            if not 0 <= t < row['frames']:
                raise ValueError('Invalid pre-action anchor')
            for ref in row['files'].values():
                if identity.sha(identity.inside(self.root, ref['path'])) != ref['sha256']:
                    raise ValueError('Legal feature changed since admission')
        return canonical_batch(_smol_images(self.view.batch(indices, device)))

    def close(self):
        """Release read-only mmap handles, including on Windows."""
        if self.view is not None:
            for arrays in self.view.arrays:
                for value in arrays.values():
                    value._mmap.close()
            self.view = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def observation(joints, goal_xy, images, memory, stats, *, device='cpu'):
    """Serving boundary: caller supplies reset-known goal and accepted-action memory.

    Commit memory only after successful env.step, never on predicted chunks.
    No current object pose, contact, or future action is an input here.
    """
    _stats(stats)
    q, goal = np.asarray(joints), np.asarray(goal_xy)
    if q.shape != (6,) or goal.shape != (2,) or not np.isfinite(q).all() or not np.isfinite(goal).all():
        raise ValueError('Expected joint6 and reset goalXY')
    if not isinstance(memory, ControlMemory) or memory.mode != 'executed_target_v1' or memory.max_delta != .008:
        raise ValueError('Exact B1 accepted-action memory required')
    if set(images) != set(IMAGE_KEYS):
        raise ValueError('Exactly two legal cameras required')
    raw = {'observation.state': torch.tensor(np.concatenate([q, goal])[None], device=device)}
    for key in IMAGE_KEYS:
        a = np.asarray(images[key])
        if a.shape != (128, 128, 3) or a.dtype != np.uint8:
            raise ValueError('Raw uint8 HWC RGB128 required')
        raw[key] = torch.tensor(a.transpose(2, 0, 1)[None].copy(), device=device)
    batch = data.normalize(raw, stats, 'goal_position_v1')
    from research.b1_formal30_20261024.cubeplace_unit.control_memory import append_channels
    return canonical_batch(_smol_images(append_channels(batch, memory.channel()[None])))


def decode_actions(normalized, stats):
    """Inverse base30 normalization, then bound env commands; no metres conversion.

    env.step multiplies XYZ by .008 exactly once. Positive gripper closes;
    its jaw servo target is .4 * (1 - command[3]). Return all H16; consumer
    executes first four and observes again. Padded model coordinates are ignored.
    """
    _stats(stats)
    x = torch.as_tensor(normalized)
    if x.ndim != 3 or x.shape[1] != 16 or x.shape[-1] not in (4, 32):
        raise ValueError('Expected B x H16 x (4 or 32) prediction')
    x = x[..., :4]
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError('Nonfinite real action prediction')
    raw = x * x.new_tensor(stats['action']['std']) + x.new_tensor(stats['action']['mean'])
    return raw.clamp(-1, 1)


def padded_inputs(batch):
    """Explicit 32-wide representation for model integration diagnostics only.

    Native Smol accepts unpadded 11/4 features and does its own padding. Do not
    pass this output through canonical_batch or normalize it a second time.
    """
    batch = canonical_batch(batch)
    out = dict(batch)
    out['observation.state'] = torch.nn.functional.pad(batch['observation.state'], (0, 21))
    if 'action' in batch:
        out['action'] = torch.nn.functional.pad(batch['action'], (0, 28))
        out['action_valid_mask'] = (~batch['action_is_pad'])[..., None] & (torch.arange(32, device=batch['action'].device) < 4)
    out['state_valid_mask'] = torch.arange(32, device=batch['observation.state'].device) < 11
    return out


def task_loss(losses, is_pad):
    """Smol unreduced per-coordinate flow errors; excludes time AND width pads."""
    if losses.ndim != 3 or losses.shape[1:] != (16, 32):
        raise ValueError('Expected unreduced B x 16 x 32 Smol flow losses')
    if is_pad.shape != losses.shape[:2] or is_pad.dtype != torch.bool:
        raise ValueError('Explicit boolean time mask required')
    real = losses[..., :4]
    valid = (~is_pad)[..., None].expand_as(real)
    if not torch.isfinite(real[valid]).all():
        raise ValueError('Nonfinite valid-coordinate loss')
    # The reused reducer multiplies by the time mask. Zero masked NaN/Inf first.
    return masked_task_loss(torch.where(valid, real, 0), 4, is_pad)


def configure(config):
    """Wire a caller-owned SmolVLAConfig without loading weights or processors."""
    from lerobot.configs.types import FeatureType, PolicyFeature, NormalizationMode
    if config.type != 'smolvla':
        raise ValueError('Expected SmolVLAConfig')
    config.input_features = {'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(11,)),
                            **{k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128)) for k in IMAGE_KEYS}}
    config.output_features = {'action': PolicyFeature(type=FeatureType.ACTION, shape=(4,))}
    config.chunk_size, config.n_action_steps, config.n_obs_steps = 16, 4, 1
    config.max_state_dim, config.max_action_dim = 32, 32
    config.normalization_mapping = {k: NormalizationMode.IDENTITY for k in ('VISUAL', 'STATE', 'ACTION')}
    return config
