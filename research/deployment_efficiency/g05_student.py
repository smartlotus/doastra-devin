"""CompactACT-2F: the G05 compact student, its losses and its checkpoints.

Design rules that the tests enforce:

* the student consumes exactly the teacher's information contract - two temporal
  observations, two RGB cameras, a 5-D state, a 16-step action horizon with 6
  executed actions - and nothing else (no object/target ground truth);
* all actions are compared in physical action space;
* the teacher is a frozen tensor source, never an optimised module;
* padding lanes are masked out of every loss;
* checkpoints are atomic, carry the full training state and are identity-bound,
  so ``resume`` is exact rather than approximate.

Torch is imported lazily so the protocol/contract layers stay importable without
a GPU or a torch runtime.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import struct
import uuid
from pathlib import Path

STATE_KEYS = ('observation.state',)
IMAGE_KEYS = ('observation.images.cam_top', 'observation.images.cam_side')


def _torch():
    import torch
    return torch


# --------------------------------------------------------------------- model

def build_student(spec, contract, backbone_path=None, device='cpu', root=None):
    """Instantiate CompactACT-2F from the protocol's student block.

    When ``backbone_path`` is omitted the path is derived from the spec's pinned
    ``backbone_weights`` entry, so no caller can accidentally build a student
    with random vision features. Pass ``backbone_path=None`` explicitly through
    :func:`build_test_student` for the unit tests that replace the encoder.
    """
    if backbone_path is None:
        backbone_path = resolve_backbone_path(spec, root=root)
    model = CompactACT2F(spec, contract, backbone_path=backbone_path)
    return model.to(device)


def build_test_student(spec, contract, device='cpu'):
    """Randomly initialised student for unit tests that replace the encoder."""
    model = CompactACT2F(spec, contract, backbone_path=None)
    return model.to(device)


def resolve_backbone_path(spec, root=None):
    """Locate the pinned ImageNet cache file for this protocol's student block."""
    pin = (spec or {}).get('backbone_weights')
    if not pin:
        raise ValueError('the student spec must pin backbone_weights; a student without '
                         'the registered ImageNet initialization may not be built')
    if root is None:
        candidate = Path(__file__).resolve().parents[2]
        if not (candidate / pin['cache']).is_dir():
            raise ValueError('could not locate the pinned backbone cache from the module '
                             'location; pass root explicitly')
        root = candidate
    return Path(root) / pin['cache'] / pin['file']


class CompactACT2F(object):
    """Two-frame compact chunk transformer with a shared ResNet18 encoder."""

    MODULES = ('backbone', 'vision_proj', 'temporal_embed', 'camera_embed', 'state_proj',
               'encoder', 'decoder', 'action_query', 'action_head')

    def __init__(self, spec, contract, backbone_path=None):
        torch = _torch()
        nn = torch.nn
        self.spec = dict(spec)
        self.contract = contract

        self.hidden_dim = int(spec['hidden_dim'])
        self.horizon = int(spec['horizon'])
        self.n_obs_steps = 2
        self.cameras = ('cam_top', 'cam_side')

        # ONE shared encoder for both cameras: a single module, applied twice.
        # (Two ModuleDict slots pointing at the same object would give the
        # checkpoint two names for one tensor, which safetensors rejects.)
        self.backbone = self._make_backbone(backbone_path)
        self.vision_proj = nn.Linear(512, self.hidden_dim)
        self.temporal_embed = nn.Embedding(self.n_obs_steps, self.hidden_dim)
        self.camera_embed = nn.Embedding(len(self.cameras), self.hidden_dim)
        self.state_proj = nn.Linear(5, self.hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim, nhead=int(spec['n_heads']),
            dim_feedforward=int(spec['ffn_dim']), dropout=float(spec.get('dropout', 0.1)),
            activation='relu', batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer,
                                             num_layers=int(spec['encoder_layers']))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.hidden_dim, nhead=int(spec['n_heads']),
            dim_feedforward=int(spec['ffn_dim']), dropout=float(spec.get('dropout', 0.1)),
            activation='relu', batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer,
                                             num_layers=int(spec['decoder_layers']))
        self.action_query = nn.Embedding(self.horizon, self.hidden_dim)
        self.action_head = nn.Sequential(nn.Linear(self.hidden_dim, self.hidden_dim),
                                         nn.ReLU(),
                                         nn.Linear(self.hidden_dim, 2))
        self._reset_parameters()

    # ------------------------------------------------------------ structure
    def _make_backbone(self, backbone_path):
        """Build ResNet18 with the registered ImageNet initialization.

        The weights come from the project's verified local cache file. The hub
        directory is redirected to that cache and the file is checked before the
        call, so a missing or drifted weight file fails loudly instead of
        silently training from random vision features.

        ``backbone_path=None`` yields a randomly initialised ResNet18 and exists
        only for unit tests that immediately replace the encoder.
        """
        torch = _torch()
        from torchvision.models import ResNet18_Weights, resnet18
        if backbone_path is None:
            return resnet18(weights=None)
        path = Path(backbone_path)
        if not path.is_file():
            raise RuntimeError(f'ResNet18 ImageNet weights unavailable at {path}')
        from research.deployment_efficiency.g05_probe import (
            local_backbone_cache,
            verify_backbone_pin,
        )
        pin = self.spec.get('backbone_weights')
        if pin is not None:
            root = None
            for candidate in [path.parent, *path.parents]:
                if (candidate / pin['cache']).is_dir():
                    root = candidate
                    break
            if root is None:
                raise RuntimeError('could not locate the pinned backbone cache root')
            verify_backbone_pin(self.spec, root=root)
            local_backbone_cache(root)
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        state = net.state_dict()
        if 'fc.weight' not in state or state['fc.weight'].shape[0] != 1000:
            raise RuntimeError('the loaded backbone is not the registered ImageNet ResNet18')
        net.fc = torch.nn.Identity()
        return net

    def _reset_parameters(self):
        torch = _torch()
        generator = torch.Generator().manual_seed(0)
        torch.nn.init.trunc_normal_(self.action_query.weight, std=0.02, generator=generator)
        for module in list(self.vision_proj.modules()) + list(self.state_proj.modules()):
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

    def to(self, device):
        for name in self.MODULES:
            setattr(self, name, getattr(self, name).to(device))
        return self

    def train(self):
        for name in self.MODULES:
            getattr(self, name).train()
        return self

    def eval(self):
        for name in self.MODULES:
            getattr(self, name).eval()
        return self

    def parameters(self):
        seen, out = set(), []
        for name in self.MODULES:
            for parameter in getattr(self, name).parameters():
                if id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                out.append(parameter)
        return out

    def named_parameters(self):
        seen = set()
        for name in self.MODULES:
            for key, parameter in getattr(self, name).named_parameters():
                if id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                yield f'{name}.{key}', parameter

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def state_dict(self):
        out = {}
        for name in self.MODULES:
            for key, value in getattr(self, name).state_dict().items():
                out[f'{name}.{key}'] = value
        return out

    def load_state_dict(self, state):
        grouped = {}
        for key, value in state.items():
            prefix, rest = key.split('.', 1)
            grouped.setdefault(prefix, {})[rest] = value
        for name, block in grouped.items():
            if not hasattr(self, name):
                raise ValueError(f'checkpoint carries unknown block {name!r}')
            getattr(self, name).load_state_dict(block, strict=True)
        return self

    # -------------------------------------------------------------- forward
    def encode(self, batch):
        torch = _torch()
        images = batch['images']
        if set(images) != set(self.cameras):
            raise ValueError(f'camera set {sorted(images)} does not match the contract')
        if images[self.cameras[0]].shape[1] != self.n_obs_steps:
            raise ValueError('the student is registered for exactly two temporal frames')
        tokens, meta = [], []
        for camera_index, camera in enumerate(self.cameras):
            tensor = images[camera]
            batch_size, steps = tensor.shape[0], tensor.shape[1]
            flat = tensor.reshape(batch_size * steps, *tensor.shape[2:])
            encoded_flat = self.backbone(flat)
            if encoded_flat.ndim != 2 or encoded_flat.shape[-1] != 512:
                raise ValueError(
                    f'the vision encoder returned {tuple(encoded_flat.shape)} for input '
                    f'{tuple(flat.shape)}; the registered backbone is ResNet18 with 512 '
                    'output features')
            features = encoded_flat.reshape(batch_size, steps, 512)
            features = self.vision_proj(features)
            for step in range(steps):
                tokens.append(features[:, step])
                meta.append((camera_index, step))
        memory = torch.stack(tokens, dim=1)
        temporal = torch.tensor([m[1] for m in meta], device=memory.device)
        camera_ids = torch.tensor([m[0] for m in meta], device=memory.device)
        memory = memory + self.temporal_embed(temporal).unsqueeze(0) \
            + self.camera_embed(camera_ids).unsqueeze(0)
        state = batch['state']
        if state.ndim != 2 or state.shape[1] != 5:
            raise ValueError('the state token is the current frame only: expected (B, 5)')
        memory = torch.cat([memory, self.state_proj(state).unsqueeze(1)], dim=1)
        encoded = self.encoder(memory)
        return encoded

    def forward(self, batch):
        encoded = self.encode(batch)
        batch_size = encoded.shape[0]
        queries = self.action_query.weight.unsqueeze(0).expand(batch_size, -1, -1)
        decoded = self.decoder(queries, encoded)
        return self.action_head(decoded)


def teacher_is_frozen(target):
    """Frozen-ness of a teacher *module*; numpy/torch targets are inherently frozen."""
    if target is None:
        return True
    parameters = getattr(target, 'parameters', None)
    if parameters is None:
        import torch
        if isinstance(target, torch.Tensor):
            return True
        raise ValueError('the teacher must be a module or a tensor of fixed targets')
    return all(not parameter.requires_grad for parameter in parameters())


def freeze(module):
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


# -------------------------------------------------------------------- losses

def masked_smooth_l1(prediction, target, mask, beta=1.0):
    """SmoothL1 over unmasked lanes only; shape ``(B, T, 2)`` with ``(B, T)`` mask."""
    torch = _torch()
    if prediction.shape != target.shape:
        raise ValueError('prediction/target shape mismatch')
    if mask.shape != prediction.shape[:2]:
        raise ValueError('mask must be (batch, horizon)')
    weights = mask.to(prediction.dtype).unsqueeze(-1)
    per_step = torch.nn.functional.smooth_l1_loss(prediction, target, reduction='none',
                                                  beta=beta)
    total = (per_step * weights).sum()
    lanes = weights.sum() * prediction.shape[-1]
    if float(lanes) == 0.0:
        return torch.zeros((), dtype=prediction.dtype, device=prediction.device), 0.0
    return total / lanes, float(lanes)


def distillation_loss(prediction, expert, teacher, mask, *, alpha_expert, alpha_teacher,
                      beta=1.0, require_frozen_teacher=True):
    """The registered mixture loss.

    BC_ONLY is the same function with ``alpha_teacher == 0`` and no teacher
    argument, so both arms share one interface and one code path.
    """
    if abs((alpha_expert + alpha_teacher) - 1.0) > 1e-9:
        raise ValueError('the registered mixture weights must sum to one')
    components = {'loss_bc': None, 'loss_kd': None}
    bc, lanes = masked_smooth_l1(prediction, expert, mask, beta=beta)
    components['loss_bc'] = float(bc.detach()) if alpha_expert > 0 else 0.0
    total = alpha_expert * bc
    if alpha_teacher > 0:
        if teacher is None:
            raise ValueError('the distilled arm requires frozen teacher targets')
        if require_frozen_teacher and not teacher_is_frozen(teacher):
            raise ValueError('the teacher must be frozen (requires_grad false)')
        kd, _lanes = masked_smooth_l1(prediction, teacher, mask, beta=beta)
        components['loss_kd'] = float(kd.detach())
        total = total + alpha_teacher * kd
    components['unmasked_lanes'] = lanes
    components['total'] = total
    return total, components


def distillation_loss_v2(prediction, expert, teacher_served, mask, *, lambda_kd,
                         executed_chunk_length, beta=1.0, require_frozen_teacher=True):
    """The G05R aligned mixture: full-horizon BC plus *executed-lane* KD.

    ``L = L_BC(a[t..t+15], expert) + lambda * L_KD(a[t..t+5], teacher_served)``

    The teacher block must be the served executed lanes, mapped onto the
    student's lane origin by :func:`g05_protocol.align_teacher_target`. Feeding a
    raw full horizon here is refused rather than silently sliced, because
    comparing raw lane k against raw lane k is exactly the pre-repair defect the
    G05R identity exists to make impossible.
    """
    torch = _torch()
    if prediction.shape != expert.shape:
        raise ValueError('prediction/expert shape mismatch')
    if mask.shape != prediction.shape[:2]:
        raise ValueError('mask must be (batch, horizon)')
    executed = int(executed_chunk_length)
    if executed <= 0 or executed > prediction.shape[1]:
        raise ValueError(f'executed_chunk_length {executed} is outside the horizon '
                         f'{prediction.shape[1]}')
    teacher = teacher_served
    if teacher is None:
        raise ValueError('the aligned distillation arm requires served teacher targets')
    if teacher.ndim != 3 or teacher.shape[0] != prediction.shape[0] or \
            teacher.shape[2] != prediction.shape[2]:
        raise ValueError(f'served teacher target shape {tuple(teacher.shape)} does not '
                         f'match prediction {tuple(prediction.shape)}')
    if teacher.shape[1] != executed:
        raise ValueError(f'the served teacher target must carry exactly '
                         f'{executed} lanes, got {teacher.shape[1]}; a raw full-horizon '
                         'target must be mapped by align_teacher_target first')
    if require_frozen_teacher and not teacher_is_frozen(teacher):
        raise ValueError('the teacher must be frozen (requires_grad false)')
    if not isinstance(lambda_kd, (int, float)) or isinstance(lambda_kd, bool) or lambda_kd < 0:
        raise ValueError('lambda_kd must be a non-negative number')

    bc, lanes = masked_smooth_l1(prediction, expert, mask, beta=beta)
    kd, kd_lanes = masked_smooth_l1(prediction[:, :executed], teacher,
                                    mask[:, :executed], beta=beta)
    total = bc + float(lambda_kd) * kd
    components = {'loss_bc_full_horizon': float(bc.detach()),
                  'loss_kd_executed_lanes': float(kd.detach()),
                  'kd_lane_range': [0, executed],
                  'lambda_kd': float(lambda_kd),
                  'unmasked_lanes': lanes,
                  'kd_unmasked_lanes': kd_lanes,
                  'total': total}
    return total, components


# -------------------------------------------------------------------- seeding

def seed_all(seed):
    torch = _torch()
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a hard dependency in practice
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    torch = _torch()
    import numpy as np
    state = {'python': random.getstate(), 'numpy': np.random.get_state(),
             'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    torch = _torch()
    import numpy as np
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def model_digest(model):
    hasher = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        hasher.update(key.encode('utf-8'))
        hasher.update(value.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def file_hash(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


# --------------------------------------------------------------- checkpoints

def _atomic_rename(source, target):
    for attempt in range(6):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != 'nt' or attempt == 5:
                raise
            import time
            time.sleep(0.05 * (2 ** attempt))


def save_checkpoint(run, step, model, optimizer, scheduler, stream, identity, elapsed,
                    validation, stage_state=None, extra=None):
    """Atomic checkpoint: temp directory, hashed receipt, then a single rename.

    Layout (``checkpoints/step_000000/``):
      ``model.safetensors``  float32 weights
      ``training_state.json`` optimizer + scheduler + RNG + stream + counters
      ``checkpoint.json``    per-file sha256, identity hash, step, metrics
    """
    torch = _torch()
    from safetensors.torch import save_file
    run = Path(run)
    target = run / 'checkpoints' / f'step_{step:06d}'
    identity_hash = _digest(identity)
    if target.exists():
        receipt = verify_checkpoint(target)
        if receipt['identity_hash'] != identity_hash or receipt['step'] != step:
            raise ValueError('checkpoint conflict: a different identity already owns this step')
        return target
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = parent / f'_partial_{uuid.uuid4().hex}'
    tmp.mkdir(parents=True)
    try:
        state = {
            'schema': 'g05-training-state-v1',
            'step': int(step),
            'identity_hash': identity_hash,
            'scheduler': _jsonable(scheduler.state_dict()) if scheduler is not None else None,
            'optimizer_metadata': (_optimizer_metadata(optimizer.state_dict())
                                   if optimizer is not None else None),
            'rng': _encode_rng(rng_state()) if identity.get('save_rng', True) else None,
            'stream': stream.state() if stream is not None else None,
            'elapsed_seconds': float(elapsed),
            'validation': _jsonable(validation),
            'stage_state': _jsonable(stage_state or {}),
            'extra': _jsonable(extra or {}),
            'tensor_files': {},
        }
        written = []
        optimizer_payload = (_optimizer_tensors(optimizer.state_dict())
                             if optimizer is not None else {})
        for name, payload in (('model.safetensors',
                               {key: value.detach().cpu().to(torch.float32).contiguous()
                                for key, value in model.state_dict().items()}),
                              ('optimizer.safetensors', optimizer_payload)):
            if not payload:
                continue
            shards = _split_payload(payload)
            state['tensor_files'][name] = {'shards': [], 'keys': sorted(payload)}
            for index, shard in enumerate(shards):
                filename = (name if len(shards) == 1
                            else name.replace('.safetensors', f'_{index:03d}.safetensors'))
                save_file(shard, str(tmp / filename))
                state['tensor_files'][name]['shards'].append(filename)
                written.append(filename)
        (tmp / 'training_state.json').write_text(
            json.dumps(state, ensure_ascii=False) + '\n', encoding='utf-8')
        files = {path.name: file_hash(path) for path in sorted(tmp.iterdir())
                 if path.is_file()}
        receipt = {
            'schema': 'g05-checkpoint-receipt-v1',
            'step': int(step),
            'identity_hash': identity_hash,
            'files': files,
            'validation': _jsonable(validation),
            'elapsed_seconds': float(elapsed),
            'model_digest': model_digest(model),
            'state_format': 'safetensors-sharded + json-metadata (no pickle)',
            'written_tensor_files': written,
        }
        (tmp / 'checkpoint.json').write_text(
            json.dumps(receipt, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        _atomic_rename(tmp, target)
    finally:
        if tmp.exists():
            for path in sorted(tmp.rglob('*'), reverse=True):
                path.unlink() if path.is_file() else path.rmdir()
            tmp.rmdir()
    return target


#: Shard ceiling for one checkpoint tensor file. safetensors reserves 8 bytes per
#: element with padding, so a ~6M-element shard stays around 48 MB - small enough
#: to commit and to move, large enough that a 5000-update run writes few files.
SHARD_ELEMENTS = 6_000_000


def _split_payload(payload):
    """Split a tensor dict into shards under :data:`SHARD_ELEMENTS` per file."""
    shards, current, count = [], {}, 0
    for key in sorted(payload):
        tensor = payload[key]
        elements = int(tensor.numel())
        if current and count + elements > SHARD_ELEMENTS:
            shards.append(current)
            current, count = {}, 0
        current[key] = tensor
        count += elements
    if current:
        shards.append(current)
    return shards


def _optimizer_tensors(state_dict):
    """Flatten the optimiser state dict into named tensors plus scalar entries."""
    tensors = {}
    for key, entry in state_dict['state'].items():
        for name, value in entry.items():
            if isinstance(value, torch_tensor_type()):
                tensors[f'state.{int(key)}.{name}'] = value.detach().cpu().contiguous()
    return tensors


def torch_tensor_type():
    import torch
    return torch.Tensor


def _optimizer_metadata(state_dict):
    """The optimiser state dict minus its tensors, with tensor markers left in."""
    import copy
    meta = copy.deepcopy(state_dict)
    for key, entry in meta['state'].items():
        for name, value in list(entry.items()):
            if isinstance(value, torch_tensor_type()):
                entry[name] = {'__tensor__': None}
    return _jsonable(meta)


def _load_tensor_group(directory, group):
    from safetensors.torch import load_file
    tensors = {}
    for filename in group['shards']:
        tensors.update(load_file(str(Path(directory) / filename)))
    return tensors


def _jsonable(value):
    """Recursively make a checkpoint payload JSON-serializable.

    Tensors keep their identity as *arrays*: a scalar tensor is written as a
    one-element list, so loading the state back can restore it as a tensor of the
    right shape instead of a bare float. The checkpoint format is JSON (no
    pickle), and it is exact for float32 payloads; a float64 payload would be
    written with full repr precision and is not used by this protocol.
    """
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    try:
        import torch
    except ImportError:  # pragma: no cover
        torch = None
    if torch is not None and isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return {'__tensor__': [float(value.detach().cpu().item())],
                    'dtype': str(value.dtype).replace('torch.', ''),
                    'shape': list(value.shape)}
        return {'__tensor__': [float(item) for item in
                               value.detach().cpu().flatten().tolist()],
                'dtype': str(value.dtype).replace('torch.', ''),
                'shape': list(value.shape)}
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    if np is not None and isinstance(value, np.ndarray):
        return {'__array__': [float(item) for item in value.flatten().tolist()],
                'dtype': str(value.dtype), 'shape': list(value.shape)}
    if np is not None and isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.hex()
    return str(value)


def from_jsonable(value):
    """Inverse of :func:`_jsonable` for tensors and arrays; leaves others alone."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        torch = None
    if isinstance(value, dict):
        if '__tensor__' in value and torch is not None:
            dtype = getattr(torch, value.get('dtype', 'float32'))
            tensor = torch.tensor(value['__tensor__'], dtype=dtype)
            return tensor.reshape(value.get('shape', [-1]))
        if '__array__' in value:
            import numpy as np
            return np.asarray(value['__array__'],
                              dtype=value.get('dtype', 'float32')).reshape(
                                  value.get('shape', [-1]))
        return {key: from_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [from_jsonable(item) for item in value]
    return value


def prime_optimizer_state(optimizer):
    """Materialise the Adam/AdamW moment buffers as zeros.

    Adam creates its state lazily on the first step *that has gradients*. A
    step-0 checkpoint taken before any update would otherwise carry no optimiser
    state at all, which makes "full training state" only conditionally true.
    Priming costs one tensor pair per parameter and makes every checkpoint
    complete. The weights are untouched.
    """
    import torch
    filled = 0
    for group in optimizer.param_groups:
        for parameter in group['params']:
            if parameter not in optimizer.state:
                optimizer.state[parameter] = {
                    'step': torch.zeros((), dtype=torch.float32, device=parameter.device),
                    'exp_avg': torch.zeros_like(parameter, memory_format=torch.preserve_format),
                    'exp_avg_sq': torch.zeros_like(parameter,
                                                   memory_format=torch.preserve_format),
                }
                filled += 1
    return filled


def verify_checkpoint(path):
    path = Path(path)
    receipt = json.loads((path / 'checkpoint.json').read_text(encoding='utf-8-sig'))
    if receipt.get('schema') != 'g05-checkpoint-receipt-v1':
        raise ValueError('unexpected checkpoint receipt schema')
    for name, expected in receipt['files'].items():
        candidate = path / name
        if not candidate.is_file() or file_hash(candidate) != expected:
            raise ValueError(f'checkpoint corruption: {name}')
    return receipt


def load_checkpoint(path, model, optimizer=None, scheduler=None, stream=None,
                    identity=None, restore_rng_state=True):
    """Restore a checkpoint written by :func:`save_checkpoint`.

    Tensors live in sharded safetensors (or one file when small); the JSON
    metadata carries the step, identity, RNG state, sampler cursor and the
    optimiser's non-tensor fields. No pickle is involved in either direction.
    """
    path = Path(path)
    receipt = verify_checkpoint(path)
    if identity is not None and receipt['identity_hash'] != _digest(identity):
        raise ValueError('checkpoint identity does not match this run')
    state = json.loads((path / 'training_state.json').read_text(encoding='utf-8-sig'))
    if state['schema'] != 'g05-training-state-v1':
        raise ValueError('unexpected training-state schema')
    if state['step'] != receipt['step']:
        raise ValueError('training state and receipt disagree on the step')
    groups = state.get('tensor_files') or {}
    model_group = groups.get('model.safetensors')
    if model_group is None:
        raise ValueError('the checkpoint does not declare its model tensors')
    model.load_state_dict(_load_tensor_group(path, model_group))
    if optimizer is not None:
        optimizer_group = groups.get('optimizer.safetensors')
        if optimizer_group is not None:
            optimizer.load_state_dict(_rehydrate_optimizer(
                path, state, optimizer_group))
    if scheduler is not None and state['scheduler'] is not None:
        scheduler.load_state_dict(state['scheduler'])
    if stream is not None and state['stream'] is not None:
        stream.restore(state['stream'])
    if restore_rng_state and state['rng'] is not None:
        _decode_rng(state['rng'])
    state['validation'] = state.get('validation')
    return state


def _rehydrate_optimizer(path, state, group):
    """Rebuild the optimiser state dict: JSON metadata plus sharded tensors."""
    import copy
    meta = copy.deepcopy(state.get('optimizer_metadata'))
    if meta is None:
        tensors = _load_tensor_group(path, group)
        raise ValueError('the checkpoint has optimiser tensors but no optimiser metadata; '
                         f'{len(tensors)} tensors would be orphaned')
    tensors = _load_tensor_group(path, group)
    used = set()
    for key, entry in meta['state'].items():
        for name, value in list(entry.items()):
            if isinstance(value, dict) and '__tensor__' in value:
                tensor_key = f'state.{int(key)}.{name}'
                if tensor_key not in tensors:
                    raise ValueError(f'optimiser tensor {tensor_key} missing from the '
                                     'checkpoint shards')
                entry[name] = tensors[tensor_key]
                used.add(tensor_key)
    orphaned = sorted(set(tensors) - used)
    if orphaned:
        raise ValueError(f'checkpoint carries orphaned optimiser tensors: {orphaned[:5]}')
    return meta


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


# RNG round-trip: JSON cannot carry Python/torch objects, so the exact bytes are
# encoded instead. This keeps the checkpoint format free of pickle while still
# restoring byte-identical RNG state.
def _encode_rng(state):
    numpy_state = state['numpy']
    encoded = {
        'python': _encode_python_random(state['python']),
        'numpy': {'bit_generator': numpy_state[0],
                  'keys': numpy_state[1].tolist(),
                  'pos': int(numpy_state[2]),
                  'has_gauss': int(numpy_state[3]),
                  'cached_gaussian': float(numpy_state[4])},
        'torch': _tensor_to_hex(state['torch']),
    }
    if 'cuda' in state:
        encoded['cuda'] = [_tensor_to_hex(tensor) for tensor in state['cuda']]
    return encoded


def _decode_rng(encoded):
    import numpy as np
    python_state = _decode_python_random(encoded['python'])
    numpy_state = (encoded['numpy']['bit_generator'],
                   np.array(encoded['numpy']['keys'], dtype=np.uint32),
                   encoded['numpy']['pos'], encoded['numpy']['has_gauss'],
                   encoded['numpy']['cached_gaussian'])
    restore = {'python': python_state, 'numpy': numpy_state,
               'torch': _hex_to_tensor(encoded['torch'])}
    if 'cuda' in encoded:
        restore['cuda'] = [_hex_to_tensor(item) for item in encoded['cuda']]
    restore_rng(restore)
    return restore


def _encode_python_random(state):
    version, internal, gauss = state
    payload = struct.pack('<I', version)
    payload += b''.join(struct.pack('<I', int(value) & 0xFFFFFFFF) for value in internal)
    payload += struct.pack('<d', float(gauss) if gauss is not None else 0.0)
    payload += struct.pack('<i', 1 if gauss is not None else 0)
    return payload.hex()


def _decode_python_random(hex_payload):
    payload = bytes.fromhex(hex_payload)
    version = struct.unpack('<I', payload[0:4])[0]
    trailer = 12  # one float64 gauss plus its int32 presence flag
    count = (len(payload) - 4 - trailer) // 4
    internal = tuple(struct.unpack('<I', payload[4 + 4 * i:8 + 4 * i])[0]
                     for i in range(count))
    offset = 4 + 4 * count
    gauss = struct.unpack('<d', payload[offset:offset + 8])[0]
    present = struct.unpack('<i', payload[offset + 8:offset + 12])[0]
    return (version, internal, gauss if present else None)


def _tensor_to_hex(tensor):
    return {'dtype': str(tensor.dtype).replace('torch.', ''), 'shape': list(tensor.shape),
            'hex': tensor.contiguous().cpu().numpy().tobytes().hex()}


def _hex_to_tensor(encoded):
    import numpy as np
    torch = _torch()
    dtype = getattr(torch, encoded['dtype'])
    array = np.frombuffer(bytes.fromhex(encoded['hex']),
                          dtype=_numpy_dtype(encoded['dtype'])).copy()
    return torch.from_numpy(array.reshape(encoded['shape'])).to(dtype)


def _numpy_dtype(name):
    import numpy as np
    return {'uint8': np.uint8, 'int64': np.int64, 'float32': np.float32,
            'float64': np.float64}[name]


# ----------------------------------------------------------------- schedule

def cosine_multiplier(step, *, warmup, updates):
    if step < warmup:
        return max(1, step) / warmup
    fraction = (step - warmup) / max(1, updates - warmup)
    return max(0.0, 0.5 * (1 + math.cos(math.pi * min(1.0, fraction))))
