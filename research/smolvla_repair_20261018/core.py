"""Pretrained initialization and one explicit PushT interface contract."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path('C:/Users/28389/Desktop/lerobot/so101-workspace')
DATA = SOURCE / 'work/data/so100-pusht'
REPORT = ROOT / 'reports/smolvla_repair_20261018'
BASE_REVISION = 'c83c3163b8ca9b7e67c509fffd9121e66cb96205'
VLM_REVISION = '7b375e1b73b11138ff12fe22c8f2822d8fe03467'
BASE = SOURCE / f'cache/hf/hub/models--lerobot--smolvla_base/snapshots/{BASE_REVISION}'
VLM = SOURCE / f'cache/hf/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/{VLM_REVISION}'
XML = SOURCE / 'reference/pushT-so100/chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/human_env.xml'
IMAGE_KEYS = ('observation.images.cam_top', 'observation.images.cam_side')
JOINTS = ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')
TASK = 'push the T-shaped block to the target position'
ACCEPTED_TASKS = {'pushT', TASK}


def local_output(path):
    p = Path(path).resolve()
    if not p.is_relative_to(ROOT) or p == ROOT:
        raise ValueError(f'Output must be inside project: {p}')
    return p


def offline_environment():
    # Set before importing HF/datasets. Never write the source workspace cache.
    for key, suffix in {'HF_HOME': 'hf', 'HF_HUB_CACHE': 'hf/hub',
                        'HF_DATASETS_CACHE': 'datasets', 'TORCH_HOME': 'torch',
                        'XDG_CACHE_HOME': 'other'}.items():
        os.environ[key] = str(ROOT / '.runtime/smolvla_repair' / suffix)
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                      TOKENIZERS_PARALLELISM='false')


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tensor_sha(tensor):
    import torch
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def metadata():
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    # Missing metadata must fail before LeRobot can attempt a download.
    for p in ('meta/info.json', 'meta/stats.json', 'meta/tasks.parquet'):
        if not (DATA / p).is_file():
            raise FileNotFoundError(DATA / p)
    return LeRobotDatasetMetadata('local/so100-pusht', root=DATA)


def policy_features(dataset_features):
    """Translate known raw RGB HWC metadata to the policy's CHW tensor layout.

    The legacy dataset names put 'channels' first although its stored shape is
    HWC. Work on a copy so the native converter sees consistent axis names;
    the original metadata remains the immutable data-format description.
    """
    from copy import deepcopy
    from lerobot.datasets.utils import dataset_to_policy_features
    raw = deepcopy(dataset_features)
    for key in IMAGE_KEYS:
        feature = raw[key]
        if feature['dtype'] not in ('video', 'image') or tuple(feature['shape']) != (224, 224, 3):
            raise ValueError('Unexpected raw camera layout: ' + key)
        feature['names'] = ['height', 'width', 'channels']
    features = dataset_to_policy_features(raw)
    for key in IMAGE_KEYS:
        if tuple(features[key].shape) != (3, 224, 224):
            raise ValueError('Policy camera must be CHW: ' + key)
    return features


def validate_policy_features(config):
    """Check freshly built and deserialized configurations identically."""
    if tuple(config.image_features) != IMAGE_KEYS:
        raise ValueError('Unexpected camera order or missing camera')
    for key in IMAGE_KEYS:
        if tuple(config.image_features[key].shape) != (3, 224, 224):
            raise ValueError('Policy camera must be CHW: ' + key)
    if tuple(config.input_features['observation.state'].shape) != (5,) or tuple(config.output_features['action'].shape) != (2,):
        raise ValueError('Unexpected state/action dimensions')
    return config


def repaired_config(device='cpu'):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # registers config
    cfg = PreTrainedConfig.from_pretrained(str(BASE), local_files_only=True)
    if not isinstance(cfg, SmolVLAConfig):
        raise TypeError('Expected full SmolVLA base config')
    features = policy_features(metadata().features)
    cfg.input_features = {k: v for k, v in features.items() if v.type != FeatureType.ACTION}
    cfg.output_features = {k: v for k, v in features.items() if v.type == FeatureType.ACTION}
    if tuple(cfg.image_features) != IMAGE_KEYS or cfg.output_features['action'].shape != (2,):
        raise ValueError('Unexpected camera/action contract')
    cfg.device = device
    cfg.chunk_size, cfg.n_action_steps = 16, 6
    cfg.vlm_model_name = str(VLM)
    # The *full* base state is loaded below. Loading VLM alone first wastes memory;
    # False here is safe only with the mandatory strict full-state load.
    cfg.load_vlm_weights = False
    cfg.pretrained_path = str(BASE)
    cfg.push_to_hub = False
    return validate_policy_features(cfg)


def canonical_batch(batch, batch_size=None):
    """Resolve the historical task alias before tokenization, reject other tasks."""
    import torch
    result = dict(batch)
    if batch_size is None:
        state = result['observation.state']
        batch_size = state.shape[0] if state.ndim > 1 else 1
    task = result.get('task')
    tasks = [task] * batch_size if isinstance(task, str) or task is None else task
    if not isinstance(tasks, list) or len(tasks) != batch_size:
        raise ValueError('Task count does not match batch size')
    if any(t is not None and (not isinstance(t, str) or t.strip() not in ACCEPTED_TASKS | {''}) for t in tasks):
        raise ValueError('Unexpected task; do not silently relabel a different task')
    result['task'] = [TASK] * batch_size
    # Reject stale tokens so text cannot disagree with already-tokenized input.
    if any(k.startswith('observation.language.') for k in result):
        raise ValueError('Inject task before tokenization')
    for k in IMAGE_KEYS:
        t = result[k]
        if not torch.is_floating_point(t) or t.shape[-3:] != (3, 224, 224):
            raise ValueError('Expected CHW float RGB in [0,1]')
        if not torch.isfinite(t).all() or t.min() < 0 or t.max() > 1:
            raise ValueError('Invalid image range')
    if result['observation.state'].shape[-1] != 5 or not torch.isfinite(result['observation.state']).all():
        raise ValueError('Expected five finite joint angles in radians')
    return result


def inference_batch(observation, pre, ds_features, ptype='smolvla', device='cpu'):
    from lerobot.policies.utils import build_inference_frame
    import torch
    frame = build_inference_frame(observation=observation, ds_features=ds_features,
                                  device=torch.device(device), task=TASK if ptype == 'smolvla' else None)
    if ptype == 'smolvla':
        frame = canonical_batch(frame)
    out = pre(frame)
    if ptype == 'act':
        for k, t in list(out.items()):
            if k.startswith('observation.') and isinstance(t, torch.Tensor) and t.ndim > 1 and t.shape[1] == 1:
                out[k] = t.squeeze(1)
    return out


def masked_task_loss(losses, action_dim, is_pad):
    """Average only real action coordinates and real episode timesteps."""
    import torch
    if losses.ndim != 3 or not 0 < action_dim <= losses.shape[-1]:
        raise ValueError('Invalid flow loss shape')
    real = losses[..., :action_dim]
    if is_pad is None:
        valid = torch.ones(real.shape[:2], dtype=torch.bool, device=real.device)
    else:
        if is_pad.shape != real.shape[:2] or is_pad.dtype != torch.bool:
            raise ValueError('Invalid action_is_pad')
        valid = ~is_pad
    count = valid.sum(1) * action_dim
    if torch.any(count == 0):
        raise ValueError('All action labels padded')
    return (real * valid.unsqueeze(-1)).sum((1, 2)) / count


def policy_class():
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    class PushTSmolVLAPolicy(SmolVLAPolicy):
        """Native architecture/inference; task-width and episode-mask loss repair."""
        def __init__(self, config, **kwargs):
            import torch
            # Avoid allocating the original 32-layer VLM before native truncation
            # to 16 layers. No initialized tensor is trusted until strict loading.
            with torch.device('meta'):
                super().__init__(config, **kwargs)
            self.to_empty(device='cpu')
            self.model.vlm_with_expert.vlm.tie_weights()
            # Nonpersistent RoPE buffers are absent from model.safetensors and
            # must be rebuilt by the installed implementation, not left empty.
            from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
            for name, module in self.named_modules():
                for key in module._non_persistent_buffers_set:
                    if module._buffers.get(key) is None:
                        continue
                    if not isinstance(module, LlamaRotaryEmbedding) or key != 'inv_freq':
                        raise RuntimeError('Unrecognized nonpersistent buffer: ' + name + '.' + key)
                    value, module.attention_scaling = module.rope_init_fn(module.config, torch.device('cpu'))
                    module.register_buffer('inv_freq', value, persistent=False)
                    module.original_inv_freq = value
            self.model.global_image_start_token = torch.tensor(
                [self.model.fake_image_token, self.model.global_image_token], dtype=torch.long)
            self.model.image_end_token = torch.tensor([self.model.fake_image_token], dtype=torch.long)

        def forward(self, batch, noise=None, time=None, reduction='mean'):
            if self.config.adapt_to_pi_aloha:
                raise ValueError('Aloha conversion is invalid for absolute XY PushT')
            images, masks = self.prepare_images(batch)
            losses = self.model.forward(images, masks, batch['observation.language.tokens'],
                                        batch['observation.language.attention_mask'],
                                        self.prepare_state(batch), self.prepare_action(batch), noise, time)
            per_sample = masked_task_loss(losses, self.config.output_features['action'].shape[0],
                                          batch.get('action_is_pad'))
            loss = per_sample.mean() if reduction == 'mean' else per_sample
            if reduction not in ('mean', 'none'):
                raise ValueError('Unsupported reduction')
            return loss, {'loss': per_sample.mean().item()}

    return PushTSmolVLAPolicy


def load_pretrained(device='cpu'):
    """No catch/fallback: a missing or incompatible base raises before training."""
    cfg = repaired_config(device)
    policy = policy_class().from_pretrained(str(BASE), config=cfg, strict=True, local_files_only=True)
    from safetensors import safe_open
    import torch
    state = policy.state_dict()
    details, groups = [], {}
    with safe_open(str(BASE / 'model.safetensors'), framework='pt', device='cpu') as source:
        source_keys = set(source.keys())
        # safetensors omits tied aliases. Validate those by actual storage identity.
        missing = set(state) - source_keys
        aliases = {}
        for k in sorted(missing):
            peers = [s for s in source_keys if state[s].data_ptr() == state[k].data_ptr()
                     and state[s].shape == state[k].shape]
            if not peers:
                raise RuntimeError('Unloaded parameter: ' + k)
            aliases[k] = peers[0]
        if source_keys - set(state):
            raise RuntimeError('Unexpected base parameters')
        for k in sorted(source_keys):
            expected = source.get_tensor(k)
            actual = state[k].detach().cpu()
            if actual.shape != expected.shape or not torch.equal(actual, expected.to(actual.dtype)):
                raise RuntimeError('Pretrained value mismatch: ' + k)
            group = ('vision' if '.vision_model.' in k else 'vlm' if '.vlm.' in k else
                     'expert' if '.lm_expert.' in k else 'projections')
            groups[group] = groups.get(group, 0) + 1
            details.append({'name': k, 'shape': list(actual.shape), 'source_dtype': str(expected.dtype),
                            'loaded_dtype': str(actual.dtype), 'loaded_sha256': tensor_sha(actual),
                            'equal_after_dtype_cast': True})
    params = dict(policy.named_parameters())
    frozen = [k for k, p in params.items() if not p.requires_grad]
    for k, p in params.items():
        if '.vlm.' in k and p.requires_grad:
            raise RuntimeError('VLM unexpectedly trainable: ' + k)
        if ('.lm_expert.' in k or any(x in k for x in ('state_proj.', 'action_in_proj.', 'action_out_proj.'))) and not p.requires_grad:
            raise RuntimeError('Expert/projection unexpectedly frozen: ' + k)
    buffers = []
    for name, module in policy.named_modules():
        for key in module._non_persistent_buffers_set:
            actual = module._buffers.get(key)
            if actual is None:
                continue
            expected, _ = module.rope_init_fn(module.config, torch.device('cpu'))
            if not torch.equal(actual.cpu(), expected) or not torch.equal(module.original_inv_freq.cpu(), expected):
                raise RuntimeError('Nonpersistent buffer mismatch: ' + name)
            buffers.append({'name': name + '.' + key, 'native_formula_equal': True, 'sha256': tensor_sha(actual)})
    return policy, {'strict': True, 'matched_tensors': len(details), 'groups': groups,
                    'missing': [], 'unexpected': [], 'tied_aliases': aliases,
                    'random_remaining': [], 'frozen_parameter_tensors': len(frozen),
                    'total_parameters': sum(p.numel() for p in params.values()),
                    'trainable_parameters': sum(p.numel() for p in params.values() if p.requires_grad),
                    'parameters': details, 'rebuilt_nonpersistent_buffers': buffers}


def preflight_decision(checks):
    """Unknown or absent evidence cannot earn PASS."""
    required = {'pretrained_values', 'freeze', 'language', 'vision', 'state', 'action', 'loss', 'input_identity'}
    return bool(required.issubset(checks) and all(checks[k] is True for k in required))


def require_qualification():
    """A saved PASS is valid only for the verified code, inputs and runtime."""
    import importlib.metadata
    ticket = json.loads((REPORT / 'PREFLIGHT.json').read_text(encoding='utf8'))
    if not ticket.get('pass') or not preflight_decision(ticket.get('checks', {})):
        raise RuntimeError('SmolVLA qualification has not passed')
    drift = {path: expected for path, expected in ticket['bound_files_sha256'].items() if file_sha(path) != expected}
    if drift:
        # New config-only qualification inherits unchanged empirical evidence.
        # Never edit the old ticket or silently accept another source change.
        revision_path = ROOT / 'reports/smolvla_c_stage_20261018/CONFIG_QUALIFICATION.json'
        if not revision_path.is_file():
            raise RuntimeError('Qualification input/code drift: ' + ', '.join(drift))
        revision = json.loads(revision_path.read_text(encoding='utf8'))
        if revision.get('pass') is not True or revision.get('parent_ticket_sha256') != file_sha(REPORT / 'PREFLIGHT.json'):
            raise RuntimeError('Invalid additive config qualification')
        if drift != revision.get('superseded_files_sha256'):
            raise RuntimeError('Drift outside the qualified config revision')
        for path, expected in revision['bound_files_sha256'].items():
            if file_sha(path) != expected:
                raise RuntimeError('Config qualification drift: ' + path)
    for package, version in ticket['versions'].items():
        if importlib.metadata.version(package) != version:
            raise RuntimeError('Qualification runtime drift: ' + package)
    return ticket


def validate_training_contract(args):
    """Future bounded smoke only; this repair task authorizes no optimizer steps."""
    require_qualification()
    contract = json.loads(Path(args.contract).read_text(encoding='utf8'))
    if contract.get('task') != 'smolvla_bounded_smoke' or contract.get('training_authorized') is not True:
        raise ValueError('A separately authorized, frozen bounded-smoke contract is required')
    if not 1 <= args.training_steps <= 10 or args.training_steps != contract.get('optimizer_updates'):
        raise ValueError('This entry is qualified for at most 10 bounded-smoke updates')
    if args.seed != contract.get('seed') or args.run_id != contract.get('run_id'):
        raise ValueError('Seed/run identity differs from contract')
    if not 0 < contract.get('seconds_limit', 0) <= 600:
        raise ValueError('Missing finite smoke wall budget (maximum 600 seconds)')
    if not contract.get('authorization_source'):
        raise ValueError('Record actual future user authorization; a flag is not authorization')
    run = local_output(Path(args.output_dir) / args.run_id)
    if run.exists():
        raise FileExistsError('Use a new immutable smoke lineage')
    if args.resume:
        raise ValueError('Resume has not been qualified for the new adaptation')
    if Path(args.data_path).resolve() != DATA.resolve():
        raise ValueError('Only the qualified dataset is admitted')
    return contract
