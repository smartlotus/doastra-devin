"""Relocated original LeRobot serving for the AB-B SO100 task."""
from __future__ import annotations

from collections import deque
from hashlib import file_digest, sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .serving import CAMERAS, STATE_NAMES


def verify_bundle(root, pins, required):
    root = Path(root).resolve(strict=True)
    if not set(required).issubset(pins):
        raise ValueError("missing original model or processor pin")
    for name, record in pins.items():
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("unexpected bundle member")
        path = (root / name).resolve(strict=True)
        if path.parent != root or path.stat().st_size != record["bytes"]:
            raise ValueError(f"size or location differs for {name}")
        with path.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != record["sha256"]:
                raise ValueError(f"pinned bytes differ for {name}")
    return root


class QuerySeeds:
    """Original CUDA DDIM25 seed chain isolated from global Torch RNG."""

    def __init__(self, seed):
        import torch
        self.torch = torch
        self.restore(seed)

    def snapshot(self):
        return self.seed

    def restore(self, state):
        if type(state) is not int or not 0 <= state < 2**63:
            raise ValueError("invalid saved episode/query seed")
        self.seed = state

    def next(self):
        # Historical serving draws a CPU seed, reseeds the global CPU RNG to
        # that value, and draws diffusion noise on CUDA. Persist that chain.
        generator = self.torch.Generator(device="cpu").manual_seed(self.seed)
        self.seed = int(self.torch.randint(0, 2**31 - 1, (), generator=generator).item())
        return self.seed


PROCESSORS = (
    "config.json", "policy_preprocessor.json", "policy_postprocessor.json",
    "policy_preprocessor_step_3_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)


def _setup(root, device, feature_path):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    device = torch.device(device)
    if device.type != "cpu" and (device != torch.device("cuda:0") or not torch.cuda.is_available()):
        raise ValueError("requires CPU or explicitly available cuda:0")
    config = PreTrainedConfig.from_pretrained(str(root), local_files_only=True)
    if (config.n_obs_steps != 2 or config.horizon != 16 or config.n_action_steps != 6
            or config.pretrained_backbone_weights is not None or config.use_separate_rgb_encoder_per_camera
            or config.num_train_timesteps != 100 or config.noise_scheduler_type != "DDPM"
            or config.beta_schedule != "squaredcos_cap_v2" or config.prediction_type != "epsilon"
            or list(config.image_features) != [f"observation.images.{name}" for name in CAMERAS]):
        raise ValueError("unexpected original G05 model interface")
    config.device = str(device)
    features = json.loads(feature_path.read_bytes())
    if features["observation.state"]["names"] != list(STATE_NAMES):
        raise ValueError("original joint order differs")
    override = {"device_processor": {"device": str(device)}}
    pre, post = make_pre_post_processors(config, pretrained_path=str(root), preprocessor_overrides=override)
    return config, pre, post, features, device


def _conditioning(model, pre, features, frames, device):
    import torch
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionModel
    from lerobot.policies.utils import build_inference_frame, populate_queues
    from lerobot.utils.constants import ACTION, OBS_IMAGES

    if len(frames) != 2:
        raise ValueError("expected an admitted pair of adjacent frames")
    queues = {key: deque(maxlen=2) for key in model.config.input_features
              if not key.startswith("observation.images.")}
    queues[OBS_IMAGES] = deque(maxlen=2)
    for frame in frames:
        tensor = pre(build_inference_frame(observation=frame, ds_features=features, device=device))
        tensor.pop(ACTION, None)
        tensor[OBS_IMAGES] = torch.stack([tensor[key] for key in model.config.image_features], dim=-4)
        queues = populate_queues(queues, tensor)
    if any(len(queue) != 2 for queue in queues.values()):
        raise ValueError("original visual or joint queue does not contain two frames")
    queued = {key: torch.stack(list(queue), dim=1) for key, queue in queues.items()}
    result = DiffusionModel._prepare_global_conditioning(model, queued)
    if result.shape != (1, 266) or result.dtype != torch.float32 or not torch.isfinite(result).all():
        raise ValueError("invalid original conditioning")
    return result


class DDIM25:
    def __init__(self, teacher, heads, teacher_pins, head_pins, device):
        from diffusers import DDIMScheduler
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

        teacher = verify_bundle(teacher, teacher_pins, (*PROCESSORS, "model.safetensors"))
        heads = verify_bundle(heads, head_pins, ("features.json",))
        config, self.pre, self.post, self.features, self.device = _setup(teacher, device, heads / "features.json")
        self.policy = DiffusionPolicy.from_pretrained(str(teacher), config=config, local_files_only=True)
        self.policy = self.policy.eval().to(self.device)
        self.model = self.policy.diffusion
        self.model.noise_scheduler = DDIMScheduler.from_config(self.model.noise_scheduler.config, num_inference_steps=25)
        self.model.num_inference_steps = 25

    def raw_chunk(self, frames, seed):
        import torch
        generator = torch.Generator(device=self.device).manual_seed(seed)
        with torch.inference_mode():
            cond = _conditioning(self.model, self.pre, self.features, frames, self.device)
            raw = self.model.conditional_sample(batch_size=1, global_cond=cond, generator=generator, noise=None)
            post = self.post(raw)
            if isinstance(post, dict):
                post = post["action"]
            actions = post[0].detach().cpu().numpy()
        if actions.shape != (16, 2) or actions.dtype != np.float32 or not np.isfinite(actions).all():
            raise ValueError("invalid physical DDIM25 output")
        return actions


class DDIM25Graph(DDIM25):
    """A separately qualified backend for the original weights and DDIM schedule."""

    def __init__(self, teacher, heads, teacher_pins, head_pins, device):
        import torch
        from .cuda_graph import install_unet_graph

        super().__init__(teacher, heads, teacher_pins, head_pins, device)
        self.graph_info = {}
        install_unet_graph(torch, self.model, self.graph_info)

    @property
    def preparation_nfe(self):
        # Three side-stream warmups and one capture precede the first replay.
        return 0 if "graph_setup_s" in self.graph_info else 4


def encoder_tensor_digest(weights):
    """Bind tensors independently of the safetensors writer/header version."""
    digest = sha256()
    for name, value in sorted(weights.items()):
        array = value.detach().cpu().contiguous().numpy()
        header = json.dumps([name, array.dtype.str, array.shape], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        digest.update(array.tobytes())
    return digest.hexdigest()


class FTE6:
    def __init__(self, processors, heads, processor_pins, head_pins, seed, device, *,
                 teacher_encoder_sha=None, teacher_encoder_tensor_sha=None):
        import torch
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionRgbEncoder
        from safetensors import safe_open
        from safetensors.torch import load_file, save

        if seed not in (6101, 6102):
            raise ValueError("expected a fixed original FTE endpoint")
        head_file = f"head_{seed}.safetensors"
        stats_file = f"action_stats_{seed}.json"
        heads = verify_bundle(heads, head_pins, ("features.json", head_file, stats_file))
        if teacher_encoder_sha is not None and teacher_encoder_tensor_sha is not None:
            raise ValueError("supply one encoder identity")
        from_teacher = teacher_encoder_sha is not None or teacher_encoder_tensor_sha is not None
        encoder_file = "model.safetensors" if from_teacher else "encoder.safetensors"
        processors = verify_bundle(processors, processor_pins, (*PROCESSORS, encoder_file))
        config, self.pre, _, self.features, self.device = _setup(processors, device, heads / "features.json")
        if not from_teacher:
            weights = load_file(str(processors / encoder_file))
        else:
            prefix = "diffusion.rgb_encoder."
            with safe_open(str(processors / encoder_file), framework="pt", device="cpu") as source:
                weights = {key[len(prefix):]: source.get_tensor(key).contiguous()
                           for key in source.keys() if key.startswith(prefix)}
            actual = (encoder_tensor_digest(weights) if teacher_encoder_tensor_sha is not None
                      else sha256(save(weights)).hexdigest())
            if not weights or actual != (teacher_encoder_tensor_sha or teacher_encoder_sha):
                raise ValueError("teacher encoder tensors differ from the original standalone export")
        with torch.random.fork_rng(devices=[]):
            encoder = DiffusionRgbEncoder(config)
            encoder.load_state_dict(weights, strict=True)
            head = torch.nn.Module()
            head.net = torch.nn.Sequential(
                torch.nn.Linear(266, 256), torch.nn.LayerNorm(256), torch.nn.GELU(),
                torch.nn.Linear(256, 256), torch.nn.LayerNorm(256), torch.nn.GELU(),
                torch.nn.Linear(256, 12),
            )
            head.load_state_dict(load_file(str(heads / head_file)), strict=True)
        self.model = SimpleNamespace(config=config, rgb_encoder=encoder.eval().to(self.device))
        self.head = head.eval().to(self.device)
        stats = json.loads((heads / stats_file).read_bytes())["action"]
        self.minimum = np.asarray(stats["min"], dtype=np.float32)
        self.span = np.asarray(stats["max"], dtype=np.float32) - self.minimum
        if self.minimum.shape != (2,) or self.span.shape != (2,) or not np.isfinite(self.span).all() or (self.span <= 0).any():
            raise ValueError("invalid fixed action normalization")

    def chunk(self, frames, *, return_feature=False):
        import torch
        with torch.inference_mode():
            cond = _conditioning(self.model, self.pre, self.features, frames, self.device)
            output = self.head.net(cond).reshape(6, 2).detach().cpu().numpy()
        actions = (output + 1.0) / 2.0 * self.span + self.minimum
        if actions.shape != (6, 2) or actions.dtype != np.float32 or not np.isfinite(actions).all():
            raise ValueError("invalid physical FTE6 output")
        return (cond[0].detach().cpu().numpy(), actions) if return_feature else actions
