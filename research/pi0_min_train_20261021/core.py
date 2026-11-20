"""Explicit pi0 task interface and fail-closed pretrained loading.

The native architecture, 32-wide projections and flow objective are retained.
Only real XY coordinates and non-padding times contribute to the task loss.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

CAMERAS = ("observation.images.cam_top", "observation.images.cam_side")
TASK = "push the T-shaped block to the target position\n"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def make_config(base_config, device="cpu"):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi0.configuration_pi0 import PI0Config
    cfg = PreTrainedConfig.from_pretrained(str(Path(base_config).parent), local_files_only=True)
    if not isinstance(cfg, PI0Config):
        raise TypeError("The immutable base must be pi0, not pi05 or FAST")
    cfg.input_features = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)) for k in CAMERAS}
    cfg.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(5,))
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))}
    cfg.device = device
    cfg.dtype = "bfloat16"
    cfg.train_expert_only = True
    cfg.freeze_vision_encoder = True
    cfg.gradient_checkpointing = True
    cfg.compile_model = False
    cfg.push_to_hub = False
    cfg.chunk_size, cfg.n_action_steps = 16, 6
    cfg.scheduler_warmup_steps, cfg.scheduler_decay_steps = 0, 3
    cfg.validate_features()
    if (cfg.max_state_dim, cfg.max_action_dim, cfg.paligemma_variant, cfg.action_expert_variant) != (32, 32, "gemma_2b", "gemma_300m"):
        raise ValueError("Pretrained internal architecture changed")
    return cfg


def masked_task_loss(losses, is_pad):
    import torch
    if losses.ndim != 3 or losses.shape[-1] != 32:
        raise ValueError("Native unreduced B,H,32 flow residual required")
    if is_pad.dtype != torch.bool or is_pad.shape != losses.shape[:2]:
        raise ValueError("Boolean B,H time mask required")
    count = (~is_pad).sum(1) * 2
    if torch.any(count == 0):
        raise ValueError("All-pad sequence has no supervision")
    real = losses[..., :2]
    # where excludes masked NaNs instead of multiplying NaN by zero.
    return torch.where((~is_pad).unsqueeze(-1), real, 0).sum((1, 2)) / count


def policy_class():
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy

    class PushTPI0(PI0Policy):
        def forward(self, batch, reduction="mean"):
            images, image_masks = self._preprocess_images(batch)
            actions = self.prepare_action(batch)
            import torch
            actions = torch.where(batch["action_is_pad"].unsqueeze(-1), 0, actions)
            raw = self.model.forward(images, image_masks,
                batch["observation.language.tokens"], batch["observation.language.attention_mask"],
                self.prepare_state(batch), actions)
            per_sample = masked_task_loss(raw, batch["action_is_pad"])
            value = per_sample if reduction == "none" else per_sample.mean()
            return value, {"loss": per_sample.mean().detach().item(),
                "valid_action_vectors": int((~batch["action_is_pad"]).sum()), "true_action_dim": 2}

    return PushTPI0


class Processor:
    """Portable explicit processor: one normalization, exact local tokenizer.

    No ALOHA conversion, joint delta, ImageNet scaling or hidden base paths.
    pi0's native image preparation subsequently maps [0,1] to [-1,1].
    """
    def __init__(self, stats, tokenizer=None):
        self.stats = stats
        self.tokenizer = tokenizer

    def __call__(self, raw, device="cpu"):
        import numpy as np
        import torch
        out = {}
        for key in CAMERAS:
            image = np.asarray(raw[key])
            if image.dtype != np.uint8 or image.shape != (1, 224, 224, 3):
                raise ValueError("Exactly one real raw RGB224 observation per camera required")
            out[key] = torch.from_numpy(image.copy()).permute(0, 3, 1, 2).float().to(device) / 255
        for key, skey, shape in (("observation.state", "state", (1, 5)), ("action", "action", (1, 16, 2))):
            value = np.asarray(raw[key], dtype=np.float32)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("Invalid real state/action: " + key)
            mean = np.asarray(self.stats[skey]["mean"], np.float32)
            std = np.asarray(self.stats[skey]["std"], np.float32)
            if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
                raise ValueError("Invalid train-only statistics")
            out[key] = torch.from_numpy((value - mean) / std).to(device)
        mask = np.asarray(raw["action_is_pad"])
        if mask.dtype != np.bool_ or mask.shape != (1, 16) or mask.all():
            raise ValueError("Invalid or all-pad time mask")
        out["action_is_pad"] = torch.from_numpy(mask.copy()).to(device)
        if self.tokenizer is not None:
            tokens = self.tokenizer([TASK], padding="max_length", max_length=48,
                                    truncation=True, return_tensors="pt")
            out["observation.language.tokens"] = tokens["input_ids"].to(device)
            out["observation.language.attention_mask"] = tokens["attention_mask"].bool().to(device)
        return out

    def inverse_action(self, normalized):
        import torch
        value = normalized[..., :2]
        return value * torch.as_tensor(self.stats["action"]["std"], device=value.device, dtype=value.dtype) + torch.as_tensor(self.stats["action"]["mean"], device=value.device, dtype=value.dtype)


class Input:
    def __init__(self, root):
        import numpy as np
        self.root = Path(root)
        self.manifest = read(self.root / "INPUT.json")
        if sha(self.root / "batch.npz") != self.manifest["batch_sha256"]:
            raise ValueError("Real input archive identity differs")
        self.data = np.load(self.root / "batch.npz", allow_pickle=False)
        if self.manifest["anchors"] != [0, 56, 112] or self.manifest["source_root"] != 2036103000:
            raise ValueError("Frozen engineering sample order changed")

    def raw(self, cursor):
        if not 0 <= cursor < 3:
            raise ValueError("Only three registered main updates")
        return {k: self.data[k][cursor:cursor+1] for k in (*CAMERAS, "observation.state", "action", "action_is_pad")}


def load_tokenizer(root, asset_lock):
    from transformers import AutoTokenizer
    root = Path(root)
    if (asset_lock.get("repo"), asset_lock.get("revision")) != ("google/paligemma-3b-pt-224", "35e4f46485b4d07967e7e9935bc3786aad50687c"):
        raise ValueError("Tokenizer repository/revision differs")
    expected_names = {"tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"}
    if set(asset_lock["files"]) != expected_names:
        raise ValueError("Complete five-file pinned tokenizer required")
    if asset_lock["files"]["tokenizer.json"] != "ef6773c135b77b834de1d13c75a4c98ab7a3684ffd602d1831e1f1bf5467c563" or asset_lock["files"]["tokenizer.model"] != "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6":
        raise ValueError("Tokenizer published LFS identities differ")
    for name, expected in asset_lock["files"].items():
        if sha(root / name) != expected:
            raise ValueError("Tokenizer file differs: " + name)
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "right"
    return tokenizer


def verify_environment(root):
    import importlib.metadata
    import importlib
    lock = read(Path(root) / "ENVIRONMENT_SOURCE_LOCK.json")
    if importlib.metadata.version("lerobot") != "0.4.4":
        raise ValueError("Only frozen LeRobot0.4.4 is supported")
    direct = importlib.metadata.distribution("transformers").read_text("direct_url.json")
    if not direct or json.loads(direct).get("vcs_info", {}).get("commit_id") != lock["transformers_commit"]:
        raise ValueError("Installed transformers lacks the exact pinned VCS source identity")
    from transformers.models.siglip import check
    if not check.check_whether_transformers_replace_is_installed_correctly():
        raise ValueError("Official pi0 transformers check failed")
    for row in lock["receipts"]:
        if "/pi0/" in row["path"]:
            name = Path(row["path"]).stem
            module = importlib.import_module("lerobot.policies.pi0." + name)
            if sha(module.__file__) != row["sha256"]:
                raise ValueError("Native pi0 source SHA differs: " + name)
        elif row["path"].endswith("siglip/check.py") and sha(check.__file__) != row["sha256"]:
            raise ValueError("Official transformer replacement source SHA differs")
    return {"lerobot": "0.4.4", "transformers_commit": lock["transformers_commit"]}


def strict_load(policy, weights, expected_sha):
    """No native from_pretrained fallback, no missing-key allowances."""
    import torch
    from safetensors.torch import load_file
    if sha(weights) != expected_sha:
        raise ValueError("Official pretrained weight SHA mismatch")
    raw = load_file(str(weights), device="cpu")
    mapped = {}
    for key, tensor in raw.items():
        name = key if key.startswith("model.") else "model." + key
        # Only the official pi0 time-MLP spelling alias is permitted.
        name = name.replace("model.time_mlp_in.", "model.action_time_mlp_in.").replace("model.time_mlp_out.", "model.action_time_mlp_out.")
        if name in mapped:
            raise ValueError("Pretrained key collision: " + name)
        mapped[name] = tensor
    target = policy.state_dict()
    # safetensors stores a tied parameter once. Reconstruct only aliases that
    # the actual native model proves to be the same Parameter object; no name
    # heuristic or missing-key allowance can substitute a random embedding.
    aliases = {}
    groups = {}
    for name, parameter in policy.named_parameters(remove_duplicate=False):
        groups.setdefault(id(parameter), []).append(name)
    for names in groups.values():
        present = [name for name in names if name in mapped]
        if not present:
            continue
        for name in present[1:]:
            if not torch.equal(mapped[name], mapped[present[0]]):
                raise ValueError("Inconsistent values for tied pretrained aliases")
        for name in names:
            if name not in mapped:
                mapped[name] = mapped[present[0]]
                aliases[name] = present[0]
    if set(mapped) != set(target):
        raise ValueError({"missing": sorted(set(target)-set(mapped)), "unexpected": sorted(set(mapped)-set(target))})
    census = []
    for name, tensor in mapped.items():
        dest = target[name]
        if dest.shape != tensor.shape or tensor.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Pretrained shape/dtype mismatch: " + name)
        census.append({"name": name, "shape": list(tensor.shape), "source_dtype": str(tensor.dtype), "target_dtype": str(dest.dtype)})
    policy.load_state_dict(mapped, strict=True)
    for name, loaded in policy.state_dict().items():
        if not torch.equal(loaded.cpu(), mapped[name].to(dtype=loaded.dtype)):
            raise ValueError("Pretrained tensor value mismatch: " + name)
    return {"weight_sha256": expected_sha, "strict": True, "all_values_checked": True,
            "pretrained_source_key_count": len(raw), "loaded_state_key_count": len(target),
            "tied_aliases_from_actual_parameter_identity": aliases, "census": census}
