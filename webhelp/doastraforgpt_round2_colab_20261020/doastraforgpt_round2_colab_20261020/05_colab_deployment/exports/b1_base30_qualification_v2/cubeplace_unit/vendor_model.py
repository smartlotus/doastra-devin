"""Exact ACT model and seed/RNG helpers from the current CubePlace source."""
import random
import numpy as np
from .vendor_data import TASK_REFERENCE_CONTRACTS

def model(spec, image_size):
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.configs.types import FeatureType, PolicyFeature
    state_shape = ((6 + sum(TASK_REFERENCE_CONTRACTS[spec.task_reference]["shape"]))
                   if spec.task_reference is not None else 6,)
    if spec.control_memory is not None:
        state_shape = (state_shape[0] + 3,)
    inputs = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=state_shape),
              **{f"observation.images.{c}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, image_size, image_size)) for c in ("cam_top", "cam_side")}}
    if spec.task_reference is not None:
        contract = TASK_REFERENCE_CONTRACTS[spec.task_reference]
        if contract.get("concat_into") != "observation.state":
            raise ValueError("Only concatenated task references are supported by this policy")
    cfg = ACTConfig(input_features=inputs,
                    output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(4,))},
                    device=spec.device, chunk_size=spec.chunk_size, n_action_steps=spec.action_steps,
                    dim_model=spec.dim_model, n_heads=4, dim_feedforward=spec.dim_model * 4,
                    n_encoder_layers=spec.encoder_layers, n_decoder_layers=1,
                    latent_dim=16, n_vae_encoder_layers=1,
                    pretrained_backbone_weights=spec.pretrained_backbone_weights,
                    dropout=0., kl_weight=10., push_to_hub=False)
    return ACTPolicy(cfg).to(spec.device)

def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

def tensor_digest(policy):
    import hashlib
    h = hashlib.sha256()
    for name, value in policy.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def rng_state():
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}

def restore_rng(state):
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])

def validation(policy, dataset, device):
    import torch
    saved = rng_state()
    total, denominator = 0., 0
    policy.eval()
    try:
        with torch.no_grad():
            for i, row in enumerate(dataset.rows):
                indices = [(i, int(t)) for t in np.linspace(0, row["frames"] - 1, 4)]
                batch = dataset.batch(indices, device)
                prediction = policy.predict_action_chunk(batch)
                mask = (~batch["action_is_pad"]).unsqueeze(-1)
                total += float(((prediction - batch["action"]).abs() * mask).sum())
                denominator += int(mask.sum()) * 4
        return total / denominator
    finally:
        restore_rng(saved)
        policy.train()
