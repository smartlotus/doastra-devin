"""Corrected SmolVLA inference entry for a future authorized 1x3 CPU smoke."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from . import core as c


def select_physical_action(observation, policy, pre, post, features):
    import numpy as np
    import torch
    with torch.inference_mode():
        inputs = c.inference_batch(observation, pre, features, device=policy.config.device)
        normalized = policy.select_action(inputs)
        physical = post(normalized)
        if isinstance(physical, dict):
            physical = physical['action']
        if physical.shape != (1, 2) or not torch.isfinite(physical).all():
            raise ValueError('Expected one finite unnormalized XY action')
        action = physical[0].detach().cpu().numpy()
        if np.any(action < -1) or np.any(action > 1):
            raise ValueError('Action exceeds declared environment range; no silent clipping')
        return action


def load_policy(checkpoint):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(str(checkpoint), local_files_only=True)
    if cfg.type != 'smolvla' or tuple(cfg.image_features) != c.IMAGE_KEYS or cfg.output_features['action'].shape != (2,):
        raise ValueError('Checkpoint does not implement the qualified PushT interface')
    c.validate_policy_features(cfg)
    cfg.device, cfg.vlm_model_name = 'cpu', str(c.VLM)
    cfg.load_vlm_weights = False
    policy = c.policy_class().from_pretrained(str(checkpoint), config=cfg, strict=True, local_files_only=True)
    policy.eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(checkpoint),
                                        preprocessor_overrides={'device_processor': {'device': 'cpu'}})
    return policy, pre, post


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    c.offline_environment()
    c.require_qualification()
    contract = json.loads(Path(args.contract).read_text(encoding='utf8'))
    if contract.get('task') != 'smolvla_bounded_smoke' or contract.get('rollout_authorized') is not True or not contract.get('authorization_source'):
        raise ValueError('Requires a separately authorized bounded rollout contract')
    if contract.get('episodes') != 1 or contract.get('max_steps') != 3:
        raise ValueError('This entry supports only the future 1 episode x 3 step smoke')
    seed = contract['seed']
    if not isinstance(seed, int): raise ValueError('Freeze an integer seed')
    checkpoint = c.local_output(args.checkpoint)
    if c.file_sha(checkpoint / 'model.safetensors') != contract['checkpoint_sha256']:
        raise ValueError('Checkpoint identity mismatch')
    output = c.local_output(args.output)
    if output.exists(): raise FileExistsError('Keep old smoke results immutable')
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    sys.path.insert(0, str(c.SOURCE / 'work/pushT-so100/src'))
    from env_gym_ee import PushT
    policy, pre, post = load_policy(checkpoint)
    env = PushT(c.XML, max_steps=3)
    actions = []
    try:
        observation, _ = env.reset(seed=seed)
        policy.reset()
        for _ in range(3):
            if (c.ROOT / 'STOP').exists(): raise RuntimeError('User STOP')
            action = select_physical_action(observation, policy, pre, post, c.metadata().features)
            observation, _, terminated, truncated, info = env.step(action)
            actions.append({'absolute_xy_meters': action.tolist(), 'info': info})
            if terminated or truncated: break
    finally:
        env.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf8') as f:
        json.dump({'checkpoint': str(checkpoint), 'seed': seed, 'steps': actions,
                   'interpretation': 'interface smoke only; no performance estimate'}, f, indent=2)


if __name__ == '__main__':
    main()
