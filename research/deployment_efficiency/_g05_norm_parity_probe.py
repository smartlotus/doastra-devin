"""Throwaway probe: reproduce the teacher preprocessor normalization exactly.

Not part of the deliverable surface; used once to fix the G05 data contract,
then kept as evidence of how the parity claim was established.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEACHER = Path(r'C:\Users\28389\Desktop\lerobot\so101-workspace\work\models\so100-pusht-diffusion')
STATS = TEACHER / 'policy_preprocessor_step_3_normalizer_processor.safetensors'


def main():
    import numpy as np
    import torch
    from safetensors import safe_open
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    print('teach config normalizer payload:')
    with safe_open(str(STATS), framework='pt') as handle:
        keys = sorted(k for k in handle.keys() if k.startswith(('observation.', 'action.')))
        for key in keys:
            tensor = handle.get_tensor(key)
            if key.endswith(('mean', 'std', 'min', 'max')):
                print(f'  {key}: shape={tuple(tensor.shape)} dtype={tensor.dtype}')
                print(f'    {tensor.flatten()[:6].tolist()}')

    policy = get_policy_class('diffusion').from_pretrained(str(TEACHER))
    pre, post = make_pre_post_processors(policy.config, dataset_stats=None,
                                         pretrained_path=str(TEACHER))
    print('pre steps:', [(s.__class__.__name__) for s in pre.steps])

    rng = np.random.default_rng(0)
    top = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    side = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    state = np.asarray([0.11, -0.23, 0.34, 0.05, -0.07], dtype=np.float32)
    raw = {'cam_top': top, 'cam_side': side,
           'Rotation': float(state[0]), 'Pitch': float(state[1]),
           'Elbow': float(state[2]), 'Wrist_Pitch': float(state[3]),
           'Wrist_Roll': float(state[4])}

    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata(
        r'C:/Users/28389/Desktop/lerobot/so101-workspace/work/data/so100-pusht')
    print('meta features:', sorted(meta.features))
    from lerobot.policies.utils import build_inference_frame
    frame = build_inference_frame(observation=raw, ds_features=meta.features,
                                  device=torch.device('cuda'))
    tensor = pre(frame)
    print('pre keys:', sorted(tensor))
    for key in ('observation.images.cam_top', 'observation.images.cam_side', 'observation.state'):
        value = tensor[key]
        print(f'  {key}: shape={tuple(value.shape)} dtype={value.dtype} device={value.device}')
        print(f'    first={value.flatten()[:5].tolist()}')

    # Contract-side reproduction
    from safetensors.torch import load_file
    stats = {k: v.to('cuda') for k, v in load_file(str(STATS)).items()}
    mean = stats['observation.images.cam_top.mean']
    std = stats['observation.images.cam_top.std']
    print('cam_top mean', mean.flatten().tolist(), 'std', std.flatten().tolist())
    image = torch.from_numpy(top.transpose(2, 0, 1).astype(np.float32) / 255.0).to('cuda')
    manual = (image - mean) / (std + 1e-8)
    reference = tensor['observation.images.cam_top'][0]
    print('image max abs diff:', float((manual - reference).abs().max()))
    smin = stats['observation.state.min']
    smax = stats['observation.state.max']
    denom = (smax - smin)
    denom = torch.where(denom == 0, torch.tensor(1e-8, dtype=denom.dtype, device='cuda'), denom)
    manual_state = 2 * (torch.from_numpy(state).to('cuda') - smin) / denom - 1
    print('state max abs diff:', float((manual_state - tensor['observation.state'][0]).abs().max()))
    print('state min/max', smin.tolist(), smax.tolist())
    amax = stats['action.max']
    amin = stats['action.min']
    print('action min/max', amin.tolist(), amax.tolist())
    print('image mean/std', mean.flatten().tolist(), std.flatten().tolist())
    side_mean = stats['observation.images.cam_side.mean']
    side_std = stats['observation.images.cam_side.std']
    side_manual = (torch.from_numpy(side.transpose(2, 0, 1).astype(np.float32) / 255.0).to('cuda')
                   - side_mean) / (side_std + 1e-8)
    print('cam_side max abs diff:',
          float((side_manual - tensor['observation.images.cam_side'][0]).abs().max()))


if __name__ == '__main__':
    main()
