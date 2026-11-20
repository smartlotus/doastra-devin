"""Batching probe for the group-b diffusion sampler: how does generate_actions scale with batch?

Answers one question before any vectorized-rollout work is committed to: with B episodes fed
through one denoising sweep, does wall time per episode drop? Reads a real checkpoint, writes a
single JSON report, and changes nothing else.

Note on reproducibility: the sampler draws [B, ...] noise, so a batched call cannot reproduce the
exact per-episode trajectory of a batch-1 call even with the same seed. Batching is therefore a
change of *realization*, not of *distribution*, and must be accepted only after a distribution
A/B on success/coverage. This probe measures speed only.
"""
import argparse
import datetime
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.runtime/n6b_batch_probe.json'
CHECKPOINT = ROOT / 'runs/n6_coverage_diffusion/train_b_d8_4201/checkpoints/step_001000'


def make_batch(device, batch, n_obs, channels, size, state_dim):
    import torch
    images = torch.rand(batch, n_obs, channels, size, size, device=device)
    stacked = torch.stack([images, images.clone()], dim=1)          # [B, n_cam, n_obs, C, H, W]
    state = torch.rand(batch, n_obs, state_dim, device=device)
    return {'observation.images': stacked, 'observation.images.cam_top': images,
            'observation.images.cam_side': images.clone(), 'observation.state': state}


def time_call(fn, warmup, repeats):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    marks = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        marks.append(time.perf_counter() - start)
    marks.sort()
    return {'median_s': round(marks[len(marks) // 2], 3), 'min_s': round(marks[0], 3),
            'max_s': round(marks[-1], 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    ap.add_argument('--batches', default='1,2,4,8,16')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--warmup', type=int, default=1)
    args = ap.parse_args()

    import torch
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from spatial.student_train import verify_checkpoint

    cp = args.checkpoint.resolve()
    receipt = verify_checkpoint(cp)
    policy = DiffusionPolicy.from_pretrained(str(cp)).to('cuda').eval()
    cfg = policy.config

    def scheduler_steps():
        for name in dir(policy.diffusion):
            if 'scheduler' not in name:
                continue
            try:
                obj = getattr(policy.diffusion, name)
            except AttributeError:
                continue
            timesteps = getattr(obj, 'timesteps', None)
            if timesteps is not None and len(timesteps):
                return len(timesteps), name
        return int(cfg.num_train_timesteps), 'num_train_timesteps (fallback)'

    steps, steps_source = scheduler_steps()
    obs_keys = [k for k, v in cfg.input_features.items() if v.type == 'VISUAL']
    shape = cfg.input_features[obs_keys[0]].shape
    state_shape = cfg.input_features['observation.state'].shape
    print(f'checkpoint={receipt["files"]["model.safetensors"][:12]} denoising_steps={steps} '
          f'({steps_source}) cameras={len(obs_keys)} image={shape} state={state_shape} '
          f'n_action_steps={cfg.n_action_steps}', flush=True)

    rows = [{'batch': 0, 'note': 'baseline env steps per policy call',
             'actions_per_call': cfg.n_action_steps}]
    reference = None
    for b in [int(x) for x in args.batches.split(',')]:
        batch = make_batch('cuda', b, cfg.n_obs_steps, shape[0], shape[1], state_shape[-1])
        try:
            with torch.no_grad():
                timing = time_call(lambda: policy.diffusion.generate_actions(batch),
                                   args.warmup, args.repeats)
        except torch.cuda.OutOfMemoryError:
            rows.append({'batch': b, 'error': 'CUDA out of memory'})
            print(f'B={b}: OOM', flush=True)
            torch.cuda.empty_cache()
            break
        per_episode = timing['median_s'] / b
        if reference is None:
            reference = timing['median_s']
        row = dict(timing, batch=b, s_per_episode=round(per_episode, 3),
                   speedup_vs_b1=round(reference / timing['median_s'], 2),
                   ms_per_denoising_step=round(1000 * timing['median_s'] / max(1, steps), 2),
                   allocated_gib=round(torch.cuda.memory_allocated() / 2 ** 30, 2))
        rows.append(row)
        print(f"B={b:>3}: median {timing['median_s']:.3f}s  per-episode {per_episode:.3f}s  "
              f"x{reference / timing['median_s']:.2f} vs B=1  {row['ms_per_denoising_step']}ms/step",
              flush=True)
        del batch
        torch.cuda.empty_cache()

    out = {'generated': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'checkpoint': str(cp.relative_to(ROOT)).replace('\\', '/'),
           'checkpoint_hash': receipt['files']['model.safetensors'], 'denoising_steps': steps,
           'n_obs_steps': cfg.n_obs_steps, 'n_action_steps': cfg.n_action_steps,
           'image_shape': list(shape), 'repeats': args.repeats, 'rows': rows,
           'caveat': 'batched noise cannot reproduce batch-1 trajectories; needs a distribution A/B'}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
