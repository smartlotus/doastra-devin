"""N6 diffusion student: same data, same protocol, historical architecture.

Why this is a separate module rather than a flag on `student_train.py`:
`make_student` and `validate_train_spec` in `src/spatial/student_train.py` are
hard-wired to ACT (ACTConfig/ACTPolicy) and are part of frozen run identities.
This module re-implements only the policy construction, the training batch
layout and the fitting probe for DiffusionPolicy, and reuses the verified
originals for everything else:

  * `CachedDataset`      - cache loading and hash verification
  * `SampleStream`       - episode/length sampling
  * `save_checkpoint`, `restore_checkpoint`, `verify_checkpoint`, `model_digest`
  * `seed_all`, `rng_state`, `restore_rng`
  * `student_eval.evaluate` + `backend` (evaluation), which the plan verified
    loads Diffusion checkpoints natively (`variants()['diffusion']`) and
    enforces the 100-step DDPM constraint.

Batch layout follows the historical Diffusion configuration
(`work/models/so100-pusht-diffusion/config.json`): n_obs_steps = 2,
horizon = 16, n_action_steps = 6, image keys cam_top/cam_side,
state/action normalisation MIN_MAX (supplied by the bundle statistics).

The probe uses `DiffusionPolicy.diffusion.generate_actions` on an explicitly
stacked batch instead of `predict_action_chunk`, because the latter reads an
internal observation queue that only `select_action` populates. Actions are
generated from the same (t-1, t) observation pair the training batch uses, and
compared against the demonstrator chunk under the same padding mask the ACT
probe uses, so the probe stays comparable across policy classes.
"""
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
import uuid
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from spatial.core import (ROOT as SROOT, inside, read_json, write_json, file_hash, digest,
                          source_files)
from spatial.runtime import Paused, code_fingerprint
from spatial.student_data import CachedDataset
from spatial.student_train import (SampleStream, save_checkpoint, restore_checkpoint,
                                   verify_checkpoint, seed_all, rng_state, restore_rng,
                                   model_digest)

HORIZON = 16
N_OBS = 2
IMAGE_KEYS = ('cam_top', 'cam_side')

SPEC_KEYS = ('updates', 'microbatch', 'accumulate', 'lr', 'weight_decay', 'clip', 'warmup',
             'checkpoint_every', 'seed', 'hours', 'schedule_updates')


def diffusion_spec():
    # schedule_updates is the length the cosine decay is normalised over. It defaults to None,
    # meaning "use updates", which is the behaviour every stage up to N6F ran with. N8-A exists
    # because that coupling is a confound: raising updates from 1000 to 4000 also re-shaped the
    # learning-rate curve, so separating the two needs them set apart.
    return {'updates': 1000, 'microbatch': 4, 'accumulate': 4, 'lr': 1e-4, 'weight_decay': 1e-6,
            'clip': 10., 'warmup': 500, 'checkpoint_every': 1000, 'seed': 4201, 'hours': 8.,
            'schedule_updates': None}


def validate_diffusion_spec(c):
    if set(c) != set(diffusion_spec()):
        raise ValueError('diffusion spec keys')
    for k in ('updates', 'microbatch', 'accumulate', 'warmup', 'checkpoint_every'):
        if type(c[k]) is not int or c[k] < 1:
            raise ValueError(k)
    if c['updates'] > 40000 or c['microbatch'] > 16 or c['accumulate'] > 32:
        raise ValueError('training budget')
    if type(c['seed']) is not int or c['seed'] < 0:
        raise ValueError('seed')
    for k in ('lr', 'clip', 'hours'):
        if not math.isfinite(c[k]) or c[k] <= 0:
            raise ValueError(k)
    if c['hours'] > 168 or not 0 <= c['weight_decay'] < 1:
        raise ValueError('limits')
    if c['schedule_updates'] is not None:
        if type(c['schedule_updates']) is not int or c['schedule_updates'] < 1:
            raise ValueError('schedule_updates must be None or a positive integer')
        if c['schedule_updates'] > 40000:
            raise ValueError('schedule_updates beyond the training budget cap')
        if c['schedule_updates'] <= c['warmup']:
            raise ValueError('the cosine denominator must exceed the warmup horizon')
    return c


def schedule_denominator(c):
    """The update count the cosine decay is normalised over. None means "same as updates"."""
    return c.get('schedule_updates') or c['updates']


def lr_multiplier(c, step):
    """The learning-rate factor at `step`: warmup ramp then cosine over schedule_denominator.

    Module-level rather than a closure inside make_diffusion_student so the schedule shape is testable
    without a GPU, and so the curve N8-A is claimed to have trained under is the same function the
    test exercises rather than a copy of its body.
    """
    if step < c['warmup']:
        return max(1, step) / c['warmup']
    fraction = (step - c['warmup']) / max(1, schedule_denominator(c) - c['warmup'])
    return max(0., .5 * (1 + math.cos(math.pi * min(1, fraction))))


class DiffusionBatchDataset(CachedDataset):
    """CachedDataset whose batch() follows the diffusion observation/action layout."""

    def batch(self, indices, device):
        import torch
        out = {k: [] for k in ('observation.images.cam_top', 'observation.images.cam_side',
                               'observation.state', 'action', 'action_is_pad')}
        for ep, t in indices:
            a = self.arrays[ep]
            n = self.rows[ep]['frames']
            t0 = max(0, t - 1)
            t1 = min(t, n - 1)
            idx = np.arange(t, t + HORIZON)
            for k in IMAGE_KEYS:
                frames = np.stack([a[k][t0], a[k][t1]])            # (N_OBS, H, W, C)
                out['observation.images.' + k].append(frames.transpose(0, 3, 1, 2).astype(np.float32) / 255)
            out['observation.state'].append(np.stack([a['joint_state'][t0], a['joint_state'][t1]]))
            out['action'].append(a['action_xy'][np.minimum(idx, n - 1)].copy())
            out['action_is_pad'].append(idx >= n)
        return {k: torch.from_numpy(np.stack(v)).to(device) for k, v in out.items()}


def template_dir():
    return source_files()['diffusion']


def make_diffusion_student(stats, c):
    """Build the historical Diffusion architecture with this project's statistics."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(str(template_dir()))
    if not isinstance(cfg, DiffusionConfig):
        raise ValueError('Template is not a DiffusionConfig')
    if cfg.num_train_timesteps != 100 or cfg.noise_scheduler_type != 'DDPM':
        raise ValueError('Template drifted from the registered 100-step DDPM')
    cfg.device = 'cuda'
    cfg.use_amp = False
    cfg.push_to_hub = False
    cfg.pretrained_path = None
    cfg.repo_id = None
    if cfg.horizon != HORIZON or cfg.n_obs_steps != N_OBS or cfg.n_action_steps != 6:
        raise ValueError('Template drifted from the registered diffusion layout')
    seed_all(c['seed'])
    policy = DiffusionPolicy(cfg).to('cuda').train()
    tensors = {k: {stat: torch.tensor(value, dtype=torch.float32) for stat, value in values.items()}
               for k, values in stats.items()}
    pre, post = make_pre_post_processors(cfg, dataset_stats=tensors)
    optimizer = torch.optim.Adam(policy.parameters(), lr=c['lr'], weight_decay=c['weight_decay'],
                                betas=(0.95, 0.999), eps=1e-8)
    def multiplier(step):
        return lr_multiplier(c, step)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    return policy, pre, post, optimizer, scheduler


def _stacked(batch):
    """Add the OBS_IMAGES tensor the diffusion model consumes (mirrors forward()).

    Keys are the full feature names produced by the preprocessor pipeline
    (`observation.images.<camera>`), not the short cache keys.
    """
    import torch
    keys = ['observation.images.' + k for k in IMAGE_KEYS]
    batch = dict(batch)
    batch['observation.images'] = torch.stack([batch[k] for k in keys], dim=-4)
    return batch


def update(policy, pre, optimizer, scheduler, dataset, stream, c):
    import torch
    policy.train(); optimizer.zero_grad(set_to_none=True)
    total = 0.; draws = []
    for _ in range(c['accumulate']):
        indices = stream.draw(c['microbatch']); draws.extend(indices)
        batch = pre(dataset.batch(indices, 'cuda'))
        loss, details = policy.forward(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite train loss')
        (loss / c['accumulate']).backward(); total += float(loss.detach()) / c['accumulate']
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), c['clip'], error_if_nonfinite=True)
    optimizer.step(); scheduler.step()
    return {'loss': total, 'grad_norm': float(norm), 'batch_hash': digest(draws),
            'lr': scheduler.get_last_lr()[0]}


def probe_l1(policy, pre, dataset):
    """Chunk-level fitting probe, comparable with the ACT probe."""
    import torch
    state = rng_state(); policy.eval(); errors = []
    try:
        with torch.no_grad():
            for ep, row in enumerate(dataset.rows):
                idx = [(ep, int(t)) for t in np.linspace(0, row['frames'] - 1, 4)]
                batch = pre(dataset.batch(idx, 'cuda'))
                prediction = policy.diffusion.generate_actions(_stacked(batch))
                # generate_actions returns n_action_steps actions starting at the current
                # observation, so the comparison window is the same prefix of the
                # demonstrator chunk.
                steps = prediction.shape[1]
                valid = (~batch['action_is_pad'][:, :steps]).unsqueeze(-1)
                if int(valid.sum()) == 0:
                    continue
                error = ((prediction - batch['action'][:, :steps]).abs() * valid).sum() / (valid.sum() * 2)
                errors.append(float(error.cpu()))
        if not errors or not all(math.isfinite(v) for v in errors):
            raise ValueError('invalid validation loss')
        return float(np.mean(errors))
    finally:
        restore_rng(state); policy.train()


def train_diffusion(run, bundle, ids, c, progress=None, validation_cells=None, drill=False):
    import torch
    validate_diffusion_spec(c)
    run = inside(ROOT, run); run.mkdir(parents=True, exist_ok=True)
    bundle = inside(ROOT, bundle); data = read_json(bundle)
    if any(i not in data['train_ids'] for i in ids):
        raise ValueError('Training split leakage')
    valid_ids = [i for i in data['validation_ids']
                 if validation_cells is None or data['catalog'][i]['cell'] in validation_cells]
    if not valid_ids:
        raise ValueError('No registered validation samples')
    identity = {'policy': 'diffusion', 'recipe': c, 'bundle_hash': file_hash(bundle), 'ids': ids,
                'validation_ids': valid_ids, 'code': code_fingerprint(),
                'template_config_hash': file_hash(template_dir() / 'config.json'),
                'layout': {'horizon': HORIZON, 'n_obs_steps': N_OBS, 'n_action_steps': 6},
                'drill': bool(drill)}
    if (run / 'manifest.json').exists():
        if read_json(run / 'manifest.json') != identity:
            raise ValueError('Training resume identity drift')
    else:
        write_json(run / 'manifest.json', identity)
    if (run / 'terminal.json').exists():
        result = read_json(run / 'terminal.json'); verify_checkpoint(Path(result['checkpoint'])); return result
    dataset = DiffusionBatchDataset(bundle, ids)
    validation = DiffusionBatchDataset(bundle, valid_ids)
    stream = SampleStream([r['frames'] for r in dataset.rows], c['seed'] + 10000)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for registered student training')
    old_flags = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark,
                 torch.backends.cudnn.deterministic)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    policy = pre = post = optimizer = scheduler = None
    started = time.monotonic(); step = 0; elapsed_prior = 0.; attempt = uuid.uuid4().hex
    best = {'loss': float('inf'), 'checkpoint': None}
    try:
        policy, pre, post, optimizer, scheduler = make_diffusion_student(data['stats'], c)
        if (run / 'train_state.json').exists():
            pointer = read_json(run / 'train_state.json')
            state = restore_checkpoint(Path(pointer['checkpoint']), policy, optimizer, scheduler, stream, identity)
            elapsed_record = read_json(run / 'elapsed.json').get('seconds', 0.) if (run / 'elapsed.json').exists() else 0.
            step = state['step']; elapsed_prior = max(state['elapsed'], pointer.get('elapsed', 0), elapsed_record)
            best = state['best']
        else:
            val = probe_l1(policy, pre, validation)
            initial = run / 'checkpoints/step_000000'
            best = {'loss': val, 'checkpoint': str(initial)}
            save_checkpoint(run, 0, policy, pre, post, optimizer, scheduler, stream, identity, 0., val, best)
            write_json(run / 'train_state.json', {'checkpoint': str(initial), 'step': 0, 'elapsed': 0.})
        logs = run / 'logs'; logs.mkdir(exist_ok=True)
        with (logs / (attempt + '.jsonl')).open('x', encoding='utf8') as log:
            def emit(row):
                row.update(updates=step, total_updates=c['updates'],
                           elapsed=elapsed_prior + time.monotonic() - started, attempt=attempt,
                           gpu_allocated_gib=torch.cuda.memory_allocated() / 2 ** 30)
                log.write(json.dumps(row) + '\n'); log.flush()
                if step % 10 == 0 or step == c['updates']:
                    write_json(run / 'heartbeat.json', dict(row, status='RUNNING'), overwrite=True)
                    write_json(run / 'elapsed.json', {'seconds': row['elapsed']}, overwrite=True)
                    if progress:
                        progress(row)
                    print(f"train-diffusion {run.name} update={step}/{c['updates']} loss={row['loss']:.5f}", flush=True)
            while step < c['updates']:
                elapsed = elapsed_prior + time.monotonic() - started
                stopping = (ROOT / 'STOP').exists() or elapsed >= c['hours'] * 3600
                if stopping:
                    val = probe_l1(policy, pre, validation)
                    cp = save_checkpoint(run, step, policy, pre, post, optimizer, scheduler, stream,
                                         identity, elapsed, val, best)
                    write_json(run / 'train_state.json', {'checkpoint': str(cp), 'step': step, 'elapsed': elapsed},
                               overwrite=True)
                    raise Paused('Training paused at optimizer boundary')
                row = update(policy, pre, optimizer, scheduler, dataset, stream, c); step += 1; emit(row)
                if step % c['checkpoint_every'] == 0 or step == c['updates']:
                    val = probe_l1(policy, pre, validation)
                    cp = run / 'checkpoints' / f'step_{step:06d}'
                    if val < best['loss']:
                        best = {'loss': val, 'checkpoint': str(cp)}
                    save_checkpoint(run, step, policy, pre, post, optimizer, scheduler, stream, identity,
                                    elapsed_prior + time.monotonic() - started, val, best)
                    write_json(run / 'train_state.json',
                               {'checkpoint': str(cp), 'step': step,
                                'elapsed': elapsed_prior + time.monotonic() - started}, overwrite=True)
        result = {'status': 'COMPLETE', 'policy': 'diffusion', 'updates': step,
                  'schedule_updates': schedule_denominator(c),
                  'checkpoint': best['checkpoint'], 'last_checkpoint': str(cp),
                  'validation_l1': best['loss'], 'elapsed': elapsed_prior + time.monotonic() - started,
                  'trained': True, 'learnability_validated': False, 'identity_hash': digest(identity)}
        write_json(run / 'terminal.json', result)
        write_json(run / 'heartbeat.json', dict(result, total_updates=c['updates']), overwrite=True)
        return result
    except BaseException as exc:
        write_json(run / 'elapsed.json', {'seconds': elapsed_prior + time.monotonic() - started}, overwrite=True)
        write_json(run / ('failure_' + attempt + '.json'),
                   {'status': 'PAUSED' if isinstance(exc, Paused) else 'FAILED', 'step': step,
                    'error': repr(exc), 'traceback': traceback.format_exc()})
        write_json(run / 'heartbeat.json', {'status': 'PAUSED' if isinstance(exc, Paused) else 'FAILED',
                   'updates': step, 'total_updates': c['updates'], 'error': repr(exc)}, overwrite=True)
        raise
    finally:
        policy = pre = post = optimizer = scheduler = None
        gc.collect(); torch.cuda.empty_cache()
        torch.use_deterministic_algorithms(old_flags[0])
        torch.backends.cudnn.benchmark = old_flags[1]; torch.backends.cudnn.deterministic = old_flags[2]
