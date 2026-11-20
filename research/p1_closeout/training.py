"""Exactly four fixed-endpoint BC trainings with full training-state resume."""
from pathlib import Path
import random
import time
import os
import numpy as np
from research.skill_recovery import common
from .data import Windows
from .model import build
from .runtime import Budget, Paused, progress, bind


def load_checkpoint(pointer):
    import torch
    record = common.read_json(pointer)
    candidates = [record['current']] + ([record['previous']] if record.get('previous') else [])
    for entry in candidates:
        file = Path(pointer).parent / entry['file']
        if file.is_file() and common.sha256_file(file) == entry['sha256']:
            payload = torch.load(file, map_location='cpu', weights_only=False)
            if payload['step'] != entry['step']: raise ValueError('checkpoint step mismatch')
            return payload
    raise ValueError('no complete checkpoint remains; preserve corruption evidence')


def save_checkpoint(run, model, optimizer, step, rng, data, identity):
    import torch
    run = Path(run)
    path = run / 'CHECKPOINT.json'
    prior = None
    if path.exists():
        old_pointer = common.read_json(path)
        for entry in [old_pointer['current'], old_pointer.get('previous')]:
            if entry and (run / entry['file']).is_file() and common.sha256_file(run / entry['file']) == entry['sha256']:
                prior = entry; break
    # Unique paths keep the previous validated checkpoint alive during commit.
    file = run / 'checkpoints' / f'step_{step:06d}_{time.time_ns()}.pt'
    file.parent.mkdir(parents=True, exist_ok=True)
    payload = {'format': 1, 'step': step, 'identity': identity,
        'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
        'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'sampler_rng': rng.bit_generator.state, 'state_min': data.state_min, 'state_span': data.state_span,
        'scheduler': None, 'scaler': None, 'gradient_accumulation': 'saved only after complete update'}
    tmp = file.with_suffix('.tmp')
    with tmp.open('wb') as handle:
        torch.save(payload, handle); handle.flush(); os.fsync(handle.fileno())
    torch.load(tmp, map_location='cpu', weights_only=False)
    common.atomic_replace(tmp, file)
    current = {'file': str(file.relative_to(run)), 'sha256': common.sha256_file(file), 'step': step}
    common.write_json(path, {'current': current, 'previous': prior})
    keep = {current['file']} | ({prior['file']} if prior else set())
    for old in file.parent.glob('step_*.pt'):
        old_step = int(old.name.split('_')[1])
        if str(old.relative_to(run)) not in keep and old_step not in (1000, 2000, 3000):
            old.unlink()  # Only superseded checkpoints created by this writer; keep milestones.
    return path


def train(cfg, run, arm, seed, *, device='cuda', updates=None):
    import torch
    run = Path(run)
    limit = cfg['train']['updates'] if updates is None else int(updates)
    if updates is not None and not run.is_relative_to(common.ROOT / '.runtime'):
        raise ValueError('short training verification must use isolated .runtime run')
    identity = bind(run, cfg, extra={'arm': arm, 'seed': seed, 'updates': limit})
    budget = Budget(run, cfg['caps_hours']['train_per_arm_seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    data = Windows(cfg)
    model = build(cfg, arm, device=device)
    groups = [{'params': model.head.parameters(), 'lr': cfg['train']['head_lr']}]
    if arm == 'imagenet_finetuned':
        groups.append({'params': model.backbone.parameters(), 'lr': cfg['train']['backbone_lr']})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg['train']['weight_decay'])
    rng = np.random.default_rng(seed)
    step = 0
    pointer = run / 'CHECKPOINT.json'
    if pointer.exists():
        saved = load_checkpoint(pointer)
        if saved['identity'] != identity: raise ValueError('checkpoint recipe identity mismatch')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'])
        if saved['cuda_rng']: torch.cuda.set_rng_state_all(saved['cuda_rng'])
        rng.bit_generator.state = saved['sampler_rng']; step = saved['step']
    loss = None
    micro = cfg['train']['microbatch']; batch = cfg['train']['effective_batch']
    if batch % micro: raise ValueError('effective batch must be divisible by microbatch')
    try:
        while step < limit:
            budget.tick()
            indices = rng.integers(len(data.pools['train']), size=batch)
            optimizer.zero_grad(set_to_none=True)
            value = 0.
            for start in range(0, batch, micro):
                x, y = data.batch(indices[start:start + micro], device=device)
                part = torch.nn.functional.smooth_l1_loss(model(x), y, beta=cfg['train']['beta']) / (batch // micro)
                if not torch.isfinite(part): raise ValueError('nonfinite training loss')
                part.backward(); value += part.item()
            optimizer.step(); step += 1; loss = value
            if step % cfg['train']['checkpoint_every'] == 0 or step == limit:
                save_checkpoint(run, model, optimizer, step, rng, data, identity)
            progress(run, f'{arm} seed{seed}', updates=step, updates_planned=limit, loss=loss)
            budget.tick()
    except Paused:
        save_checkpoint(run, model, optimizer, step, rng, data, identity)
        return None
    model.eval()
    errors = []
    with torch.inference_mode():
        for start in range(0, len(data.pools['validation']), micro):
            budget.tick()
            x, y = data.batch(range(start, min(start + micro, len(data.pools['validation']))), 'validation', device)
            p = data.stats.unnormalize(model(x).cpu().numpy())
            labels = data.stats.unnormalize(y.cpu().numpy())
            errors.append(p - labels)
    errors = np.concatenate(errors)
    result = {'status': 'COMPLETE', 'arm': arm, 'seed': seed, 'updates': step,
        'training_windows': len(data.pools['train']), 'validation_windows': len(errors),
        'validation_coord_mae_mm': float(np.abs(errors).mean() * 1000),
        'endpoint_checkpoint_sha256': common.read_json(pointer)['current']['sha256'],
        'selection': 'fixed endpoint; validation not used for checkpoint selection',
        'bn': cfg['train']['bn'], 'wall_seconds': budget.state['spent_seconds'],
        'parameters_total': sum(p.numel() for p in model.parameters()),
        'parameters_trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'contract_digest': cfg['digest']}
    budget.tick()
    common.write_json(run / 'RESULT.json', result)
    model.cpu()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return result
