"""R-BC recovery training: one BC-only recipe on a fixed 5000-update timeline.

What this entry point registers for ``RBC-SPATIAL-20261006`` (all together, a
combined engineering recipe per the recovery plan - not a single-factor
experiment):

* the spatial-grid student (:mod:`research.skill_recovery.spatial_student`)
  with its own normalization document (ImageNet or train pixel stats; train
  state/action min-max);
* windows from the current bundle's 40 train IDs, *including* the legal
  anchor-0 first-frame repeat window;
* masked SmoothL1 in normalized action units, beta=0.02; the physical mm
  meaning of beta is derived from the train span and written into the run;
* AdamW with backbone/head parameter groups (1e-5 / 1e-4) on a fixed
  5000-update cosine timeline; ``--limit 1000`` executes the *first 1000
  steps* of that timeline and is not a re-parameterized short cosine;
* checkpoint selection by ``fixed_endpoint`` (the registered default) or
  ``held_out`` (episode-isolated validation windows only; the training-pool
  diagnostic loss is never a selection criterion);
* full-training-state checkpoints (weights, optimiser, scheduler, RNG,
  sampler cursor, counters) via the frozen G05 checkpoint utilities, so
  resume is exact rather than approximate;
* budget ledger, STOP handling and heartbeat identical in shape to G05.

Every dispatch requires an ``authorization.json`` bound to this run's config
digest; the plan's 20-GPU-hour first-cycle ceiling is a *user* decision, not
something this code grants itself.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

BUNDLE_PATH = ROOT / 'runs/g05_data_bundle/bundle.json'
CONFIG_DIR = ROOT / 'research/skill_recovery/configs'

SOURCE_MODULES = (
    'research/skill_recovery/common.py',
    'research/skill_recovery/spatial_student.py',
    'research/skill_recovery/train.py',
    'research/deployment_efficiency/g05_student.py',
    'research/deployment_efficiency/g05_data.py',
)


def write_json(path, payload):
    from research.skill_recovery.common import write_json as write
    return write(path, payload)


def read_json(path):
    from research.skill_recovery.common import read_json as read
    return read(path)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def default_spec():
    """The pinned backbone weights block, identical to the frozen student's."""
    from research.deployment_efficiency import g05_protocol
    protocol = g05_protocol.load_protocol(
        ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json')
    return {
        'hidden_dim': 256, 'n_heads': 8, 'encoder_layers': 4, 'decoder_layers': 4,
        'ffn_dim': 1024, 'dropout': 0.1, 'horizon': 16, 'grid': 7,
        'backbone_weights': protocol['student']['backbone_weights'],
    }


def _strip_volatile(value):
    """Deep-copy a config body without its wall-clock timestamp fields.

    ``created_utc``/``generated_utc``/``granted_utc`` record when a document
    was written; they must not enter the digest or two builds of the same
    recipe straddling a second boundary would mint authorizations under
    different digests.
    """
    if isinstance(value, dict):
        return {key: _strip_volatile(item) for key, item in value.items()
                if key not in ('created_utc', 'generated_utc', 'granted_utc')}
    if isinstance(value, list):
        return [_strip_volatile(item) for item in value]
    return value


def config_digest_of(config):
    """The digest of a config document, timestamps excluded."""
    return digest(_strip_volatile({key: value for key, value in config.items()
                                   if key != 'config_digest'}))


def build_config(*, image_mode='imagenet', grid=7, selection='fixed_endpoint',
                 microbatch=2, accumulate=8, warmup=500, weight_decay=1e-6,
                 grad_clip=10.0, seeds=(5101, 5102), checkpoint_every=250,
                 bundle_path=BUNDLE_PATH):
    """Compose the full R-BC config document and compute its digest."""
    from research.skill_recovery import common
    from research.skill_recovery.spatial_student import (
        BETA_NORMALIZED, BACKBONE_LR, HEAD_LR, TIMELINE_UPDATES,
        StudentNormalization,
    )
    if selection not in ('fixed_endpoint', 'held_out'):
        raise ValueError("selection must be 'fixed_endpoint' or 'held_out'")
    bundle = common.load_bundle(bundle_path)
    train_stats = common.compute_train_statistics(bundle, bundle_path=bundle_path)
    # The image statistics the student will actually consume are selected HERE,
    # at config time, by the same routing the normalization class documents
    # (2026-10-07 plan §6.4): 'imagenet' stores the ImageNet constants,
    # 'train' stores the train-estimated pixel statistics. The production path
    # previously inlined train-estimated stats regardless of image_mode, which
    # made the label describe a recipe that never ran; older config_used.json
    # documents keep their recorded bytes and remain the authority for their
    # own checkpoints.
    normalization = StudentNormalization.from_train_statistics(
        train_stats, image_mode=image_mode).to_dict()
    # reference copy of the train-estimated pixel statistics: diagnostics and
    # comparisons only, never the model input unless image_mode='train'
    normalization['train_pixel_stats_reference'] = train_stats['images']
    config = {
        'schema': 'rbc-recovery-config-v1',
        'config_id': 'RBC-SPATIAL-20261006',
        'created_utc': common.now_utc(),
        'student': dict(default_spec(), grid=int(grid)),
        'normalization': normalization,
        'training': {
            'loss': 'masked_smooth_l1_normalized_action_units',
            'beta_normalized': BETA_NORMALIZED,
            'timeline_updates': TIMELINE_UPDATES,
            'warmup': int(warmup),
            'head_lr': HEAD_LR, 'backbone_lr': BACKBONE_LR,
            'weight_decay': float(weight_decay), 'grad_clip': float(grad_clip),
            'microbatch': int(microbatch), 'accumulate': int(accumulate),
            'effective_batch': int(microbatch) * int(accumulate),
            'seeds': [int(seed) for seed in seeds],
            'checkpoint_every': int(checkpoint_every),
            'selection': selection,
            'include_first_frame_repeat': True,
            'held_out_source': 'bundle.validation_ids (episode-isolated)',
            # the model consumes RAW two-frame states via batch['states_raw'];
            # the recorded state min/max are loss/diagnostic coordinates only
            # and no state normalization enters the encoder (plan §6.4)
            'state_input': 'states_raw (unnormalized two-frame joint states)',
            'note': 'physical beta meaning recorded per run from '
                    'the train action span; train min/max are not physical bounds',
        },
        'bundle': {'path': str(Path(bundle_path)), 'sha256': common.sha256_file(bundle_path),
                   'train_episodes': len(bundle['train_ids'])},
        'train_statistics': train_stats,
    }
    config['config_digest'] = config_digest_of(config)
    return config


def source_fingerprint():
    entries = {}
    for relative in SOURCE_MODULES:
        path = ROOT / relative
        entries[relative] = common_sha256(path)
    return entries


def common_sha256(path):
    from research.skill_recovery.common import sha256_file
    return sha256_file(path)


def training_identity(config, config_digest, seed):
    return {
        'schema': 'rbc-training-identity-v1',
        'config_id': config['config_id'],
        'config_digest': config_digest,
        'seed': int(seed),
        'student': {key: config['student'][key] for key in
                    ('hidden_dim', 'n_heads', 'encoder_layers', 'decoder_layers',
                     'ffn_dim', 'dropout', 'horizon', 'grid')},
        'normalization': config['normalization'],
        'training': config['training'],
        'bundle_sha256': config['bundle']['sha256'],
        'source_fingerprint': source_fingerprint(),
        'save_rng': True,
    }


def run_root_for(config_digest, seed, root=ROOT):
    return Path(root) / f'runs/rbc_spatial_seed{seed}_{config_digest[:12]}'


def freeze_authorization(config_digest, *, cap_hours, user_note, run_root,
                         actions=('train-rbc',)):
    from research.skill_recovery.common import write_json
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    auth = {'schema': 'deployment-efficiency-authorization-v1',
            'execution_enabled': True,
            'authorized_by_user': user_note,
            'authorized_actions': list(actions),
            'protocol_digest': config_digest,
            'cap_hours': float(cap_hours),
            'granted_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'scope': 'R-BC skill recovery: BC-only training of the spatial student; '
                     'no distillation, no RL, no final-evaluation resets, no robot '
                     'hardware'}
    write_json(run_root / 'authorization.json', auth)
    return auth


class Stream:
    """Resumable sampler stream (same shape as the G05 training stream)."""

    def __init__(self, sampler):
        self.sampler = sampler

    def draw(self):
        return self.sampler.draw()

    def state(self):
        return self.sampler.state()

    def restore(self, state):
        return self.sampler.restore(state)


def build_batch_normalized(dataset, normalization, windows, device):
    """A batch with the student's own normalization applied to images/states.

    The model consumes ``states_raw`` (raw two-frame joint states) and the
    per-camera normalized images. ``states_normalized`` is a diagnostic copy
    only - nothing in the student reads it (2026-10-07 plan §6.4 makes the
    consumed tensor explicit instead of implying state normalization).
    """
    import torch
    batch = dataset.build_batch(windows, device)
    batch['images'] = {
        camera: normalization.normalize_images(camera, tensor)
        for camera, tensor in batch['images'].items()}
    batch['states_normalized'] = normalization.normalize_state(batch['states_raw'])
    batch['expert_u'] = normalization.normalize_action(batch['expert_actions'])
    return batch


def executed_lane_error_m(model, normalization, dataset, windows, *, device,
                          batch_size=8):
    """Physical mm error of the executed six lanes against expert actions.

    A reporting metric on whatever pool it is handed: the training-pool copy is
    a fit diagnostic; the validation-episode copy is the held-out counterpart.
    Neither is ever a silent model-selection criterion - selection rules are
    explicit in the run config.
    """
    import torch
    from research.skill_recovery.common import SUCCESS_DXY_M  # noqa: F401
    model.eval()
    per_lane = [0.0] * 6
    per_lane_count = [0] * 6
    normalized_losses = []
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            batch = build_batch_normalized(dataset, normalization,
                                           windows[start:start + batch_size], device)
            prediction = model.forward(batch)
            pred_phys = normalization.unnormalize_action(prediction)
            executed = 6
            mask = batch['action_mask'][:, :executed]
            error = (pred_phys[:, :executed] - batch['expert_actions'][:, :executed]) \
                .abs() * mask.unsqueeze(-1)
            count = mask.sum(dim=0)
            for lane in range(executed):
                if float(count[lane]) > 0:
                    per_lane[lane] += float(error[:, lane].sum())
                    per_lane_count[lane] += int(count[lane])
            from research.skill_recovery.spatial_student import \
                masked_smooth_l1_normalized
            loss, _lanes = masked_smooth_l1_normalized(
                prediction, batch['expert_u'], batch['action_mask'])
            normalized_losses.append(float(loss))
    model.train()
    total_count = sum(per_lane_count)
    return {
        'windows': len(windows),
        'executed_lane_mean_abs_error_mm': (
            [round(1000.0 * value / count, 4) if count else None
             for value, count in zip(per_lane, per_lane_count)]),
        'executed_lane_mean_abs_error_mm_overall': (
            round(1000.0 * sum(per_lane) / total_count, 4) if total_count else None),
        'masked_smooth_l1_normalized': (sum(normalized_losses) / len(normalized_losses)
                                        if normalized_losses else None),
    }


def _fixed_diagnostic_windows(dataset, limit=64):
    if len(dataset.windows) <= limit:
        return list(dataset.windows)
    stride = max(1, len(dataset.windows) // limit)
    return list(dataset.windows)[::stride][:limit]


def held_out_windows(dataset, limit=512):
    return list(dataset.windows)[:limit]


def train(config, config_digest, *, seed, run_root, budget, device='cuda',
          limit=None, progress=None):
    import torch
    from research.deployment_efficiency import execution
    from research.deployment_efficiency.g05_student import (
        cosine_multiplier, load_checkpoint, prime_optimizer_state,
        save_checkpoint, seed_all,
    )
    from research.skill_recovery import common
    from research.skill_recovery.spatial_student import build_model

    training = config['training']
    if seed not in training['seeds']:
        raise SystemExit(f'seed {seed} is not registered in this config; '
                         f'registered seeds: {training["seeds"]}')
    spec = dict(config['student'])
    from research.skill_recovery.spatial_student import StudentNormalization
    normalization = StudentNormalization({
        'schema': 'rbc-normalization-v1',
        'image_mode': config['normalization']['image_mode'],
        'eps': 1e-8,
        'stats': config['normalization']['stats'],
    })
    bundle = common.load_bundle(config['bundle']['path'])
    dataset = common.RecoveryWindowDataset(
        bundle, bundle['train_ids'],
        common.window_pool(bundle, bundle['train_ids'],
                           include_first_frame_repeat=bool(
                               training['include_first_frame_repeat'])))
    windows = list(dataset.windows)
    sampler_pool = windows
    from research.deployment_efficiency.g05_data import EpisodeSampler
    sampler = EpisodeSampler(sampler_pool, seed, training['microbatch'],
                             training['timeline_updates'])
    stream = Stream(sampler)

    backbone_path = 'pinned' if spec.get('backbone_weights') else None
    seed_all(seed)
    model = build_model(spec, normalization, backbone_path=backbone_path,
                        device=device)
    optimizer = torch.optim.AdamW(
        [{'params': group['params'], 'lr': group['lr'],
          'name': group.get('name')} for group in model.parameter_groups()],
        weight_decay=training['weight_decay'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: cosine_multiplier(
            step, warmup=training['warmup'], updates=training['timeline_updates']))
    prime_optimizer_state(optimizer)
    optimizer.zero_grad(set_to_none=True)

    identity = training_identity(config, config_digest, seed)
    identity_path = Path(run_root) / 'identity.json'
    if identity_path.is_file():
        if read_json(identity_path) != identity:
            raise ValueError('training identity drift: the run directory belongs to '
                             'a different config/seed/material combination')
    else:
        write_json(identity_path, identity)
    # the serving/eval entries rebuild the student from this document; write it
    # once and refuse silent edits
    config_used = Path(run_root) / 'config_used.json'
    if config_used.is_file():
        if read_json(config_used) != config:
            raise ValueError('config_used.json drift: the run directory belongs to '
                             'a different config document')
    else:
        write_json(config_used, config)
    write_json(Path(run_root) / 'BETA_PHYSICAL_MM.json',
               {'schema': 'rbc-beta-physical-v1',
                'beta_normalized': training['beta_normalized'],
                'beta_physical_m_per_dim': normalization.beta_physical_m(),
                'meaning': 'SmoothL1 quadratic-region half-width expressed in the '
                           'normalized action coordinate; per-dimension physical '
                           'equivalent from the train action span',
                'note': 'train action min/max are loss coordinates only, not '
                        'physical action bounds'})

    diagnostic_windows = _fixed_diagnostic_windows(dataset)
    held_dataset = None
    held_windows = []
    if training['selection'] == 'held_out':
        held_dataset = common.RecoveryWindowDataset(
            bundle, bundle['validation_ids'],
            common.window_pool(bundle, bundle['validation_ids'],
                               include_first_frame_repeat=False))
        held_windows = held_out_windows(held_dataset)
        if not held_windows:
            raise SystemExit('the bundle carries no usable validation windows')

    state_path = Path(run_root) / 'train_state.json'
    step, elapsed_prior = 0, 0.0
    selection = {'kind': training['selection'], 'best': None, 'selected': None}
    if state_path.is_file():
        pointer = read_json(state_path)
        restored = load_checkpoint(pointer['checkpoint'], model, optimizer,
                                   scheduler, stream, identity)
        step = int(restored['step'])
        elapsed_prior = float(restored['elapsed_seconds'])
        selection = restored.get('stage_state', {}).get('selection', selection)
    else:
        metric = executed_lane_error_m(model, normalization, dataset,
                                       diagnostic_windows, device=device)
        checkpoint = save_checkpoint(run_root, 0, model, optimizer, scheduler,
                                     stream, identity, 0.0, metric,
                                     stage_state={'selection': selection})
        write_json(state_path, {'checkpoint': str(checkpoint), 'step': 0,
                                'elapsed': 0.0})
        if training['selection'] == 'held_out' and held_windows:
            held_metric = executed_lane_error_m(model, normalization, held_dataset,
                                                held_windows, device=device)
            selection = {'kind': 'held_out', 'best': held_metric,
                         'selected': str(checkpoint)}

    logs = Path(run_root) / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f'rbc_seed{seed}.jsonl'
    started = time.monotonic()
    target = training['timeline_updates'] if limit is None \
        else min(training['timeline_updates'], step + int(limit))
    checkpoint_every = int(training['checkpoint_every'])
    beta = float(training['beta_normalized'])
    accumulate = int(training['accumulate'])

    def maybe_checkpoint(current_step, elapsed, final=False):
        nonlocal selection
        metric = executed_lane_error_m(model, normalization, dataset,
                                       diagnostic_windows, device=device)
        held_metric = None
        if training['selection'] == 'held_out':
            held_metric = executed_lane_error_m(model, normalization, held_dataset,
                                                held_windows, device=device)
            better = selection['best'] is None or \
                (held_metric['masked_smooth_l1_normalized'] is not None and
                 held_metric['masked_smooth_l1_normalized'] <
                 selection['best'].get('masked_smooth_l1_normalized', float('inf')))
        else:
            better = final
        checkpoint = save_checkpoint(run_root, current_step, model, optimizer,
                                     scheduler, stream, identity, elapsed, metric,
                                     stage_state={'selection': selection,
                                                  'held_out_metric': held_metric})
        if better:
            selection = {'kind': training['selection'],
                         'best': held_metric or metric,
                         'selected': str(checkpoint)}
            write_json(state_path, {'checkpoint': str(checkpoint),
                                    'step': current_step, 'elapsed': elapsed,
                                    'selection': selection})
        return checkpoint

    while step < target:
        if budget.exhausted():
            write_json(Path(run_root) / 'BUDGET_EXHAUSTED.json',
                       {'step': step, 'spent_seconds': budget.state['spent_seconds']})
            break
        if (Path(run_root) / 'STOP').exists():
            write_json(Path(run_root) / 'PAUSE_REQUEST.json',
                       {'step': step, 'at': common.now_utc()})
            break
        phase_start = budget.clock()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, physical_mm = 0.0, 0.0
        drawn_ids = []
        for _ in range(accumulate):
            batch = build_batch_normalized(dataset, normalization, stream.draw(),
                                           device)
            drawn_ids.extend(batch['window_ids'])
            prediction = model.forward(batch)
            from research.skill_recovery.spatial_student import \
                masked_smooth_l1_normalized
            loss, _lanes = masked_smooth_l1_normalized(
                prediction, batch['expert_u'], batch['action_mask'], beta=beta)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite R-BC loss at step {step}')
            (loss / accumulate).backward()
            total += float(loss.detach()) / accumulate
            mask = batch['action_mask']
            executed = min(6, prediction.shape[1])
            error = (normalization.unnormalize_action(prediction)[:, :executed]
                     - batch['expert_actions'][:, :executed]).abs()
            physical_mm += float((error * mask[:, :executed].unsqueeze(-1)).sum()
                                 / mask[:, :executed].sum().clamp(min=1.0)) * 1000.0 \
                / accumulate
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   training['grad_clip'],
                                                   error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        elapsed = elapsed_prior + time.monotonic() - started
        budget.charge('train:rbc', budget.clock() - phase_start)
        row = {'step': step, 'timeline_updates': training['timeline_updates'],
               'loss_normalized': round(total, 8),
               'executed_lane_mae_mm_batch': round(physical_mm, 4),
               'grad_norm': float(grad_norm),
               'lr': [round(value, 10) for value in scheduler.get_last_lr()],
               'elapsed_seconds': round(elapsed, 2),
               'drawn': drawn_ids,
               'gpu_allocated_gib': (torch.cuda.memory_allocated() / 2 ** 30
                                     if torch.cuda.is_available() else 0.0)}
        with log_path.open('a', encoding='utf-8') as stream_file:
            stream_file.write(json.dumps(row, ensure_ascii=False) + '\n')
        if progress is not None and (step % 10 == 0 or step == target):
            progress(row)
        write_json(Path(run_root) / 'heartbeat.json',
                   dict(row, status='RUNNING',
                        expected_updates=training['timeline_updates']))
        if step % checkpoint_every == 0 or step >= target or step == target:
            maybe_checkpoint(step, elapsed, final=(step >= target))

    result = {'schema': 'rbc-training-result-v1', 'arm': 'R_BC', 'seed': seed,
              'status': 'COMPLETE' if step >= target else 'PARTIAL',
              'updates': step,
              'timeline_updates': training['timeline_updates'],
              'executed_prefix': target,
              'selection': selection,
              'elapsed_seconds': round(elapsed_prior + time.monotonic() - started, 2),
              'budget_spent_seconds': round(budget.state['spent_seconds'], 2),
              'identity_hash': digest(identity)}
    write_json(Path(run_root) / 'RESULT.json', result)
    write_json(Path(run_root) / 'heartbeat.json', dict(result,
                                                       status=result['status']))
    return result


def selected_checkpoint(run_root):
    """The run's selected checkpoint path per its registered selection rule."""
    result = read_json(Path(run_root) / 'RESULT.json')
    selection = result.get('selection') or {}
    checkpoint = selection.get('selected')
    if not checkpoint:
        raise SystemExit(f'run {run_root} carries no selected checkpoint')
    from research.deployment_efficiency.g05_student import verify_checkpoint
    verify_checkpoint(checkpoint)
    return checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')

    write_cfg = sub.add_parser('write-config',
                               help='compose the R-BC config document and digest')
    write_cfg.add_argument('--image-mode', default='imagenet',
                           choices=['imagenet', 'train'])
    write_cfg.add_argument('--grid', type=int, default=7, choices=[7, 4])
    write_cfg.add_argument('--selection', default='fixed_endpoint',
                           choices=['fixed_endpoint', 'held_out'])
    write_cfg.add_argument('--microbatch', type=int, default=2)
    write_cfg.add_argument('--accumulate', type=int, default=8)
    write_cfg.add_argument('--bundle', default=str(BUNDLE_PATH),
                           help='bundle document to train on (the frozen G05 '
                                'bundle by default; an rbc-extended-data-bundle '
                                'for teacher-material training)')
    write_cfg.add_argument('--out', default=None)
    write_cfg.add_argument('--seeds', default='5101,5102')

    authorize = sub.add_parser('authorize',
                               help='mint the run authorization bound to the config '
                                    'digest; requires the user note (the plan does '
                                    'not authorize itself)')
    authorize.add_argument('--config', required=True)
    authorize.add_argument('--seed', required=True, type=int)
    authorize.add_argument('--cap-hours', required=True, type=float)
    authorize.add_argument('--user-note', required=True)
    authorize.add_argument('--run', default=None)

    train_parser = sub.add_parser('train')
    train_parser.add_argument('--config', required=True)
    train_parser.add_argument('--seed', required=True, type=int)
    train_parser.add_argument('--run', default=None)
    train_parser.add_argument('--limit', type=int, default=None,
                              help='stop after this many further updates on the '
                                   'fixed timeline (the 1000-update pilot prefix)')
    train_parser.add_argument('--device', default='cuda')
    train_parser.add_argument('--gpu-wait-minutes', type=float, default=10.0)
    args = parser.parse_args(argv)

    if args.command == 'write-config':
        config = build_config(image_mode=args.image_mode, grid=args.grid,
                              selection=args.selection, microbatch=args.microbatch,
                              accumulate=args.accumulate,
                              bundle_path=Path(args.bundle),
                              seeds=tuple(int(s) for s in args.seeds.split(',')))
        out = Path(args.out) if args.out else \
            CONFIG_DIR / f"rbc_{config['config_digest'][:12]}.json"
        write_json(out, config)
        print(json.dumps({'config': str(out),
                          'config_digest': config['config_digest'],
                          'image_mode': config['normalization']['image_mode'],
                          'grid': config['student']['grid'],
                          'selection': config['training']['selection'],
                          'effective_batch': config['training']['effective_batch'],
                          'bundle': config['bundle']['path']},
                         indent=2))
        return 0

    from research.skill_recovery import common
    config = read_json(args.config)
    config_digest = config['config_digest']
    if config_digest != config_digest_of(config):
        raise SystemExit('config digest mismatch: the config file was edited after '
                         'its digest was written')
    seed = int(args.seed)
    run = Path(args.run) if args.run else run_root_for(config_digest, seed)

    if args.command == 'authorize':
        auth = freeze_authorization(config_digest, cap_hours=args.cap_hours,
                                    user_note=args.user_note, run_root=run)
        print(json.dumps({'run': str(run), 'config_digest': config_digest,
                          'cap_hours': auth['cap_hours']}, indent=2))
        return 0

    if args.command == 'train':
        from research.deployment_efficiency import execution
        from research.deployment_efficiency.g05_train import admit_or_wait
        auth_path = run / 'authorization.json'
        if not auth_path.is_file():
            raise SystemExit(f'no authorization at {auth_path}; the run owner must '
                             'mint one bound to this config digest first (authorize '
                             'subcommand), which needs the user launch instruction')
        auth = common.read_json(auth_path)
        cap_s = execution.check_authorization(auth, action='train-rbc',
                                              protocol_digest=config_digest,
                                              run_root=run)
        from research.skill_recovery.common import assert_not_running
        assert_not_running(run)
        budget = execution.Budget(run, cap_s)
        admission = admit_or_wait(args.gpu_wait_minutes)
        write_json(run / 'GPU_ADMISSION.json', admission)

        def progress(row):
            print(f"rbc seed={seed} step={row['step']}/{row['timeline_updates']} "
                  f"loss={row['loss_normalized']:.6f} "
                  f"mm={row['executed_lane_mae_mm_batch']:.2f}", flush=True)

        result = train(config, config_digest, seed=seed, run_root=run,
                       budget=budget, device=args.device, limit=args.limit,
                       progress=progress)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    parser.print_help()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
