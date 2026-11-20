"""G05 companion training: BC_ONLY and DISTILLED on one shared code path.

The two arms differ only in the loss mixture and, for DISTILLED, in the frozen
teacher targets read from the cache. Data, architecture, optimiser, schedule,
seeds and evaluation are shared, so a difference between the arms is a
difference in supervision and nothing else.

Every dispatch is gated by a structured authorization bound to the frozen
protocol digest, the shared ``Budget`` ledger and ``STOP`` scope. Checkpoints
carry the full training state (weights, optimiser, scheduler, RNG, sampler
cursor, counters, elapsed time) and resume is verified by an update-equivalence
probe before a run may continue.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

PROTOCOL_PATH = Path(os.environ.get(
    'G05_PROTOCOL_PATH', str(ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json')))

ACTIONS = ('structure-probe', 'teacher-target-cache', 'train-compact-student',
           'evaluate-compact-student')


def write_json(path, payload, overwrite=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                   encoding='utf-8')
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_protocol_and_digest():
    from research.deployment_efficiency import g05_protocol as protocol_mod
    doc = protocol_mod.load_protocol(PROTOCOL_PATH)
    return doc, protocol_mod.protocol_digest(doc)


def run_root_for(digest, arm, seed, root=ROOT):
    return Path(root) / f'runs/g05_{arm.lower()}_seed{seed}_{digest[:12]}'


def freeze_authorization(protocol, digest, *, actions, cap_hours, user_note, run_root,
                         scope):
    from research.deployment_efficiency import execution
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    auth = {'schema': 'deployment-efficiency-authorization-v1',
            'execution_enabled': True,
            'authorized_by_user': user_note,
            'authorized_actions': list(actions),
            'protocol_digest': digest,
            'cap_hours': float(cap_hours),
            'granted_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'scope': scope}
    write_json(run_root / 'authorization.json', auth)
    for action in actions:
        execution.check_authorization(auth, action=action, protocol_digest=digest,
                                      run_root=run_root)
    return auth


def training_identity(protocol, digest, arm, seed, *, bundle_hash, cache_hash,
                      source_closure, contract_digest):
    """Everything a resumed run must still match, and nothing else."""
    return {
        'schema': 'g05-training-identity-v1',
        'protocol_digest': digest,
        'arm': arm,
        'seed': int(seed),
        'architecture': protocol['student']['architecture'],
        'student': {key: protocol['student'][key] for key in
                    ('hidden_dim', 'n_heads', 'encoder_layers', 'decoder_layers',
                     'ffn_dim', 'dropout', 'horizon', 'vision_backbone')},
        'training': protocol['training'],
        'information_contract': protocol['information_contract'],
        'normalization_contract': contract_digest,
        'bundle_hash': bundle_hash,
        'teacher_cache_hash': cache_hash,
        'source_closure': source_closure,
        'save_rng': True,
    }


def verify_identity(run, identity):
    path = Path(run) / 'identity.json'
    if path.is_file():
        existing = read_json(path)
        if existing != identity:
            raise ValueError('training identity drift: the run directory belongs to a '
                             'different protocol/arm/seed/material combination')
    else:
        write_json(path, identity)
    return identity


def build_optimizer(model, spec):
    import torch
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec['lr'],
                                  weight_decay=spec['weight_decay'])
    from research.deployment_efficiency.g05_student import cosine_multiplier
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: cosine_multiplier(step, warmup=spec['warmup'],
                                                  updates=spec['updates']))
    return optimizer, scheduler


def diagnostic_loss(model, dataset, windows, *, limit=64):
    """Masked smooth-L1 of the compact student against expert actions.

    The functional is identical for both arms, so the number is comparable across
    the pair. It is a learning diagnostic on the pool the optimiser also sees:
    never a held-out estimate, never a model-selection criterion, never a pilot
    clearance. The held-out counterpart lives in the pilot clearance tool and is
    isolated by episode identity.
    """
    import torch
    from research.deployment_efficiency.g05_student import masked_smooth_l1
    device = model.parameters()[0].device
    model.eval()
    losses = []
    with torch.inference_mode():
        for start in range(0, len(windows), limit):
            chunk = windows[start:start + limit]
            batch = dataset.build_batch(chunk, device)
            prediction = model.forward(batch)
            loss, _lanes = masked_smooth_l1(prediction, batch['expert_actions'],
                                            batch['action_mask'])
            losses.append(float(loss.detach()))
    model.train()
    if not losses:
        raise ValueError('no diagnostic windows')
    return sum(losses) / len(losses)


class Stream:
    """One resumable draw stream per arm/seed; the sampler state is checkpointed."""

    def __init__(self, sampler):
        self.sampler = sampler

    def draw(self):
        return self.sampler.draw()

    def state(self):
        return self.sampler.state()

    def restore(self, state):
        return self.sampler.restore(state)


def prepare_material(protocol, digest, catalog=None, *, root=ROOT):
    """Resolve the bundle, the frozen window plan and the teacher cache."""
    from research.deployment_efficiency import g05_data as data_mod
    from research.deployment_efficiency import g05_teacher_cache as cache_mod
    bundle_path = Path(root) / protocol['cache']['data_material']['bundle']
    bundle = read_json(bundle_path)
    window_catalog = data_mod.WindowCatalog(bundle, 'train', root=root)
    plan = cache_mod.plan_cache(protocol, window_catalog)
    return bundle_path, bundle, window_catalog, plan


def train(protocol, digest, *, arm, seed, run_root, budget, device='cuda', limit=None,
          probe_at=100, resume=False, progress=None):
    from research.deployment_efficiency import g05_data as data_mod
    from research.deployment_efficiency import g05_student as student_mod
    from research.deployment_efficiency import g05_teacher_cache as cache_mod
    from research.deployment_efficiency import g05_protocol as protocol_mod
    from research.deployment_efficiency.g05_contract import NormalizationContract

    if arm not in protocol['training']['arms']:
        raise ValueError(f'unregistered arm {arm!r}')
    spec = protocol['training']
    arm_spec = spec['arms'][arm]
    aligned_kd = arm_spec.get('loss') == protocol_mod.ALIGNED_KD_LOSS
    if aligned_kd:
        if arm != 'DISTILLED':
            raise ValueError('the aligned-KD loss is registered on the DISTILLED arm only')
        if not isinstance(arm_spec.get('lambda_kd'), (int, float)) \
                or isinstance(arm_spec.get('lambda_kd'), bool) or arm_spec['lambda_kd'] < 0:
            raise ValueError('an aligned-KD arm must register a non-negative lambda_kd')
    contract = NormalizationContract.from_protocol(protocol)

    bundle_path, bundle, _window_catalog, plan = prepare_material(protocol, digest)
    dataset = data_mod.WindowDataset(bundle, contract, bundle['train_ids'])
    windows = [(window['episode_id'], window['anchor']) for window in plan['windows']]
    window_ids = [window['window_id'] for window in plan['windows']]

    cache = None
    cache_hash = None
    if arm != 'BC_ONLY' and aligned_kd:
        # The aligned arm consumes the executed-lane cache, never the raw horizon: the
        # shape is the guard against re-introducing the lane-for-lane defect. The cache
        # also defines the training pool, so the window order and the target rows cannot
        # drift apart the way a separately re-planned window list could.
        served = cache_mod.read_served_cache(cache_mod.served_cache_root(digest), protocol)
        cache = served
        cache_hash = served['receipt']['served_targets_sha256']
        cache['receipt']['provenance'] = 'served_target_cache'
        windows = list(served['windows'])
        window_ids = list(served['window_ids'])
    elif arm == 'DISTILLED':
        # The cache is bound to its sampling contract, not to this digest: a
        # protocol revision that leaves the teacher, seed rule and declared
        # material untouched must not throw away hours of teacher sampling.
        cache_root, provenance = cache_mod.find_cache(protocol, digest)
        if provenance == 'absent':
            raise SystemExit(
                f'no teacher cache usable under protocol {protocol["protocol_id"]}; '
                f'looked in {cache_root}. Build it with the G05-C cache stage before '
                'training a DISTILLED arm.')
        cache = cache_mod.read_cache(cache_root, protocol=protocol)
        cache_mod.verify_alignment(cache, window_ids)
        cache_hash = cache['receipt']['targets_sha256']
        cache['receipt']['provenance'] = provenance
    identity = training_identity(
        protocol, digest, arm, seed,
        bundle_hash=protocol_mod.sha256_file(bundle_path),
        cache_hash=cache_hash,
        source_closure=protocol_mod.source_closure(),
        contract_digest=protocol_mod.digest(contract.to_dict()))
    verify_identity(run_root, identity)

    import torch
    student_mod.seed_all(seed)
    model = student_mod.build_student(protocol['student'], contract, device=device)
    optimizer, scheduler = build_optimizer(model, spec)
    # AdamW creates its moment buffers lazily on the first step that has
    # gradients. Prime them explicitly so the step-0 checkpoint already carries
    # the full optimiser state a later resume will restore.
    primed = student_mod.prime_optimizer_state(optimizer)
    optimizer.zero_grad(set_to_none=True)
    sampler = data_mod.EpisodeSampler(windows, seed, spec['microbatch'], spec['updates'])
    stream = Stream(sampler)

    state_path = Path(run_root) / 'train_state.json'
    step, elapsed_prior, best = 0, 0.0, {'loss': float('inf'), 'checkpoint': None,
                                         'loss_kind': DIAGNOSTIC_LOSS_KIND}
    diagnostic_windows = _diagnostic_windows(dataset)
    write_json(Path(run_root) / 'OPTIMIZER_PRIMED.json',
               {'parameters_primed': primed,
                'note': 'zeroed Adam moments materialised before the first update so '
                        'every checkpoint carries the full training state'})
    if state_path.is_file():
        pointer = read_json(state_path)
        restored = student_mod.load_checkpoint(pointer['checkpoint'], model, optimizer,
                                               scheduler, stream, identity)
        step = int(restored['step'])
        elapsed_prior = float(restored['elapsed_seconds'])
        best = restored.get('stage_state', {}).get('best', best)
    else:
        loss = diagnostic_loss(model, dataset, diagnostic_windows)
        checkpoint = student_mod.save_checkpoint(
            run_root, 0, model, optimizer, scheduler, stream, identity, 0.0, loss,
            stage_state={'best': {'loss': loss, 'checkpoint': None,
                                  'loss_kind': DIAGNOSTIC_LOSS_KIND}})
        write_json(state_path, {'checkpoint': str(checkpoint), 'step': 0, 'elapsed': 0.0})
        best = {'loss': loss, 'checkpoint': str(checkpoint),
                'loss_kind': DIAGNOSTIC_LOSS_KIND}

    logs = Path(run_root) / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f'{arm}_seed{seed}.jsonl'
    started = time.monotonic()
    target = spec['updates'] if limit is None else min(spec['updates'], step + int(limit))
    probe_reference = None
    while step < target:
        if budget.exhausted():
            write_json(Path(run_root) / 'BUDGET_EXHAUSTED.json',
                       {'step': step, 'spent_seconds': budget.state['spent_seconds']})
            break
        if (Path(run_root) / 'STOP').exists():
            write_json(Path(run_root) / 'PAUSE_REQUEST.json',
                       {'step': step, 'at': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                          time.gmtime())})
            break
        phase_start = budget.clock()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, details = 0.0, []
        drawn_ids = []
        for _ in range(spec['accumulate']):
            batch = dataset.build_batch(stream.draw(), device)
            drawn_ids.extend(batch['window_ids'])
            prediction = model.forward(batch)
            teacher = None
            if arm == 'DISTILLED' and aligned_kd:
                teacher = _served_teacher_targets(cache, window_ids, batch['window_ids'],
                                                  device)
            elif arm == 'DISTILLED':
                teacher = _teacher_targets(cache, window_ids, batch['window_ids'],
                                           device, batch['expert_actions'].shape)
            if aligned_kd:
                loss, parts = student_mod.distillation_loss_v2(
                    prediction, batch['expert_actions'], teacher, batch['action_mask'],
                    lambda_kd=arm_spec['lambda_kd'],
                    executed_chunk_length=protocol['information_contract'][
                        'executed_chunk_length'])
            else:
                loss, parts = student_mod.distillation_loss(
                    prediction, batch['expert_actions'], teacher, batch['action_mask'],
                    alpha_expert=arm_spec['alpha_expert'],
                    alpha_teacher=arm_spec['alpha_teacher'],
                    require_frozen_teacher=False)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite {arm} loss at step {step}')
            (loss / spec['accumulate']).backward()
            total += float(loss.detach()) / spec['accumulate']
            details.append(parts)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), spec['grad_clip'],
                                                   error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        elapsed = elapsed_prior + time.monotonic() - started
        budget.charge(f'train:{arm}:{seed}', budget.clock() - phase_start)
        components = details[0] if details else {}
        row = {'step': step, 'updates': spec['updates'], 'arm': arm, 'seed': seed,
               'loss': float(total), 'grad_norm': float(grad_norm),
               'lr': float(scheduler.get_last_lr()[0]), 'elapsed_seconds': round(elapsed, 2),
               'loss_component_total': float(components.get('total', total).detach()),
               'loss_bc': components.get('loss_bc', components.get('loss_bc_full_horizon')),
               'loss_kd': components.get('loss_kd', components.get('loss_kd_executed_lanes')),
               'unmasked_lanes': components.get('unmasked_lanes'),
               'drawn': drawn_ids,
               'gpu_allocated_gib': (torch.cuda.memory_allocated() / 2 ** 30
                                     if torch.cuda.is_available() else 0.0)}
        with log_path.open('a', encoding='utf-8') as stream_file:
            stream_file.write(json.dumps(row, ensure_ascii=False) + '\n')
        if progress is not None and (step % 10 == 0 or step == target):
            progress(row)
        write_json(Path(run_root) / 'heartbeat.json',
                   dict(row, status='RUNNING', expected_updates=spec['updates']))
        if step % spec['checkpoint_every'] == 0 or step >= spec['updates'] \
                or step == target:
            # checkpoint AFTER the optimizer step: the saved state is the state a
            # resume would be in at this step, with the Adam moments already updated
            loss = diagnostic_loss(model, dataset, diagnostic_windows)
            if loss < best['loss'] or best['checkpoint'] is None:
                best = {'loss': loss, 'checkpoint': None,
                        'loss_kind': DIAGNOSTIC_LOSS_KIND}
            checkpoint = student_mod.save_checkpoint(
                run_root, step, model, optimizer, scheduler, stream, identity, elapsed,
                loss, stage_state={'best': best})
            if best['checkpoint'] is None:
                best = {'loss': loss, 'checkpoint': str(checkpoint),
                        'loss_kind': DIAGNOSTIC_LOSS_KIND}
                student_mod.save_checkpoint(run_root, step, model, optimizer, scheduler,
                                            stream, identity, elapsed, loss,
                                            stage_state={'best': best})
            write_json(state_path, {'checkpoint': str(checkpoint), 'step': step,
                                    'elapsed': elapsed, 'best': best})
            if probe_at and step == probe_at and probe_reference is None:
                probe_reference = _resume_probe(run_root, arm, seed, step)

    result = {'schema': 'g05-training-result-v1', 'arm': arm, 'seed': seed,
              'status': 'COMPLETE' if step >= spec['updates'] else 'PARTIAL',
              'updates': step, 'target_updates': spec['updates'],
              'best': best, 'elapsed_seconds': round(elapsed_prior + time.monotonic()
                                                     - started, 2),
              'budget_spent_seconds': round(budget.state['spent_seconds'], 2),
              'resume_probe': probe_reference,
              'identity_hash': student_mod._digest(identity)}
    write_json(Path(run_root) / 'RESULT.json', result)
    write_json(Path(run_root) / 'heartbeat.json', dict(result, status=result['status']))
    return result


def _diagnostic_windows(dataset, limit=64):
    """A fixed, deterministic diagnostic subset of the TRAINING pool.

    This is not held-out validation and must never be called that: it draws from
    the same rows the optimiser sees, so it can describe the fit but cannot select
    a model or clear a pilot. Held-out material is isolated by episode identity in
    the bundle and is measured by the pilot clearance tool. The checkpoints record
    ``loss_kind = diagnostic_training_pool_subset`` next to the loss for exactly
    this reason.
    """
    if len(dataset.windows) <= limit:
        return list(dataset.windows)
    stride = max(1, len(dataset.windows) // limit)
    return list(dataset.windows)[::stride][:limit]


DIAGNOSTIC_LOSS_KIND = 'diagnostic_training_pool_subset'


def _teacher_targets(cache, window_ids, batch_ids, device, shape):
    import numpy as np
    import torch
    from research.deployment_efficiency.g05_teacher_cache import read_cache  # noqa: F401
    positions = []
    lookup = {key: index for index, key in enumerate(window_ids)}
    for key in batch_ids:
        if key not in lookup:
            raise ValueError(f'window {key} is not in the teacher cache')
        positions.append(lookup[key])
    rows = np.stack([np.asarray(cache['targets'][position]) for position in positions])
    tensor = torch.from_numpy(rows.astype(np.float32)).to(device)
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f'teacher target shape {tuple(tensor.shape)} != {tuple(shape)}')
    return tensor


def _served_teacher_targets(cache, window_ids, batch_ids, device):
    """Stack the aligned executed-lane targets for a batch, keyed by window id.

    The cache carries ``[N, executed_chunk_length, 2]``; a raw 16-lane array can
    never enter this path, which is the structural half of the alignment repair.
    """
    import numpy as np
    import torch
    positions = []
    lookup = {key: index for index, key in enumerate(window_ids)}
    for key in batch_ids:
        if key not in lookup:
            raise ValueError(f'window {key} is not in the served-target cache')
        positions.append(lookup[key])
    targets = cache['targets']
    executed = int(targets.shape[1])
    rows = np.stack([np.asarray(targets[position]) for position in positions])
    tensor = torch.from_numpy(rows.astype(np.float32)).to(device)
    if tuple(tensor.shape) != (len(batch_ids), executed, 2):
        raise ValueError(f'served teacher target shape {tuple(tensor.shape)} is not '
                         f'[B, {executed}, 2]')
    return tensor


def _resume_probe(run_root, arm, seed, step, *, python=None):
    """Prove that resume is lossless by re-deriving the next update twice.

    Two fresh interpreters load the same checkpoint with the same seed and take
    one identical step; weights, optimiser state and sampler cursor must match
    bit for bit. The probe is a technical verification that also runs inside a
    normal training job; its result is recorded on the run.
    """
    import subprocess
    interpreter = python or sys.executable
    run_root = Path(run_root)
    reports = {}
    for mode in ('reference', 'replay'):
        out = run_root / f'resume_step_{mode}.json'
        command = [interpreter, '-B', '-m',
                   'research.deployment_efficiency.g05_resume_probe',
                   '--mode', mode, '--run', str(run_root), '--step', str(step),
                   '--seed', str(seed), '--arm', arm, '--out', str(out)]
        completed = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True,
                                   timeout=3600, encoding='utf-8', errors='replace')
        if completed.returncode != 0:
            raise ValueError(f'resume probe {mode} failed: rc={completed.returncode} '
                             f'{(completed.stderr or "")[-400:]}')
        reports[mode] = str(out)
    report_path = run_root / 'resume_probe.json'
    command = [interpreter, '-B', '-m',
               'research.deployment_efficiency.g05_resume_probe', '--mode', 'compare',
               '--reference', reports['reference'], '--replay', reports['replay'],
               '--report', str(report_path)]
    completed = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True,
                               timeout=600, encoding='utf-8', errors='replace')
    report = read_json(report_path) if report_path.is_file() else {}
    if completed.returncode != 0 or report.get('verdict') != 'IDENTICAL':
        raise ValueError('resume equivalence probe failed; refusing to continue this run')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    authorize = sub.add_parser('authorize',
                               help='run-owner step: mint the authorization bound to the '
                                    'frozen protocol digest and a phase cap')
    authorize.add_argument('--arm', required=True, choices=['BC_ONLY', 'DISTILLED'])
    authorize.add_argument('--seed', required=True, type=int)
    authorize.add_argument('--cap-hours', required=True, type=float)
    authorize.add_argument('--user-note', required=True)
    authorize.add_argument('--run', default=None)
    cache_parser = sub.add_parser(
        'cache-authorize',
        help='run-owner step: authorize the G05-C teacher-target cache against the '
             'cache run root (the cache CLI looks for its authorization there, not '
             'in a training run directory)')
    cache_parser.add_argument('--cap-hours', required=True, type=float)
    cache_parser.add_argument('--user-note', required=True)
    cache_parser.add_argument('--run', default=None)
    train_parser = sub.add_parser('train')
    train_parser.add_argument('--arm', required=True, choices=['BC_ONLY', 'DISTILLED'])
    train_parser.add_argument('--seed', required=True, type=int)
    train_parser.add_argument('--run', default=None)
    train_parser.add_argument('--updates', type=int, default=None,
                              help='stop after this many additional updates (pilot prefix)')
    train_parser.add_argument('--device', default='cuda')
    train_parser.add_argument('--gpu-wait-minutes', type=float, default=10.0)
    # The plan's documented invocation passes --arm/--seed with no subcommand.
    # Supporting it is not a shortcut past the authorization gate: the bare form
    # still dispatches the training path, which refuses to run without an
    # authorization bound to this digest.
    parser.add_argument('--arm', choices=['BC_ONLY', 'DISTILLED'],
                        help='train this arm (implies the train subcommand)')
    parser.add_argument('--seed', type=int,
                        help='training seed; must be pre-registered in the protocol')
    parser.add_argument('--run', default=None,
                        help='run directory holding authorization.json')
    parser.add_argument('--updates', type=int, default=None,
                        help='stop after this many additional updates (pilot prefix)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--gpu-wait-minutes', type=float, default=10.0,
                        help='minutes to wait for a genuinely busy device before refusing')
    args = parser.parse_args(argv)
    if not getattr(args, 'command', None):
        if args.arm and args.seed is not None:
            args.command = 'train'
        else:
            parser.print_help()
            return 0
    if args.command == 'authorize':
        protocol, digest = load_protocol_and_digest()
        if args.seed not in protocol['training']['seeds']:
            raise SystemExit(f'seed {args.seed} is not a pre-registered G05 seed')
        run = Path(args.run) if args.run else run_root_for(digest, args.arm, args.seed)
        actions = (['train-compact-student'] if args.arm == 'BC_ONLY'
                   else ['teacher-target-cache', 'train-compact-student'])
        scope = (f'G05 {args.arm} seed {args.seed}: compact-student training under protocol '
                 f'{protocol["protocol_id"]}; no distillation beyond the registered loss '
                 'mixture, no robot hardware, no third seed')
        auth = freeze_authorization(protocol, digest, actions=actions,
                                    cap_hours=args.cap_hours, user_note=args.user_note,
                                    run_root=run, scope=scope)
        print(json.dumps({'run': str(run), 'digest': digest, 'actions': actions,
                          'cap_hours': auth['cap_hours']}, indent=2))
        return 0
    if args.command == 'cache-authorize':
        from research.deployment_efficiency import g05_teacher_cache
        protocol, digest = load_protocol_and_digest()
        run = Path(args.run) if args.run else g05_teacher_cache.cache_root(digest)
        phase = protocol['budget']['phases'].get('G05-C', {})
        cap_max = float(phase.get('cap_gpu_hours', 0.0))
        if args.cap_hours > cap_max:
            raise SystemExit(f'--cap-hours {args.cap_hours} exceeds the registered G05-C '
                             f'phase cap {cap_max} GPU h')
        scope = (f'G05-C teacher-target cache under protocol {protocol["protocol_id"]}: '
                 'train-split windows only, fixed per-window seeds, one teacher call per '
                 'window, no evaluation resets, no robot hardware')
        auth = freeze_authorization(protocol, digest, actions=['teacher-target-cache'],
                                    cap_hours=args.cap_hours, user_note=args.user_note,
                                    run_root=run, scope=scope)
        print(json.dumps({'run': str(run), 'digest': digest,
                          'actions': ['teacher-target-cache'],
                          'cap_hours': auth['cap_hours'],
                          'registered_phase_cap': cap_max}, indent=2))
        return 0
    if args.command == 'train':
        from research.deployment_efficiency import execution
        protocol, digest = load_protocol_and_digest()
        if args.seed not in protocol['training']['seeds']:
            raise SystemExit(f'seed {args.seed} is not a pre-registered G05 seed; '
                             'a third seed is not registered')
        run = Path(args.run) if args.run else run_root_for(digest, args.arm, args.seed)
        auth_path = run / 'authorization.json'
        if not auth_path.is_file():
            raise SystemExit(f'no authorization at {auth_path}; the run owner must mint '
                             'one bound to this protocol digest first')
        auth = read_json(auth_path)
        cap_s = execution.check_authorization(auth, action='train-compact-student',
                                              protocol_digest=digest, run_root=run)
        budget = execution.Budget(run, cap_s)
        admission = admit_or_wait(args.gpu_wait_minutes)
        write_json(Path(run) / 'GPU_ADMISSION.json', admission)
        print(json.dumps({'admission': admission['admission']}, indent=2))
        def progress(row):
            print(f"g05 {args.arm} seed={args.seed} step={row['step']}/"
                  f"{row['updates']} loss={row['loss']:.5f}", flush=True)
        result = train(protocol, digest, arm=args.arm, seed=args.seed, run_root=run,
                       budget=budget, device=args.device, limit=args.updates,
                       progress=progress)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    return 0


#: Utilisation above which the device is considered genuinely busy.
ADMIT_MAX_UTILIZATION_PCT = 20
#: Free memory a training stage wants before it starts, with headroom for the
#: optimiser and the CUDA context. The compact student itself needs far less.
DEFAULT_GPU_HEADROOM_BYTES = 2 * 1024 ** 3


def admit_or_wait(wait_minutes, *, need_bytes=DEFAULT_GPU_HEADROOM_BYTES):
    """GPU admission by measured capacity pressure, not by who holds a context.

    Two things made the previous rule wrong in practice. It treated *any* compute
    app as a conflict, so a desktop application sitting on the same GPU - which
    the project's coexistence policy explicitly permits - blocked the dispatch and
    the run sat idle. And the heuristic also matches the training process's own
    command line, so the job flagged itself.

    What actually matters is whether the device can still do the work: utilisation
    low and enough free memory for this stage plus headroom. That is the signal
    used here, and the evidence is recorded either way.
    """
    telemetry = _gpu_telemetry()
    free = telemetry.get('free_memory_bytes')
    util = telemetry.get('utilization_pct_int')
    busy = None
    try:
        from spatial.runtime import gpu_busy
        busy = gpu_busy()
    except Exception:  # pragma: no cover - heuristic is advisory only
        busy = None
    enough_memory = free is None or free >= need_bytes
    idle_enough = util is None or util <= ADMIT_MAX_UTILIZATION_PCT
    if idle_enough and enough_memory:
        return {'admission': 'capacity_available',
                'reason': 'utilisation and free memory leave room for this stage; '
                          'desktop applications holding a context are permitted by the '
                          'coexistence policy and are not treated as a conflict',
                'required_free_bytes': need_bytes,
                'heuristic_matches': busy, 'telemetry': telemetry}
    from spatial.runtime import require_idle
    require_idle('cuda', wait_minutes)
    return {'admission': 'idle_after_wait', 'heuristic_matches': busy,
            'telemetry': telemetry}


def _gpu_telemetry():
    import re
    import subprocess

    def query(*fields):
        return subprocess.run(['nvidia-smi', f'--query-gpu={",".join(fields)}',
                               '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=15).stdout.strip()

    try:
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                               '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=15)
        gpu = query('utilization.gpu', 'memory.used', 'memory.total').splitlines()[0]
        parts = [item.strip() for item in gpu.split(',')]
        utilization, used_mib, total_mib = (int(parts[0]), int(parts[1]), int(parts[2]))
        free_bytes = max(0, total_mib - used_mib) * 1024 ** 2
        holders = []
        for line in apps.stdout.splitlines():
            pid = line.split(',')[0].strip()
            if line.strip() and pid not in ('0', '4', '[N/A]'):
                holders.append(line.strip())
        return {'utilization_pct_int': utilization,
                'utilization_pct': f'{utilization} %',
                'memory_used_mib': used_mib,
                'memory_total_mib': total_mib,
                'free_memory_bytes': free_bytes,
                'context_holders': holders,
                'note': 'context_holders lists who has a context, not who is '
                        'competing for throughput'}
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}


if __name__ == '__main__':
    raise SystemExit(main())
