"""Bounded fine-tune of a learnable endgame residual on top of one frozen ACT student checkpoint.

Existing `learning.train` refuses to resume under a changed identity (it re-checks the manifest identity, the
checkpoint identity and the whole TrainSpec), so it can losslessly continue one recipe but cannot fine-tune a
foreign checkpoint. This stage builds its own loop from the same primitives instead of forking them:
checksum-verified `load_checkpoint`, the same `ChunkDataset` view and sampler contract, the same budget
contract/session, the same run lock, preflight, stop marker and telemetry. The frozen student is never touched:
its parameters are `requires_grad_(False)` and only the residual head is optimised.

Committed scope, checked rather than promised: development_only (<=1000 updates, <=600 s, run root under
`.runtime/training`), the base checkpoint's own dataset / chunk / execution-step / task-reference / control-memory
lineage, uniform sampling, zero teacher or expert-truth queries, and a single final commit. Resume replays
deterministically from update zero against the accumulated budget; it does not claim mid-update lossless recovery.
"""
import time

from dataclasses import replace

import numpy as np

from .budget import BudgetSession, budget_contract, recover_budget_state, validate_budget_contract
from .dataset import ChunkDataset, verify_dataset
from .learning import TrainSpec, load_checkpoint, model, runtime_identity, seed_all
from .runtime import Blocked, RunLock, preflight, require_dedicated_gpu, stop_path
from .specs import TaskSpec
from .storage import ROOT, archive_sources, digest, file_hash, identity, inside, read_json, write_json
from .telemetry import durable_elapsed, progress
from .attempt_capture import INITIAL_TARGET
from .terminal_residual import (FEATURE_NAMES, PERMITTED_FEATURES, CommandMemory, audit_features, build_head,
                                features, load_head, save_head, supervise, validate, workspace_bounds)

RESIDUAL_SCHEMA = 'cubeplace-terminal-residual-training-v1'
#: Architecture and data lineage the head inherits from the base checkpoint. Device is deliberately excluded:
#: a CPU development probe and a CUDA launch are both legitimate for the same weights, and the stage device is
#: recorded in the identity, because the frozen student's forward can differ by ~1e-6 across them.
LINEAGE_FIELDS = ('chunk_size', 'action_steps', 'dim_model', 'encoder_layers', 'task_reference', 'control_memory',
                  'sampling_mode')


def _base_lineage(base_spec, spec):
    """The residual stage must describe the student it attaches to, so a mismatched recipe cannot be launched."""
    mismatched = {name: (getattr(base_spec, name), getattr(spec, name)) for name in LINEAGE_FIELDS
                  if getattr(base_spec, name) != getattr(spec, name)}
    if mismatched:
        raise ValueError(f'Residual stage spec does not match the base checkpoint lineage: {mismatched}')
    if base_spec.task_reference != 'goal_position_v1':
        raise ValueError('Residual stage requires the known-goal task reference the helper used')
    if base_spec.sampling_mode != 'uniform':
        raise ValueError('Residual stage requires uniform sampling on the base checkpoint')


def _replan_frames(indices, action_steps):
    """Deployment queue semantics offline: frame t is served by the chunk queried at t - (t % action_steps)."""
    return [(episode, max(0, frame - frame % action_steps)) for episode, frame in indices]


def build_update(device, data, indices, *, policy, base, residual, fk, memory_cache, max_delta, floor_z,
                 action_steps):
    """Return (feature matrix, target delta) for one update, reading only the permitted deploy-time channels.

    The executed command for frame t is lane `t - replan(t)` of the chunk queried at `replan(t)`, so the chunk is
    taken through `predict_action_chunk` rather than `select_action`: the latter maintains one shared queue across
    calls, which would hand every batched row the same lane and silently corrupt the emulation.
    """
    import torch
    replan = _replan_frames(indices, action_steps)
    mean = np.asarray(base['stats']['action']['mean'], dtype=np.float64)
    std = np.asarray(base['stats']['action']['std'], dtype=np.float64)
    rows, targets = [], []
    for (episode, frame), (replan_episode, replan_frame) in zip(indices, replan):
        lane = frame - replan_frame
        with torch.no_grad():
            chunk = policy.predict_action_chunk(data.batch([(replan_episode, replan_frame)], device))[0]
        command = np.clip(chunk[:action_steps][lane].cpu().numpy() * std + mean, -1, 1)
        if episode not in memory_cache:
            memory_cache[episode] = CommandMemory.from_stream(np.asarray(data.arrays[episode]['action'], dtype=float),
                                                              start_target=INITIAL_TARGET,
                                                              max_delta=max_delta,
                                                              closed_min_steps=residual['closed_min_steps'],
                                                              commanded_lift_m=residual['commanded_lift_m'])
        targets_before, carry_before = memory_cache[episode]
        joint = np.asarray(data.arrays[episode]['observation.state'][frame], dtype=np.float64)
        goal = np.asarray(data.task_reference_values[episode][:2], dtype=np.float64)
        ee = fk.site_xyz(joint)
        target_before = targets_before[frame]
        suggested, _ = supervise(goal_xy=goal, ee_xyz=ee, target_xyz=target_before, command=command,
                                 max_delta=max_delta, floor_z=floor_z, config=residual)
        rows.append(features(joint_fk_xyz=ee, goal_xy=goal, target_xyz=target_before, command=command,
                             queue_offset=lane, carry_seen=carry_before[frame], floor_z=floor_z))
        delta = np.clip(suggested[:3] - command[:3], -residual['delta_max'], residual['delta_max'])
        targets.append(delta)
    return (torch.as_tensor(np.asarray(rows), dtype=torch.float32, device=device),
            torch.as_tensor(np.asarray(targets), dtype=torch.float32, device=device))


def train_residual(run, base_checkpoint, *, spec, residual, resume=False, _clock=None):
    """Train the residual head against one frozen student checkpoint under one frozen identity."""
    import torch
    frozen_started = time.monotonic()
    run, base_checkpoint = inside(run), inside(base_checkpoint)
    if spec.purpose != 'development_only':
        raise ValueError('P2 residual stage is development_only')
    if not 1 <= spec.updates <= 1000 or not 1 <= spec.max_seconds <= 600:
        raise ValueError('Residual stage exceeds the development budget')
    if ROOT / '.runtime/training' not in run.parents:
        raise ValueError('Residual training run outside the development profile root')
    residual = validate(residual)
    audit_features(FEATURE_NAMES)
    base = load_checkpoint(base_checkpoint)
    base_spec = TrainSpec(**base['train_spec'])
    _base_lineage(base_spec, spec)
    dataset = inside(base['dataset'])
    bundle = verify_dataset(dataset, partitions=('train', 'validation'))
    task = TaskSpec(**base['task_spec'])
    if file_hash(ROOT / 'src/manipulation_lab/env.py') != bundle['task_contract']['environment']:
        raise ValueError('Environment differs from the training-data contract')
    low, _high = workspace_bounds()
    floor_z = float(low[2])
    gpu = require_dedicated_gpu(spec.device)
    ident = {'schema': RESIDUAL_SCHEMA, 'training': {name: getattr(spec, name) for name in spec.__dataclass_fields__},
             'residual': residual, 'base_checkpoint': str(base_checkpoint), 'gpu': gpu,
             'base_checkpoint_sha256': file_hash(base_checkpoint / 'state.pt'),
             'base_checkpoint_receipt_sha256': file_hash(base_checkpoint / 'checkpoint.json'),
             'base_training_identity': base['identity'], 'base_train_step': base['step'],
             'dataset': str(dataset), 'dataset_sha256': file_hash(dataset / 'bundle.json'),
             'environment_sha256': bundle['task_contract']['environment'], 'task_spec': task.to_dict(),
             'workspace_floor_z': floor_z, 'code': identity(task, True), 'runtime': runtime_identity(),
             'permitted_features': list(PERMITTED_FEATURES), 'feature_names': list(FEATURE_NAMES),
             'privileged_inputs_read': 'none', 'teacher_action_queries': 0, 'new_expert_data': 0,
             'offline_state_confound': 'Expert-state visitation with an emulated exec4 queue, not student visitation',
             'checkpointing': 'single final commit; resume replays deterministically from update zero'}
    key = digest(ident)
    contract = budget_contract(spec)
    if resume:
        saved = read_json(run / 'manifest.json')
        if saved['identity'] != ident or saved.get('budget_contract') != contract:
            raise ValueError('Residual training identity or budget contract drift')
        if file_hash(run / 'source.zip') != saved['source_archive_sha256']:
            raise ValueError('Residual source archive changed')
        if (run / 'TRAINING_REPORT.json').exists():
            completed = read_json(run / 'TRAINING_REPORT.json')
            if completed.get('complete'):
                load_head(inside(completed['head']), expected_base_sha256=ident['base_checkpoint_sha256'], torch=torch)
                return completed
    with RunLock(run):
        prior_active = 0.0
        if resume:
            ledger = read_json(run / 'BUDGET_LEDGER.json')
            validate_budget_contract(ledger['contract'], contract)
            prior_active = recover_budget_state(ledger, contract,
                                               durable_active_seconds=durable_elapsed(run))['prior_active_seconds']
            if stop_path(run).exists():
                stop_path(run).unlink()
        else:
            preflight(render=spec.device == 'cuda', scope=spec.resource_scope, run=run)
            run.mkdir(parents=True, exist_ok=False)
            write_json(run / 'manifest.json', {'identity': ident, 'identity_hash': key, 'budget_contract': contract,
                                               'source_archive_sha256': archive_sources(run, ident['code'])})
        session = BudgetSession(contract, prior_active_seconds=prior_active, run_started_at_epoch=(_clock or time.time)())
        # The identity freeze (source hashing, checkpoint verification, dataset validation) happens before the run
        # exists, so it is charged into the session here instead of silently escaping the 600 s cap.
        session.raise_elapsed_floor(prior_active + (time.monotonic() - frozen_started), stage='identity_freeze')
        data = ChunkDataset(dataset, 'train', base_spec.chunk_size, bundle=bundle,
                            task_reference=base_spec.task_reference, control_memory=base_spec.control_memory)
        sampler_seed = spec.sampler_seed if spec.sampler_seed is not None else spec.seed + 1
        sampler = {**data.sampling_contract(mode='uniform', movement_threshold=base_spec.movement_threshold,
                                            movement_window=base_spec.movement_window,
                                            motion_branch_probability=base_spec.motion_branch_probability),
                   'sampler_seed': sampler_seed}
        seed_all(spec.seed)
        # The head stage runs on its own recorded device; the base weights are device-agnostic once loaded.
        policy = model(replace(base_spec, device=spec.device), task.image_size)
        policy.load_state_dict(base['model'])
        policy.eval()
        for parameter in policy.parameters():
            parameter.requires_grad_(False)
        from .ee_fk import EeSiteFK
        fk = EeSiteFK(task)
        head = build_head(residual, torch).to(spec.device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=spec.learning_rate)
        # A CPU probe cannot reach this failure mode, so the disagreement is asserted instead of trusted:
        # a head left on CPU against a CUDA batch fails on the first update of a real launch.
        if {parameter.device.type for parameter in head.parameters()} != {torch.device(spec.device).type}:
            raise Blocked(f'Residual head device does not match the registered batch device {spec.device}')
        rng = np.random.default_rng(sampler_seed)
        memory_cache = {}
        progress(run, 'train_residual', 'LOADING', 0, spec.updates, elapsed=session.elapsed(), budget=spec.max_seconds)
        losses, status = [], 'RUNNING'
        try:
            for update in range(spec.updates):
                if stop_path(run).exists():
                    status = 'PAUSED'
                    break
                if not session.can_start_update():
                    status = 'BUDGET_EXHAUSTED'
                    break
                indices = data.sample(rng, spec.batch_size, sampling_contract=sampler)
                with session.measure('residual_update'):
                    x, y = build_update(spec.device, data, indices, policy=policy, base=base, residual=residual,
                                        fk=fk, memory_cache=memory_cache, max_delta=task.max_delta,
                                        floor_z=floor_z, action_steps=base_spec.action_steps)
                    optimizer.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.l1_loss(head(x), y)
                    loss.backward()
                    optimizer.step()
                losses.append(float(loss.detach().cpu()))
                if update % 25 == 0 or update + 1 == spec.updates:
                    progress(run, 'train_residual', status, update + 1, spec.updates, elapsed=session.elapsed(),
                             budget=spec.max_seconds, loss=round(losses[-1], 6))
                write_json(run / 'BUDGET_LEDGER.json', {'contract': contract, **session.snapshot(status=status)}, replace=True)
        except Exception as exc:
            write_json(run / 'FAILURE.json', {'type': type(exc).__name__, 'message': str(exc)}, replace=True)
            progress(run, 'train_residual', 'FAILED', len(losses), spec.updates, elapsed=session.elapsed(),
                     budget=spec.max_seconds, error=str(exc))
            raise
        complete = status == 'RUNNING' and len(losses) == spec.updates
        head_dir = run / 'checkpoints' / f"step_{len(losses):06d}"
        receipt = None
        if complete:
            receipt = save_head(head_dir, head=head, spec=residual,
                                base_checkpoint_sha256=ident['base_checkpoint_sha256'],
                                training_identity=key, step=len(losses), torch=torch)
        report = {'schema': RESIDUAL_SCHEMA, 'complete': complete, 'status': 'COMPLETE' if complete else status,
                  'identity_hash': key, 'updates_run': len(losses), 'updates_requested': spec.updates,
                  'loss_first_10': round(float(np.mean(losses[:10])), 8) if losses else None,
                  'loss_last_10': round(float(np.mean(losses[-10:])), 8) if len(losses) >= 10 else None,
                  'head': str(head_dir) if receipt else None, 'head_receipt': receipt,
                  'elapsed_seconds': round(session.elapsed(), 3), 'budget_contract': contract,
                  'stage_seconds': session.snapshot(status=status).get('stage_seconds'),
                  'base_checkpoint_sha256': ident['base_checkpoint_sha256'],
                  'workspace_floor_z': floor_z, 'teacher_action_queries': 0, 'new_expert_data': 0,
                  'claim': 'Trained head only. Lower loss is not a student capability claim; capability is decided '
                           'by the unassisted closed-loop evaluation registered in the P2 plan.'}
        write_json(run / 'TRAINING_REPORT.json', report, replace=True)
        write_json(run / 'BUDGET_LEDGER.json', {'contract': contract, **session.snapshot(status=report['status'])}, replace=True)
        return report
