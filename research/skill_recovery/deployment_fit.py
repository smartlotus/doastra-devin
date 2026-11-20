"""Deployment-fit diagnosis (2026-10-07 plan §5.A, the cycle's first task).

One question, answered with the weights that already exist and NO retraining:

    is the current model's capability masked by a gap between the training
    condition and the deployment condition?

For each model registered on the command line (the frozen old BC and the
R-BC ``step5000`` checkpoint by default) and for the SAME fixed window sets
(256 train windows + up to 256 episode-isolated validation windows, chosen by
even-stratified coverage over the full legal pool BEFORE any model output and
written into the output document first), three branches are measured:

1. ``deploy_eval``     - full ``model.eval()``, service batch 1;
2. ``bn_batch``        - dropout held off, ONLY BatchNorm switched to batch
                         statistics, windows grouped like the training
                         microbatches;
3. ``bn_recalibrated`` - BN running stats reset and re-estimated from train
                         frames only, then deployment eval again.

Branch isolation: the full model ``state_dict`` is snapshotted once after
loading and restored before every branch, so a batch-statistic forward cannot
poison the next branch through its running buffers. Forward pre-hooks on
every ``BatchNorm2d`` record the statistic source of every forward; the hook
counts are written to the output and a branch whose hooks disagree with its
registered mode aborts the run instead of publishing a number (the F01
defect - a BN comparison silently reset to eval - must not happen again).

Metrics per model/split/branch: the plan's unified physical action errors
(``mae_coord_mm`` / ``l1_action_mm`` / ``l2_action_mm``, p50/p95, per-lane),
aggregated per episode and per progress bucket. The legacy
``executed_lane_mean_abs_error_mm`` scalar is the per-lane L1 quantity; that
historical name stays attached to its own field.

Train-serve consistency: for a fixed subset of windows the same raw
observation goes through the dataset batch path AND the server chunk path;
the comparison is the final PHYSICAL action (executed six lanes), not the
input arithmetic (plan §5.A).

Resumability: every (model, split, branch) measurement and every consistency
pair is a unit with its own receipt under ``run/units/``; re-entering the run
skips exactly the units whose receipts exist and parse, and honours STOP
between units. Requires a user authorization (``--cap-hours`` /
``--user-note``) bound to the R-BC config digest when an R-BC model
participates.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

ACTION = 'deployment-fit'
DEFAULT_RBC_RUN = ROOT / 'runs/rbc_spatial_seed5101_dc1b878fffb6'
PROGRESS_BUCKETS = ('early', 'mid', 'late')

STATE_NAMES = ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')


def write_json(path, payload):
    from research.skill_recovery.common import write_json as write
    write(path, payload)


def read_json(path):
    from research.skill_recovery.common import read_json as read
    return read(path)


# ------------------------------------------------------------ model adapters

def named_model_modules(model):
    """Support both nn.Module and the historical CompactACT2F wrapper."""
    if hasattr(model, 'named_modules'):
        yield from model.named_modules()
    else:
        seen = set()
        for block in model.MODULES:
            for name, module in getattr(model, block).named_modules():
                if id(module) not in seen:
                    seen.add(id(module))
                    yield f'{block}.{name}', module


def _set_bn_only(model, training):
    """Switch ONLY the BatchNorm statistic source; dropout keeps its mode."""
    import torch
    for _name, module in named_model_modules(model):
        if isinstance(module, torch.nn.BatchNorm2d):
            module.train(training)


class BNModeHooks:
    """Forward pre-hooks recording every BatchNorm2d's training flag.

    A branch whose hooks disagree with its registered mode aborts the run
    instead of publishing a number - the F01 defect (a BN comparison silently
    reset to eval by the measuring function itself) must not happen again.

    The hooks also record the batch size each BN module actually receives. That
    is what answers plan 5.A's "report the per-camera statistic source before
    assuming mixed-camera calibration is valid": if a module's input batch is
    windows x cameras, the two camera streams share one statistic.
    """

    def __init__(self, model):
        import torch
        self.records = []
        self.total = 0
        self._handles = []
        for name, module in named_model_modules(model):
            if isinstance(module, torch.nn.BatchNorm2d):
                self._handles.append(module.register_forward_pre_hook(
                    self._make_hook(name, module)))

    def _make_hook(self, name, module):
        def hook(_module, args):
            self.records.append((name, bool(module.training),
                                 _input_batch_size(args)))
        return hook

    def take(self):
        batch = self.records
        self.records = []
        self.total += len(batch)
        return {'bn_eval_observations': sum(1 for _n, training, _b in batch
                                            if not training),
                'bn_batch_observations': sum(1 for _n, training, _b in batch
                                             if training),
                'observations': len(batch),
                'per_module': summarize_bn_forwards(batch)}

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []


def _input_batch_size(args):
    """Leading dimension of the hooked module's first tensor argument."""
    for argument in args or ():
        shape = getattr(argument, 'shape', None)
        if shape:
            return int(shape[0])
    return None


def summarize_bn_forwards(records):
    per_module = {}
    for name, _training, batch_size in records:
        entry = per_module.setdefault(name, {'forwards': 0,
                                             'max_input_batch': 0})
        entry['forwards'] += 1
        if batch_size is not None:
            entry['max_input_batch'] = max(entry['max_input_batch'],
                                          int(batch_size))
    return per_module


def camera_statistic_source(*, cameras, windows_per_forward, per_module):
    """Measure whether BN statistics pool the two camera streams together.

    Plan 5.A forbids assuming mixed-camera calibration is valid, so this
    reports the observed input batch per BN module against the number of windows
    fed: a module whose batch holds windows x cameras mixes the streams, one
    that holds only windows sees a single stream per forward.
    """
    cameras = sorted(cameras or ())
    if not per_module or not windows_per_forward:
        return {'status': 'not_observed',
                'cameras_fed': cameras,
                'note': 'no BatchNorm2d forward was recorded, so the statistic '
                        'source is unknown rather than validated'}
    combined = windows_per_forward * max(1, len(cameras))
    mixed = [name for name, entry in per_module.items()
             if entry['max_input_batch'] >= combined]
    single = [name for name, entry in per_module.items()
              if entry['max_input_batch'] == windows_per_forward]
    if len(cameras) < 2:
        conclusion = 'single_camera_stream'
    elif mixed and not single:
        conclusion = 'mixed_camera_statistics'
    elif single and not mixed:
        conclusion = 'camera_isolated_statistics'
    else:
        conclusion = 'mixed_and_isolated_modules_present'
    return {
        'status': 'measured',
        'cameras_fed': cameras,
        'windows_per_forward': int(windows_per_forward),
        'combined_batch_expected_if_mixed': int(combined),
        'modules_observed': len(per_module),
        'mixed_stream_modules': sorted(mixed),
        'single_stream_modules': sorted(single),
        'conclusion': conclusion,
        'meaning': ('mixed_camera_statistics means one running statistic is '
                    'estimated over both camera streams together, so a '
                    'recalibration result cannot be read as per-camera; the '
                    'plan forbids assuming this either way'),
    }


def build_adapter(name, kind, *, device, checkpoint, config=None):
    import torch
    from research.skill_recovery import rollout as rollout_mod
    if kind == 'old_bc':
        server = rollout_mod.OldBCServer(checkpoint, device=device)
        inner = server.server
        model = inner.model
        contract = inner.contract
        normalization_doc = {
            'source': 'teacher serving contract (NormalizationContract); the '
                      'statistics the deployed old-BC server actually applies',
            'images': contract.stats['images'],
        }

        def batch_forward(raw_batch):
            images = {camera: contract.normalize_images(camera, tensor.to(device))
                      for camera, tensor in raw_batch['images'].items()}
            batch = {'images': images,
                     'state': contract.normalize_state(
                         raw_batch['states_raw'][:, 1].to(device))}
            with torch.inference_mode():
                prediction = model.forward(batch)
            return prediction.detach().cpu().numpy()
    elif kind == 'rbc':
        if config is None:
            raise SystemExit('the R-BC adapter needs its config_used.json document')
        server = rollout_mod.RBCServer(config, checkpoint, device=device)
        model = server.model
        normalization = server.normalization
        normalization_doc = {
            'source': 'the run config_used.json normalization block',
            'image_mode': normalization.image_mode,
            'images': normalization.image_stats,
            'state_input': 'states_raw (unnormalized two-frame joint states)',
        }

        def batch_forward(raw_batch):
            from research.skill_recovery.train import build_batch_normalized
            images = {camera: normalization.normalize_images(camera, tensor)
                      for camera, tensor in raw_batch['images'].items()}
            batch = {'images': images,
                     'states_raw': raw_batch['states_raw']}
            with torch.inference_mode():
                prediction = model.forward(batch)
            return normalization.unnormalize_action(prediction).detach().cpu().numpy()
    else:
        raise SystemExit(f'unknown adapter kind {kind!r}')

    adapter = {'name': name, 'kind': kind, 'server': server, 'model': model,
               'checkpoint': str(checkpoint),
               'image_stats': normalization_doc,
               'batch_forward': batch_forward}
    return adapter


def window_observation(dataset, episode_id, anchor):
    """The raw two-frame observation dicts one window hands a server."""
    material = dataset.window_arrays(episode_id, anchor)
    states = material['states']  # (2, 5) [prev, now]
    frames = []
    for position in (0, 1):
        frames.append({
            'cam_top': material['images']['cam_top'][position],
            'cam_side': material['images']['cam_side'][position],
            'Rotation': float(states[position][0]),
            'Pitch': float(states[position][1]),
            'Elbow': float(states[position][2]),
            'Wrist_Pitch': float(states[position][3]),
            'Wrist_Roll': float(states[position][4])})
    return frames


# ------------------------------------------------------------------ windows

def fixed_diagnosis_windows(bundle, *, train_limit=256, validation_limit=256):
    """The fixed window sets, chosen BEFORE any model output.

    Train windows cover the full legal training pool (including the anchor-0
    first-frame repeat window the recipe trains on); validation windows come
    from the episode-isolated validation IDs only. Selection is even-strided
    over the pools - NOT the first N windows in file order (plan §5.A).
    """
    from research.skill_recovery.probe import stratified_windows
    train_pool = common_window_pool(bundle, bundle['train_ids'],
                                    include_first_frame_repeat=True)
    validation_pool = common_window_pool(bundle, bundle['validation_ids'],
                                         include_first_frame_repeat=False)
    return {
        'train': stratified_windows(train_pool, train_limit),
        'validation': stratified_windows(validation_pool, validation_limit),
        'pools': {'train': len(train_pool), 'validation': len(validation_pool)},
    }


def common_window_pool(bundle, ids, *, include_first_frame_repeat):
    from research.skill_recovery.common import window_pool
    return window_pool(bundle, ids,
                       include_first_frame_repeat=include_first_frame_repeat)


def progress_bucket(anchor, frames):
    fraction = anchor / max(1, frames - 1)
    if fraction < 1 / 3:
        return 'early'
    if fraction < 2 / 3:
        return 'mid'
    return 'late'


# ---------------------------------------------------------------- measurement

def _unit_path(run, unit_id):
    return Path(run) / 'units' / f'{unit_id}.json'


def _unit_done(run, unit_id):
    path = _unit_path(run, unit_id)
    if not path.is_file():
        return None
    try:
        return read_json(path)
    except (ValueError, OSError):
        return None


def measure_branch(adapter, dataset, windows, meta_rows, *, branch, device,
                   run, budget, bn_batch_windows=2, serving_batch=1,
                   calibration_batches=32):
    """One (model, split, branch) measurement unit; resumable by receipt."""
    import torch
    from research.skill_recovery.common import action_error_metrics
    unit = f"{adapter['name']}.{meta_rows['split']}.{branch}"
    done = _unit_done(run, unit)
    if done is not None:
        return done

    model = adapter['model']
    snapshot = meta_rows['snapshot']
    model.load_state_dict(snapshot)          # every branch starts identical
    model.eval()
    statistic_source = None
    if branch == 'bn_batch':
        _set_bn_only(model, True)
    elif branch == 'bn_recalibrated':
        # re-estimate running statistics from TRAIN frames only, with dropout
        # off (the whole model stays in eval except the BN modules)
        _set_bn_only(model, True)
        for _name, module in named_model_modules(model):
            if isinstance(module, torch.nn.BatchNorm2d):
                module.reset_running_stats()
                module.momentum = None
        calibration_hooks = BNModeHooks(model)
        observed_cameras, windows_per_forward = set(), 0
        with torch.no_grad():
            for index in range(calibration_batches):
                take = meta_rows['calibration_windows'][
                    (index * 8) % max(1, len(meta_rows['calibration_windows']) - 8):
                    (index * 8) % max(1, len(meta_rows['calibration_windows']) - 8) + 8]
                raw_batch = meta_rows['calibration_dataset'].build_batch(take, device)
                observed_cameras.update((raw_batch.get('images') or {}).keys())
                windows_per_forward = max(windows_per_forward, len(take))
                adapter['batch_forward'](raw_batch)
        # plan 5.A: report where the recalibrated statistics actually come from
        # before anyone reads this branch as a per-camera result
        statistic_source = camera_statistic_source(
            cameras=observed_cameras,
            windows_per_forward=windows_per_forward,
            per_module=calibration_hooks.take()['per_module'])
        calibration_hooks.remove()
        model.eval()
    elif branch != 'deploy_eval':
        raise SystemExit(f'unknown branch {branch!r}')

    hooks = BNModeHooks(model)
    predictions, experts, masks = [], [], []
    batch_size = bn_batch_windows if branch == 'bn_batch' else serving_batch
    phase_start = budget.clock() if budget is not None else 0.0
    try:
        with torch.inference_mode():
            for start in range(0, len(windows), batch_size):
                chunk = windows[start:start + batch_size]
                raw_batch = dataset.build_batch(chunk, device)
                prediction = adapter['batch_forward'](raw_batch)
                predictions.append(np.asarray(prediction)[:, :6])
                experts.append(raw_batch['expert_actions'][:, :6].cpu().numpy())
                masks.append(raw_batch['action_mask'][:, :6].cpu().numpy())
        hook_counts = hooks.take()
    finally:
        hooks.remove()
        if budget is not None:
            budget.charge(f'fit:{unit}', budget.clock() - phase_start)

    expected_batch = branch == 'bn_batch'
    if expected_batch and hook_counts['bn_eval_observations']:
        raise RuntimeError(f'{unit}: bn_batch branch observed running-stat '
                           f'forwards ({hook_counts}); refusing to publish')
    if not expected_batch and hook_counts['bn_batch_observations']:
        raise RuntimeError(f'{unit}: {branch} branch observed batch-stat '
                           f'forwards ({hook_counts}); refusing to publish')

    prediction_array = np.concatenate(predictions)
    expert_array = np.concatenate(experts)
    mask_array = np.concatenate(masks)
    metrics = action_error_metrics(prediction_array, expert_array, mask_array)

    per_episode = {}
    per_progress = {bucket: [] for bucket in PROGRESS_BUCKETS}
    offset = 0
    for (episode_id, anchor) in windows:
        count = int(mask_array[offset].sum())
        if count:
            lane_l1 = float((np.abs(prediction_array[offset] - expert_array[offset])
                             .sum(axis=-1) * mask_array[offset]).sum() / count)
        else:
            lane_l1 = None
        row = meta_rows['window_meta'][f'{episode_id}|{anchor}']
        per_episode.setdefault(episode_id, []).append(lane_l1)
        per_progress[row['bucket']].append(lane_l1)
        offset += 1
    section = {
        'unit': unit,
        'branch': branch,
        'windows': len(windows),
        'metrics': metrics,
        'per_episode_l1_action_mm': {
            episode: (round(1000.0 * float(np.mean([v for v in values
                                                    if v is not None])), 4)
                      if any(v is not None for v in values) else None)
            for episode, values in sorted(per_episode.items())},
        'per_progress_l1_action_mm': {
            bucket: (round(1000.0 * float(np.mean(values)), 4) if values else None)
            for bucket, values in per_progress.items()},
        'bn_mode_hooks': hook_counts,
        'bn_statistic_source': statistic_source,
        'batch_organization': {'windows_per_forward': batch_size,
                               'note': 'bn_batch groups windows like the '
                                       'training microbatches; deploy branches '
                                       'serve one window at a time'},
        'measured_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    if branch == 'bn_recalibrated' and meta_rows['split'] == 'train':
        # A derived inference artifact, preserving original checkpoint bytes.
        # This permits the plan's single corrective closed-loop comparison.
        from research.deployment_efficiency.g05_student import save_checkpoint
        target = Path(run) / 'calibrated' / adapter['name']
        path = save_checkpoint(target, 0, model, None, None, None,
                               {'schema': 'deployment-bn-calibration-v1',
                                'source_checkpoint': adapter['checkpoint'],
                                'train_only': True, 'save_rng': False,
                                'inference_only': True}, 0, section['metrics'])
        section['calibrated_checkpoint'] = str(path)
        if adapter['kind'] == 'rbc':
            write_json(target / 'config_used.json', adapter['server'].config
                       if hasattr(adapter['server'], 'config') else meta_rows['config'])
    write_json(_unit_path(run, unit), section)
    return section


def consistency_check(adapter, dataset, windows, *, device, run, budget,
                      count=32):
    """Dataset-path vs server-path forwards on the SAME raw observation.

    The comparison is the final physical action over the executed six lanes
    (plan §5.A), not the input normalization arithmetic.
    """
    import torch
    unit = f'consistency.{adapter["name"]}'
    done = _unit_done(run, unit)
    if done is not None:
        return done
    subset = windows[:count]
    raw_batch = dataset.build_batch(subset, device)
    with torch.inference_mode():
        batch_predictions = adapter['batch_forward'](raw_batch)
    differences, rows = [], []
    for index, (episode_id, anchor) in enumerate(subset):
        served = np.asarray(adapter['server'].chunk(
            window_observation(dataset, episode_id, anchor)))
        batch_pred = np.asarray(batch_predictions)[index, :6]
        diff = np.abs(served[:6] - batch_pred)
        differences.append(float(diff.max()))
        rows.append({'episode_id': episode_id, 'anchor': int(anchor),
                     'max_abs_diff_mm': round(1000.0 * float(diff.max()), 4),
                     'mean_abs_diff_mm': round(1000.0 * float(diff.mean()), 4)})
    section = {
        'unit': unit, 'windows': len(subset),
        'max_abs_diff_mm': round(1000.0 * float(np.max(differences)), 4)
        if differences else None,
        'mean_abs_diff_mm': round(1000.0 * float(np.mean(differences)), 4)
        if differences else None,
        'note': 'the two paths normalize and batch differently; only the '
                'physical action must agree',
        'rows': rows,
        'measured_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    write_json(_unit_path(run, unit), section)
    return section


# --------------------------------------------------------------------- main

def diagnose(*, rbc_run=None, old_bc_checkpoint=None, old_bc_seed=5101,
             train_windows=256, validation_windows=256, consistency_windows=32,
             bn_batch_windows=2, calibration_batches=32, run, device='cuda',
             budget):
    from research.skill_recovery import common
    from research.skill_recovery.common import BUNDLE_PATH
    from research.skill_recovery.train import selected_checkpoint

    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    bundle = common.load_bundle(BUNDLE_PATH)
    selection = fixed_diagnosis_windows(bundle, train_limit=train_windows,
                                        validation_limit=validation_windows)
    payload = {
        'schema': 'deployment-fit-diagnosis-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'question': 'is the current model capability masked by a '
                    'train/deploy mode gap? (plan 2026-10-07 §5.A)',
        'window_selection': {
            'rule': 'even-stratified coverage over the full legal pool, '
                    'generated before any model output; not file-order prefix',
            'train_windows': len(selection['train']),
            'validation_windows': len(selection['validation']),
            'pools': selection['pools'],
            'train_pool_includes_first_frame_repeat': True,
        },
        'windows': {
            'train': [[e, int(a)] for e, a in selection['train']],
            'validation': [[e, int(a)] for e, a in selection['validation']],
        },
        'branches': ['deploy_eval', 'bn_batch', 'bn_recalibrated'],
        'models': {},
        'results': {},
        'consistency': {},
        'run_status': 'PARTIAL',
    }
    # the windows are on disk before any model output
    write_json(run / 'DEPLOYMENT_FIT_DIAGNOSIS.json', payload)

    adapters = []
    if old_bc_checkpoint is not False:  # explicit False disables old BC
        checkpoint = old_bc_checkpoint or rollout_resolve_old_bc(old_bc_seed)
        adapters.append(('old_bc', 'old_bc', checkpoint, None))
    if rbc_run is not None:
        rbc_path = Path(rbc_run)
        adapters.append(('rbc', 'rbc', str(selected_checkpoint(rbc_path)),
                         read_json(rbc_path / 'config_used.json')))
    if not adapters:
        raise SystemExit('no model registered; pass --rbc-run and/or '
                         '--old-bc-checkpoint')

    from research.skill_recovery.common import RecoveryWindowDataset
    train_dataset = RecoveryWindowDataset(
        bundle, bundle['train_ids'],
        common_window_pool(bundle, bundle['train_ids'],
                           include_first_frame_repeat=True))
    validation_dataset = RecoveryWindowDataset(
        bundle, bundle['validation_ids'],
        common_window_pool(bundle, bundle['validation_ids'],
                           include_first_frame_repeat=False)) \
        if selection['validation'] else None

    for name, kind, checkpoint, config in adapters:
        adapter = build_adapter(name, kind, device=device,
                                checkpoint=checkpoint, config=config)
        import torch
        snapshot = {key: value.detach().cpu().clone()
                    for key, value in adapter['model'].state_dict().items()}
        payload['models'][name] = {
            'kind': kind, 'checkpoint': str(checkpoint),
            'image_stats': adapter['image_stats'],
            'bn_batch_windows': bn_batch_windows,
        }
        payload['results'][name] = {}
        write_json(run / 'DEPLOYMENT_FIT_DIAGNOSIS.json', payload)
        for split, dataset, windows in (
                ('train', train_dataset, selection['train']),
                ('validation', validation_dataset, selection['validation'])):
            if not windows or dataset is None:
                continue
            dataset_rows = dataset.rows
            window_meta = {}
            for episode_id, anchor in windows:
                row = dataset_rows[dataset.index[episode_id]]
                window_meta[f'{episode_id}|{anchor}'] = {
                    'cell': row['cell'],
                    'bucket': progress_bucket(anchor, int(row['frames']))}
            meta = {'split': split, 'snapshot': snapshot, 'config': config,
                    'window_meta': window_meta,
                    'calibration_windows': selection['train'] if split == 'train'
                    else selection['train'],
                    'calibration_dataset': train_dataset}
            payload['results'][name][split] = {}
            for branch in payload['branches']:
                if budget is not None and budget.exhausted():
                    write_json(run / 'BUDGET_EXHAUSTED.json',
                               {'last_unit': f'{name}.{split}.{branch}'})
                    payload['run_status'] = 'BUDGET_EXHAUSTED'
                    write_json(run / 'DEPLOYMENT_FIT_DIAGNOSIS.json', payload)
                    return payload
                if (run / 'STOP').exists():
                    write_json(run / 'PAUSE_REQUEST.json',
                               {'last_unit': f'{name}.{split}.{branch}',
                                'at': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                    time.gmtime())})
                    payload['run_status'] = 'PAUSED'
                    write_json(run / 'DEPLOYMENT_FIT_DIAGNOSIS.json', payload)
                    return payload
                section = measure_branch(adapter, dataset, windows, meta,
                                         branch=branch, device=device, run=run,
                                         budget=budget,
                                         bn_batch_windows=bn_batch_windows,
                                         calibration_batches=calibration_batches)
                payload['results'][name][split][branch] = section
                write_json(run / 'DEPLOYMENT_FIT_DIAGNOSIS.json', payload)
                from research.skill_recovery.common import now_utc
                write_json(run / 'heartbeat.json', {
                    'status': 'RUNNING', 'stage': 'deployment-fit',
                    'last_unit': f'{name}.{split}.{branch}',
                    'updated_utc': now_utc()})
                print(f"fit {name}/{split}/{branch}: "
                      f"mae={section['metrics']['mae_coord_mm']}mm "
                      f"l1={section['metrics']['l1_action_mm']}mm "
                      f"l2={section['metrics']['l2_action_mm']}mm", flush=True)
        # Restore the original deployed function, not the recalibrated branch
        # left by the last comparison.
        adapter['model'].load_state_dict(snapshot)
        adapter['model'].eval()
        payload['consistency'][name] = consistency_check(
            adapter, train_dataset, selection['train'], device=device,
            run=run, budget=budget, count=consistency_windows)
        write_json(run / 'DEPLOYMENT_FIT_DIAGNOSIS.json', payload)

    payload['run_status'] = 'COMPLETE'
    write_json(run / 'DEPLOYMENT_FIT_DIAGNOSIS.json', payload)
    write_markdown(run, payload)
    return payload


def rollout_resolve_old_bc(seed):
    from research.skill_recovery.rollout import resolve_old_bc_checkpoint
    return resolve_old_bc_checkpoint(seed)


def write_markdown(run, payload):
    lines = ['# Deployment-fit diagnosis (2026-10-07 plan §5.A)', '',
             f"Generated: {payload['generated_utc']}  ",
             f"Status: **{payload['run_status']}**  ",
             f"Windows: {payload['window_selection']['train_windows']} train / "
             f"{payload['window_selection']['validation_windows']} validation "
             '(even-stratified, fixed before any model output)', '',
             'All numbers are physical action errors in mm over the executed '
             'six lanes. `l1_action` is what the legacy '
             '`executed_lane_mean_abs_error_mm` field reported.', '']
    for name, splits in payload['results'].items():
        lines.append(f"## {name}")
        lines.append('')
        lines.append('| split | branch | MAE_coord | L1_action | L2_action | '
                     'L2 p95 |')
        lines.append('|---|---|---:|---:|---:|---:|')
        for split, branches in splits.items():
            for branch, section in branches.items():
                m = section['metrics']
                lines.append(f"| {split} | {branch} | {m['mae_coord_mm']} | "
                             f"{m['l1_action_mm']} | {m['l2_action_mm']} | "
                             f"{m['lane_l2_p95_mm']} |")
        consistency = payload['consistency'].get(name)
        if consistency:
            lines.append('')
            lines.append(f"Dataset-path vs server-path physical action on the "
                         f"same {consistency['windows']} windows: "
                         f"mean |Δ| {consistency['mean_abs_diff_mm']} mm, "
                         f"max |Δ| {consistency['max_abs_diff_mm']} mm.")
        lines.append('')
    lines.append('## Reading rules (from the plan)')
    lines.append('')
    lines.append('- A branch only counts if its BN-mode hooks match the '
                 'registered mode; the run aborts otherwise.')
    lines.append('- Only a correction that improves BOTH the same-window '
                 'deployment error AND a 20-reset closed loop justifies '
                 'continuing the BN route; a lower same-window number alone '
                 'is not recovered skill.')
    lines.append('- If no branch shows a clear, interpretable gap, the BN '
                 'search matrix is NOT extended; the cycle moves to the '
                 'teacher-representation bridge (FTE-6, plan §5.B).')
    path = Path(run) / 'DEPLOYMENT_FIT_DIAGNOSIS.md'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rbc-run', default=str(DEFAULT_RBC_RUN),
                        help='R-BC run directory whose selected checkpoint is '
                             'diagnosed (default: the seed5101 5000-update run)')
    parser.add_argument('--no-rbc', action='store_true')
    parser.add_argument('--old-bc-checkpoint', default=None)
    parser.add_argument('--old-bc-seed', type=int, default=5101)
    parser.add_argument('--no-old-bc', action='store_true')
    parser.add_argument('--train-windows', type=int, default=256)
    parser.add_argument('--validation-windows', type=int, default=256)
    parser.add_argument('--consistency-windows', type=int, default=32)
    parser.add_argument('--bn-batch-windows', type=int, default=2,
                        help='windows per forward in the bn_batch branch '
                             '(the R-BC training microbatch)')
    parser.add_argument('--calibration-batches', type=int, default=32)
    parser.add_argument('--run', default=None,
                        help=f'run directory (default: '
                             f'{ROOT / "runs/deployment_fit_20261007"})')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cap-hours', type=float, default=None)
    parser.add_argument('--user-note', default=None)
    args = parser.parse_args(argv)

    from research.skill_recovery import common
    run = Path(args.run) if args.run else \
        ROOT / 'runs/deployment_fit_20261007'
    budget = None
    if args.device == 'cuda':
        from research.deployment_efficiency import execution
        from research.skill_recovery.train import build_config, freeze_authorization
        auth_path = run / 'authorization.json'
        if args.cap_hours is not None and args.user_note:
            # bind to the R-BC config digest: it identifies this diagnosis's
            # subject weights without granting any training
            if args.no_rbc:
                raise SystemExit('--no-rbc removes the digest binder; keep the '
                                 'R-BC model registered for authorization')
            config = read_json(Path(args.rbc_run) / 'config_used.json')
            freeze_authorization(config['config_digest'],
                                 cap_hours=args.cap_hours,
                                 user_note=args.user_note, run_root=run,
                                 actions=[ACTION])
        if not auth_path.is_file():
            raise SystemExit(f'no authorization at {auth_path}; pass --cap-hours '
                             'with --user-note (the user launch instruction)')
        auth = common.read_json(auth_path)
        binder = read_json(Path(args.rbc_run) / 'config_used.json') \
            if not args.no_rbc else None
        cap_s = execution.check_authorization(
            auth, action=ACTION,
            protocol_digest=binder['config_digest'] if binder else auth['protocol_digest'],
            run_root=run)
        budget = execution.Budget(run, cap_s)

    payload = diagnose(
        rbc_run=None if args.no_rbc else args.rbc_run,
        old_bc_checkpoint=False if args.no_old_bc else args.old_bc_checkpoint,
        old_bc_seed=args.old_bc_seed,
        train_windows=args.train_windows,
        validation_windows=args.validation_windows,
        consistency_windows=args.consistency_windows,
        bn_batch_windows=args.bn_batch_windows,
        calibration_batches=args.calibration_batches,
        run=run, device=args.device, budget=budget)
    print(f"deployment fit: {payload['run_status']} -> "
          f"{run / 'DEPLOYMENT_FIT_DIAGNOSIS.json'}")
    return 0


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    from research.skill_recovery.common import detach_entry
    if detach_entry('research.skill_recovery.deployment_fit', args,
                    ROOT / 'runs/deployment_fit_20261007'):
        return 0
    if '--help' in args:
        return _main(args)
    run = Path(args[args.index('--run') + 1]) if '--run' in args else ROOT / 'runs/deployment_fit_20261007'
    device = args[args.index('--device') + 1] if '--device' in args else 'cuda'
    from research.skill_recovery.common import worker_session
    with worker_session(run, stage='deployment_fit', device=device):
        return _main(args)


if __name__ == '__main__':
    raise SystemExit(main())
