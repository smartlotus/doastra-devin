"""Corrected student training contract for the L1 visual-shift study (stage 02, package R1).

Why this file exists instead of an edit to `src/spatial/student_train.py`:

* the L1 evaluation is still running and project rules forbid hot-editing code in active use;
* `spatial.runtime.code_fingerprint()` hashes **every** ``.py`` under ``src/``, so adding or editing a
  file there would move the frozen training identity of every historical job. Living outside ``src/``
  keeps every existing digest-bound identity byte-identical, which `tests/test_visual_shift_contract_v3.py`
  asserts explicitly.

The defect this repairs (audit `L1-A00-P`, assertion A/B): `student_train.update` accepted the
lerobot pre-processor and never called it, so the policy regressed onto raw metres while
`validation_l1` and `RealBackend.action` both normalized. Only the **training** side was wrong: the
validation comparison and the deployment pre/post pair are correct once the policy learns in the
normalized space, so this module changes the training path and leaves deployment untouched.
"""
from __future__ import annotations

import copy
import json
import math
import time
import traceback
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONTRACT_VERSION = 'student-contract-v3'
CAMERA_KEYS = ('observation.images.cam_top', 'observation.images.cam_side')


def _source():
    from spatial import student_train as legacy
    return legacy


def contract_identity():
    """Bind the exact bytes of this module and of the legacy helpers it reuses unchanged."""
    from spatial.core import file_hash
    return {
        'contract_version': CONTRACT_VERSION,
        'contract_source_sha256': file_hash(Path(__file__)),
        'reused_spatial_sha256': {
            'student_train.py': file_hash(ROOT / 'src/spatial/student_train.py'),
            'student_data.py': file_hash(ROOT / 'src/spatial/student_data.py'),
            'backend.py': file_hash(ROOT / 'src/spatial/backend.py'),
        },
    }


def preprocess_once(dataset, indices, device, pre, augmentation=None):
    """cached raw batch -> optional training-only augmentation -> **exactly one** pre-processor.

    Ordering is load-bearing: the augmentation operator is defined on the ``[0,1]`` pixel domain, so
    it must run before mean/std normalization, and it must not touch state, action or the pad mask.
    """
    batch = dataset.batch(indices, device)
    before = {key: value.clone() for key, value in batch.items() if key in CAMERA_KEYS}
    if augmentation is not None:
        batch = _source()._augment_batch(batch, augmentation)
        for key, snapshot in before.items():
            if batch[key].shape != snapshot.shape or batch[key].dtype != snapshot.dtype:
                raise ValueError(f'augmentation changed the shape or dtype of {key}')
    processed = pre(batch)
    if not isinstance(processed, dict):
        raise TypeError('the pre-processor must return a batch mapping')
    for key in ('action', 'observation.state', 'action_is_pad'):
        if key in batch and key not in processed:
            raise ValueError(f'the pre-processor dropped the required key {key}')
    return processed


def update(policy, pre, optimizer, scheduler, dataset, stream, c, augmentation=None,
           device='cuda'):
    """One optimizer update with the pre-processor applied exactly once per micro-batch.

    The returned row uses the same keys as the historical trainer so the existing heartbeat, log and
    resume bookkeeping keep working.
    """
    import torch
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    draws = []
    pre_applications = 0
    for _ in range(c['accumulate']):
        indices = stream.draw(c['microbatch'])
        draws.extend(indices)
        batch = preprocess_once(dataset, indices, device, pre, augmentation)
        pre_applications += 1
        loss, _details = policy.forward(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite train loss')
        (loss / c['accumulate']).backward()
        total += float(loss.detach()) / c['accumulate']
    if pre_applications != c['accumulate']:
        raise ValueError('the pre-processor must run once per micro-batch')
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), c['clip'],
                                          error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    from spatial.core import digest
    return {'loss': total, 'grad_norm': float(norm), 'batch_hash': digest(draws),
            'lr': scheduler.get_last_lr()[0], 'preprocessor_applications': pre_applications}


def validation_l1(policy, pre, dataset, device='cuda', preserve_rng=True):
    """Validation under the same contract: one pre pass, target and prediction in one space.

    The formula itself is unchanged from the historical trainer and was already correct; what was
    wrong is that the policy had never been trained in that target space.  `preserve_rng` is the
    historical behaviour; CPU tests disable it because capturing the RNG state touches CUDA.
    """
    import torch
    from spatial.student_train import rng_state, restore_rng
    state = rng_state() if preserve_rng else None
    policy.eval()
    errors = []
    try:
        with torch.no_grad():
            for ep, row in enumerate(dataset.rows):
                indices = [(ep, int(t)) for t in torch.linspace(0, row['frames'] - 1, 4).tolist()]
                batch = pre(dataset.batch(indices, device))
                prediction = policy.predict_action_chunk(batch)
                if prediction.shape != batch['action'].shape:
                    raise ValueError(f'prediction {tuple(prediction.shape)} cannot be compared with '
                                     f'target {tuple(batch["action"].shape)}')
                valid = (~batch['action_is_pad']).unsqueeze(-1)
                error = ((prediction - batch['action']).abs() * valid).sum() / (valid.sum() * 2)
                errors.append(float(error.cpu()))
        if not errors or not all(math.isfinite(value) for value in errors):
            raise ValueError('invalid validation loss')
        return float(sum(errors) / len(errors))
    finally:
        if state is not None:
            restore_rng(state)
        policy.train()


def learning_rate_multiplier(step, c):
    """The frozen cosine schedule with warmup. Kept separate so the prefix case is testable."""
    if step < c['warmup']:
        return max(1, step) / c['warmup']
    fraction = (step - c['warmup']) / max(1, c['updates'] - c['warmup'])
    return max(0., .5 * (1 + math.cos(math.pi * min(1, fraction))))


def train(run, bundle, ids, c, validation_ids_filter=None, augmentation=None, pre=None,
          post=None, build_model=None, device='cuda', require_cuda=True, drill=False,
          prefix_checkpoint=None, pause_at_prefix=False, progress=None):
    """Corrected training loop for one job, reusing the historical checkpoint format verbatim.

    `build_model`, `pre` and `post` are injectable so the schedule, the prefix behaviour and the
    resume state can be exercised on CPU with a stub policy.  A real launch supplies none of them and
    gets the registered ACT student on CUDA.
    """
    import torch
    from spatial.core import digest, file_hash, inside, read_json, write_json
    from spatial.runtime import Paused, code_fingerprint
    from spatial.student_data import CachedDataset, SampleStream
    from spatial.student_train import (restore_checkpoint, save_checkpoint, train_spec,
                                       validate_train_spec, verify_checkpoint)

    validate_train_spec(c)
    run = inside(ROOT, run)
    run.mkdir(parents=True, exist_ok=True)
    bundle = inside(ROOT, bundle)
    data = read_json(bundle)
    if any(i not in data['train_ids'] for i in ids):
        raise ValueError('Training split leakage')
    valid_ids = [i for i in data['validation_ids']
                 if validation_ids_filter is None
                 or data['catalog'][i]['cell'] in validation_ids_filter]
    if not valid_ids:
        raise ValueError('No registered validation samples')

    identity = {'recipe': c, 'bundle_hash': file_hash(bundle), 'ids': ids,
                'validation_ids': valid_ids, 'code': code_fingerprint(),
                'contract': contract_identity(),
                'template_config_hash': file_hash(_template_dir() / 'config.json'),
                'backbone_hash': file_hash(ROOT / '.runtime/cache/torch/hub/checkpoints'
                                           / 'resnet18-f37072fd.pth')}
    if augmentation is not None:
        identity['augmentation'] = augmentation.identity()
    manifest = run / 'manifest.json'
    if manifest.exists():
        if read_json(manifest) != identity:
            raise ValueError('Training resume identity drift')
    else:
        write_json(manifest, identity)
    if (run / 'terminal.json').exists():
        result = read_json(run / 'terminal.json')
        verify_checkpoint(Path(result['last_checkpoint']))
        return result

    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for registered student training')
    dataset = CachedDataset(str(bundle), ids)
    validation = CachedDataset(str(bundle), valid_ids)
    stream = SampleStream([r['frames'] for r in dataset.rows], c['seed'] + 10000)

    old_flags = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark,
                 torch.backends.cudnn.deterministic)
    if device == 'cuda':
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    policy = optimizer = scheduler = None
    started = time.monotonic()
    step = 0
    elapsed_prior = 0.
    attempt = uuid.uuid4().hex
    best = {'loss': float('inf'), 'checkpoint': None}
    resolved_pre = resolved_post = None
    try:
        if build_model is None:
            from spatial.student_train import make_student
            policy, resolved_pre, resolved_post, optimizer, scheduler = make_student(data['stats'], c)
        else:
            policy, built_pre, built_post, optimizer, scheduler = build_model(data['stats'], c)
            resolved_pre = pre if pre is not None else built_pre
            resolved_post = post if post is not None else built_post
        if resolved_pre is None or resolved_post is None:
            raise ValueError('the corrected contract requires both processors')
        if (run / 'train_state.json').exists():
            pointer = read_json(run / 'train_state.json')
            state = restore_checkpoint(Path(pointer['checkpoint']), policy, optimizer, scheduler,
                                       stream, identity, augmentation)
            elapsed_record = (read_json(run / 'elapsed.json').get('seconds', 0.)
                              if (run / 'elapsed.json').exists() else 0.)
            step = state['step']
            elapsed_prior = max(state['elapsed'], pointer.get('elapsed', 0), elapsed_record)
            best = state['best']
        else:
            val = validation_l1(policy, resolved_pre, validation, device)
            initial = run / 'checkpoints/step_000000'
            best = {'loss': val, 'checkpoint': str(initial)}
            save_checkpoint(run, 0, policy, resolved_pre, resolved_post, optimizer, scheduler,
                            stream, identity, 0., val, best, augmentation)
            write_json(run / 'train_state.json', {'checkpoint': str(initial), 'step': 0,
                                                 'elapsed': 0.})
        logs = run / 'logs'
        logs.mkdir(exist_ok=True)
        with (logs / (attempt + '.jsonl')).open('x', encoding='utf8') as log:
            def emit(row):
                row.update(updates=step, total_updates=c['updates'],
                           elapsed=elapsed_prior + time.monotonic() - started, attempt=attempt)
                log.write(json.dumps(row) + '\n')
                log.flush()
                if step % 10 == 0 or step == c['updates']:
                    write_json(run / 'heartbeat.json', dict(row, status='RUNNING'), overwrite=True)
                    write_json(run / 'elapsed.json', {'seconds': row['elapsed']}, overwrite=True)
                    if progress:
                        progress(row)

            cp = None
            while step < c['updates']:
                elapsed = elapsed_prior + time.monotonic() - started
                if (ROOT / 'STOP').exists() or elapsed >= c['hours'] * 3600:
                    val = validation_l1(policy, resolved_pre, validation, device)
                    cp = save_checkpoint(run, step, policy, resolved_pre, resolved_post, optimizer,
                                         scheduler, stream, identity, elapsed, val, best,
                                         augmentation)
                    write_json(run / 'train_state.json', {'checkpoint': str(cp), 'step': step,
                                                        'elapsed': elapsed}, overwrite=True)
                    raise Paused('Training paused at optimizer boundary')
                row = update(policy, resolved_pre, optimizer, scheduler, dataset, stream, c,
                             augmentation, device)
                step += 1
                emit(row)
                prefix_now = prefix_checkpoint is not None and step == prefix_checkpoint
                if step % c['checkpoint_every'] == 0 or step == c['updates'] or prefix_now:
                    val = validation_l1(policy, resolved_pre, validation, device)
                    cp = run / 'checkpoints' / f'step_{step:06d}'
                    if val < best['loss']:
                        best = {'loss': val, 'checkpoint': str(cp)}
                    save_checkpoint(run, step, policy, resolved_pre, resolved_post, optimizer,
                                    scheduler, stream, identity,
                                    elapsed_prior + time.monotonic() - started, val, best,
                                    augmentation)
                    write_json(run / 'train_state.json', {'checkpoint': str(cp), 'step': step,
                                                          'elapsed': elapsed_prior
                                                          + time.monotonic() - started},
                               overwrite=True)
                    if prefix_now:
                        write_json(run / 'prefix_state.json', {'step': step, 'checkpoint': str(cp),
                                                              'total_updates': c['updates'],
                                                              'elapsed': elapsed_prior + time.monotonic()
                                                              - started,
                                                              'resume_authority': 'train_state.json'},
                                   overwrite=True)
                    if drill and step == 100 and c['updates'] > 100:
                        from spatial.student_train import model_digest
                        before = model_digest(policy)
                        reference = update(policy, resolved_pre, optimizer, scheduler, dataset,
                                           stream, c, augmentation, device)
                        expected = model_digest(policy)
                        restore_checkpoint(cp, policy, optimizer, scheduler, stream, identity,
                                           augmentation)
                        replay = update(policy, resolved_pre, optimizer, scheduler, dataset, stream,
                                        c, augmentation, device)
                        replay_hash = model_digest(policy)
                        verdict = (expected == replay_hash
                                   and reference['batch_hash'] == replay['batch_hash']
                                   and abs(reference['loss'] - replay['loss']) < 1e-7)
                        write_json(run / 'resume_probe.json', {'passed': verdict,
                                                              'weights_identical': expected == replay_hash,
                                                              'parameters_changed': before != expected,
                                                              'augmentation_state_restored':
                                                                  augmentation is not None})
                        if not verdict or before == expected:
                            raise ValueError('Resume equivalence check failed')
                        step += 1
                        emit(replay)
                if pause_at_prefix and prefix_now:
                    raise Paused('Timing prefix captured at update %d; resume continues the same '
                                 '%d-update schedule' % (prefix_checkpoint, c['updates']))
        result = {'status': 'COMPLETE', 'updates': step, 'checkpoint': best['checkpoint'],
                  'last_checkpoint': str(cp), 'validation_l1': best['loss'],
                  'elapsed': elapsed_prior + time.monotonic() - started, 'trained': True,
                  'contract_version': CONTRACT_VERSION,
                  'learnability_validated': False, 'identity_hash': digest(identity)}
        write_json(run / 'terminal.json', result)
        write_json(run / 'heartbeat.json', dict(result, total_updates=c['updates']), overwrite=True)
        return result
    except BaseException as exc:
        write_json(run / 'elapsed.json', {'seconds': elapsed_prior + time.monotonic() - started},
                   overwrite=True)
        write_json(run / ('failure_' + attempt + '.json'),
                   {'status': 'PAUSED' if isinstance(exc, Paused) else 'FAILED', 'step': step,
                    'error': repr(exc), 'traceback': traceback.format_exc()})
        write_json(run / 'heartbeat.json', {'status': 'PAUSED' if isinstance(exc, Paused) else 'FAILED',
                                            'updates': step, 'total_updates': c['updates'],
                                            'error': repr(exc)}, overwrite=True)
        raise
    finally:
        policy = optimizer = scheduler = None
        if device == 'cuda':
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            torch.use_deterministic_algorithms(old_flags[0])
            torch.backends.cudnn.benchmark = old_flags[1]
            torch.backends.cudnn.deterministic = old_flags[2]


def _template_dir():
    from spatial.core import source_files
    return source_files()['act']
