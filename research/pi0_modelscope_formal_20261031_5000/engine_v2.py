"""Parameterized training loop for the 5000 revision.

Control flow mirrors the frozen 250 engine (reserve -> sample -> forward/backward ->
optimizer -> boundary -> scheduled full-state save), but the update budget, checkpoint
schedule, v2 state schema, per-update metrics, error ledger and evaluation hook are
parameters.  Optimizer math, sampler draws, normalization and alignment stay in the
unchanged backend/data modules; this file does not reimplement any of them.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

from .gate import read_json, write_json_replace
from .state_v2 import ErrorCounter, REAL, SYNTHETIC, build_payload


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf8') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def checkpoint_label(step, updates):
    width = 4 if int(updates) >= 1000 else 3
    return 'step' + str(step).zfill(width)


def _rss_bytes():
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 'UNAVAILABLE'


def _reset_peak():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except BaseException:
        pass


def peak_memory():
    try:
        import torch
    except BaseException:
        return dict(status='UNAVAILABLE', reason='torch unavailable')
    if not torch.cuda.is_available():
        return dict(status='UNAVAILABLE', reason='CUDA/HIP unavailable')
    try:
        return dict(status='MEASURED',
                    allocated_bytes=int(torch.cuda.memory_allocated()),
                    reserved_bytes=int(torch.cuda.memory_reserved()),
                    max_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                    max_reserved_bytes=int(torch.cuda.max_memory_reserved()),
                    rss_bytes=_rss_bytes())
    except BaseException as error:
        return dict(status='UNAVAILABLE', reason=type(error).__name__)


def reconcile_metrics(output, saved):
    """Keep only records at or below the committed step; archive the rest."""
    output = Path(output)
    path = output / 'METRICS.jsonl'
    committed = saved['metrics']
    if not path.exists():
        with path.open('xb') as stream:
            for record in committed:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        return 0
    kept, uncommitted = [], []
    for line in path.read_text(encoding='utf8').splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get('update', 0) <= saved['step']:
            kept.append(record)
        else:
            uncommitted.append(record)
    if len(kept) > len(committed) or kept != committed[:len(kept)]:
        raise ValueError('Existing METRICS.jsonl differs from the committed checkpoint metrics')
    # A truncated journal is rebuilt from the checkpoint's full metric list; the
    # checkpoint is the source of truth and no value is invented.
    kept = list(committed)
    if uncommitted:
        archive = output / ('METRICS_UNCOMMITTED_' + str(time.time_ns()) + '.jsonl')
        with archive.open('xb') as stream:
            for record in uncommitted:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
    temp = path.with_name(path.name + '.pending')
    with temp.open('wb') as stream:
        for record in kept:
            stream.write((json.dumps(record, allow_nan=False) + '\n').encode())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    return len(uncommitted)


def _verify_opened(output, identity, kind, updates, schedule):
    opened = read_json(Path(output) / 'OPENED.json')
    if (opened.get('identity') != identity or opened.get('execution_kind') != kind
            or opened.get('updates') != updates or opened.get('schedule') != list(schedule)):
        raise ValueError('Opened run identity/update budget/schedule differs')
    return opened


def run(output, backend, data, checkpoints, *, updates, schedule, identity, source_manifest,
        stop_requested=lambda: False, resume=None, on_step=None, attempt=None,
        enforce_real_types=True, max_updates=None, errors=None):
    kind = checkpoints.kind
    if backend.execution_kind != kind:
        raise ValueError('Backend mode differs')
    if type(updates) is not int or updates != checkpoints.scheduler.total_updates:
        raise ValueError('Requested updates differ from the checkpoint scheduler')
    if max_updates is not None and updates > int(max_updates):
        raise ValueError('Requested updates exceed the hard cap')
    schedule = tuple(int(step) for step in schedule)
    if not schedule or schedule[0] != 0 or schedule[-1] != updates or \
            tuple(sorted(set(schedule))) != schedule:
        raise ValueError('Checkpoint schedule must start at 0, increase, end at the budget')
    if kind == REAL and enforce_real_types:
        from research.pi0_min_train_20261021.science_train_v1.backend import Pi0Backend
        from research.pi0_min_train_20261021.science_next.data import CommonData
        if not isinstance(backend, Pi0Backend) or not isinstance(data, CommonData):
            raise ValueError('Real mode requires exact pi0 backend/common reader')

    output = Path(output)
    attempt = dict(attempt or {})
    errors = errors or ErrorCounter()
    attempt.setdefault('id', ('resume_' if resume else 'fresh_') + str(time.time_ns()))
    attempt.setdefault('started_epoch', time.time())
    attempt['resume'] = resume is not None
    if resume is None:
        output.mkdir(parents=True, exist_ok=False)
        write_json_replace(output / 'OPENED.json', dict(
            identity=identity, execution_kind=kind, updates=updates, schedule=list(schedule),
            schema=checkpoints.identity.get('schema', 'pi0.common96.identity.v2'),
            config=identity, source_manifest=source_manifest, epoch=time.time(),
            attempt=attempt))
        step = 0
        start_step = 0
        metrics = []
        last = None
    else:
        if not output.is_dir():
            raise ValueError('Resume requires an existing training output directory')
        saved = checkpoints.validate(resume)
        _verify_opened(output, identity, kind, updates, schedule)
        if saved['step'] > updates:
            raise ValueError('Checkpoint step exceeds the requested budget')
        if saved['step'] < updates and saved['schedule']['total_updates'] != updates:
            raise ValueError('Checkpoint scheduler budget differs')
        step = saved['step']
        start_step = step
        metrics = list(saved['metrics'])
        saved_errors = ErrorCounter.from_dict(saved['errors'])
        errors.count, errors.entries = saved_errors.count, list(saved_errors.entries)
        reconcile_metrics(output, saved)
        backend.restore(saved['backend'])
        data.restore(saved['data_state'])
        last = saved.get('_receipt_path')
        if not last and isinstance(saved.get('extra'), dict):
            last = saved['extra'].get('receipt_path')
        if not last:
            latest = checkpoints.latest()
            if latest is None or latest['step'] != step:
                raise ValueError('No committed receipt for the resumed step')
            last = latest['receipt_path']

    phase = 'INITIALIZING'
    started = time.monotonic()
    attempt['start_step'] = start_step

    def event(name, **values):
        append_jsonl(output / 'CALLS.jsonl',
                     dict(event=name, execution_kind=kind, attempt=attempt['id'],
                          epoch=time.time(), **values))

    def payload(role):
        return build_payload(step=step, identity=identity, kind=kind,
                             scheduler=checkpoints.scheduler, data_state=data.state(),
                             backend_state=backend.snapshot(), metrics=metrics,
                             errors=errors.as_dict(), start_step=start_step,
                             source_manifest=source_manifest, role=role,
                             extra=dict(receipt_path=last, attempt=attempt))

    def boundary(role, label):
        nonlocal last, phase
        phase = 'SAVING_BOUNDARY'
        result = checkpoints.save(payload(role), label, role=role)
        last = result['receipt_path']
        phase = 'SAFE_BOUNDARY'
        event('checkpoint_committed', step=step, label=label, role=role,
              sha256=result['sha256'], bytes=result['bytes'])
        return result

    def evaluate(step_value, receipt):
        nonlocal phase
        if on_step is None:
            return
        phase = 'EVALUATION'
        try:
            on_step(step_value, receipt)
        except BaseException as error:
            errors.add('EVALUATION_CALLBACK_FAILED', 'EVALUATION', update=step_value,
                       detail=type(error).__name__)
            raise
        phase = 'SAFE_BOUNDARY'

    try:
        if resume is None:
            event('initial_boundary', step=0)
            boundary('initial', checkpoint_label(0, updates))
            evaluate(0, last)
        elif step in schedule:
            # The committed checkpoint exists; make sure its evaluation is recorded
            # (the adapter is idempotent and refuses to recompute a closed unit).
            evaluate(step, last)
        while step < updates:
            if stop_requested():
                phase = 'SAVING_BOUNDARY'
                label = 'pause_' + str(step) + '_' + str(time.time_ns())
                result = boundary('pause_recovery', label)
                permit = output / ('PAUSE_' + str(step) + '_' + str(time.time_ns()) + '.json')
                write_json_replace(permit, dict(
                    status='PAUSED_DURABLE', step=step, identity=identity,
                    execution_kind=kind, updates=updates, schedule=list(schedule),
                    checkpoint_receipt=result['receipt_path'], checkpoint_sha256=result['sha256'],
                    attempt=attempt['id'], epoch=time.time()))
                value = dict(status='PAUSED_DURABLE', step=step, identity=identity,
                             execution_kind=kind, checkpoint_receipt=result['receipt_path'],
                             pause_permit=str(permit), updates=updates, attempt=attempt['id'])
                write_json_replace(output / 'RESULT.json', value)
                return value
            phase = 'UPDATE_IN_FLIGHT'
            update = step + 1
            event('update_reserved', update=update)
            raw, sample = data.next_raw()
            lr = checkpoints.scheduler.lr(update)
            _reset_peak()
            began = time.perf_counter()
            try:
                info = backend.update(raw, lr, event)
            except BaseException as error:
                errors.add('UPDATE_FAILED', 'UPDATE_IN_FLIGHT', update=update,
                           detail=type(error).__name__)
                raise
            elapsed = time.perf_counter() - began
            step = update
            record = dict(
                update=step, train_loss=float(info['loss']), lr=float(lr),
                grad_norm=float(info['grad_norm']),
                throughput=dict(seconds=elapsed,
                                updates_per_second=(1.0 / elapsed) if elapsed > 0 else None),
                peak_mem=peak_memory(), error_count=errors.count,
                sample=dict(sample, valid_lanes=info.get('valid_action_vectors')),
                input_hash=info.get('input_hash', {}))
            metrics.append(record)
            append_jsonl(output / 'METRICS.jsonl', record)
            event('optimizer_boundary', update=step)
            phase = 'SAFE_BOUNDARY'
            if step in schedule:
                boundary('scheduled', checkpoint_label(step, updates))
                evaluate(step, last)
        phase = 'FINALIZING'
        value = dict(
            status=('TRAINING5000_DURABLE' if kind == REAL and updates == 5000 else
                    'TRAINING_DURABLE' if kind == REAL else 'SYNTHETIC_DRIVER_COMPLETE'),
            step=step, execution_kind=kind, identity=identity, updates=updates,
            schedule=list(schedule), checkpoint_receipt=last,
            actual_optimizer_updates=(step - start_step) if kind == REAL else 0,
            lineage_optimizer_updates=step if kind == REAL else 0,
            synthetic_updates=(step - start_step) if kind == SYNTHETIC else 0,
            metrics_records=len(metrics), error_count=errors.count,
            attempt=attempt['id'], elapsed_seconds=time.monotonic() - started)
        write_json_replace(output / 'RESULT.json', value)
        return value
    except BaseException as error:
        status = ('PERSISTENCE_PENDING_NO_COMPUTE_RETRY' if phase == 'SAVING_BOUNDARY'
                  else 'EVALUATION_FAILED_AFTER_COMMITTED_BOUNDARY' if phase == 'EVALUATION'
                  else 'UNKNOWN_IN_FLIGHT_NO_AUTOMATIC_REPLAY')
        value = dict(status=status, phase=phase, step=step, execution_kind=kind,
                     identity=identity, updates=updates, error_type=type(error).__name__,
                     error_count=errors.count, last_committed_checkpoint=last,
                     metrics_records=len(metrics), attempt=attempt['id'])
        write_json_replace(output / 'FAILED.json', value)
        raise
