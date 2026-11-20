"""v2 full-state schema and immutable checkpoint transactions.

Differences from the frozen v1 state (which is imported nowhere here and is not
edited): the schema name, the 5000 scheduler tuple, config/source-manifest bindings,
attempt/lineage counters, the error ledger, and a parameterized total budget.  The
commit protocol is the same: temp write + fsync, local readback and revalidation,
hard-link to the final name, provider full-byte SHA-256 readback, immutable receipt.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time

from . import SCHEMA_V2
from .gate import sha_path, write_json_replace
from .schedule import CosineScheduler


REAL = 'REAL_PI0_COMMON96'
SYNTHETIC = 'SYNTHETIC_INTERFACE_ONLY'
TIER_REAL = 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
TIER_SYNTHETIC = 'SYNTHETIC_LOCAL_COPY_SHA256'


class ErrorCounter:
    """Cumulative technical-error ledger; monotonically non-decreasing."""

    def __init__(self, count=0, entries=None):
        if type(count) is not int or count < 0:
            raise ValueError('error count must be a non-negative integer')
        self.count = count
        self.entries = list(entries or [])

    def add(self, kind, phase, *, update=None, detail=None):
        self.count += 1
        self.entries.append(dict(seq=self.count, kind=str(kind), phase=str(phase),
                                 update=update, detail=None if detail is None else str(detail)[:500],
                                 epoch=time.time()))
        return self.count

    def as_dict(self):
        return dict(count=self.count, entries=self.entries)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError('error ledger must be a dict')
        count = value.get('count')
        entries = value.get('entries')
        if type(count) is not int or count < 0 or not isinstance(entries, list):
            raise ValueError('invalid error ledger')
        if count < len(entries):
            raise ValueError('error count below recorded entries')
        return cls(count, entries)


def build_payload(*, step, identity, kind, scheduler, data_state, backend_state, metrics,
                  errors, start_step, source_manifest, role, extra=None):
    payload = dict(
        schema=SCHEMA_V2, execution_kind=kind, identity=identity, step=step,
        schedule=scheduler.state(step),
        counts=dict(updates=step, forwards=step, backwards=step, sampled_windows=step,
                    attempt_start_step=start_step, attempt_updates=step - start_step,
                    lineage_updates=step),
        boundary='OPTIMIZER_RETURNED_GRADIENTS_CLEARED', accumulation=1,
        data_state=data_state, backend=backend_state, metrics=list(metrics),
        config=identity, source_manifest=source_manifest, errors=errors,
        role=role, saved_epoch=time.time())
    if extra is not None:
        payload['extra'] = extra
    return payload


_IDENTITY_KEYS = ('updates', 'scientific_contract_sha256', 'data_binding_sha256',
                  'source_manifest_sha256', 'data_manifest_sha256', 'stats_sha256',
                  'base_sha256', 'recipe_sha256', 'tokenizer_sha256', 'config_sha256')

_METRIC_KEYS = ('update', 'train_loss', 'lr', 'grad_norm', 'throughput', 'peak_mem',
                'error_count', 'sample')


def validate_payload(payload, identity, kind, scheduler):
    if not isinstance(payload, dict):
        raise ValueError('Checkpoint payload must be a dict')
    if payload.get('schema') != SCHEMA_V2:
        raise ValueError('Checkpoint schema is not ' + SCHEMA_V2)
    if kind not in (REAL, SYNTHETIC) or payload.get('execution_kind') != kind:
        raise ValueError('Synthetic and real state must never be interchangeable')
    if payload.get('identity') != identity:
        raise ValueError('Checkpoint identity differs')
    if identity.get('updates') != scheduler.total_updates:
        raise ValueError('Identity update budget and scheduler differ')
    missing = [key for key in _IDENTITY_KEYS if key not in identity]
    if missing:
        raise ValueError('Identity misses ' + ','.join(missing))
    step = payload.get('step')
    if type(step) is not int or not 0 <= step <= scheduler.total_updates:
        raise ValueError('Invalid checkpoint step')
    if payload.get('config') != identity:
        raise ValueError('Checkpoint config differs from the frozen identity')
    source = payload.get('source_manifest')
    if not isinstance(source, dict) or source.get('sha256') != identity['source_manifest_sha256']:
        raise ValueError('Checkpoint source manifest hash differs')
    if type(source.get('bytes')) is not int or source['bytes'] <= 0:
        raise ValueError('Checkpoint source manifest bytes missing')
    scheduler.validate_state(payload.get('schedule'), step)
    expected_counts = dict(updates=step, forwards=step, backwards=step, sampled_windows=step)
    counts = payload.get('counts')
    if not isinstance(counts, dict) or any(counts.get(key) != value
                                          for key, value in expected_counts.items()):
        raise ValueError('Effective1 counters differ from the checkpoint step')
    start = counts.get('attempt_start_step')
    if type(start) is not int or not 0 <= start <= step:
        raise ValueError('Attempt start step invalid')
    if counts.get('attempt_updates') != step - start or counts.get('lineage_updates') != step:
        raise ValueError('Attempt/lineage counters differ')
    if payload.get('boundary') != 'OPTIMIZER_RETURNED_GRADIENTS_CLEARED' or \
            payload.get('accumulation') != 1:
        raise ValueError('Not a complete optimizer boundary')
    state = payload.get('data_state')
    if not isinstance(state, dict) or state.get('manifest_sha256') != identity['data_manifest_sha256']:
        raise ValueError('Sampler manifest differs')
    sampler = state.get('sampler')
    if not isinstance(sampler, dict) or len(sampler.get('rngs', [])) != 3:
        raise ValueError('Sampler RNG state incomplete')
    try:
        exposure = sum(int(value) for value in sampler['exposure'])
        condition = sum(int(value) for value in sampler['condition_exposure'])
    except (KeyError, TypeError, ValueError):
        raise ValueError('Sampler exposure state invalid') from None
    if exposure != step or condition != step:
        raise ValueError('Sample exposure differs from completed updates')
    backend = payload.get('backend')
    required = {'parameters', 'parameter_order', 'optimizer', 'rng', 'frozen_hashes',
                'precision', 'scaler'}
    if not isinstance(backend, dict) or not required <= backend.keys():
        raise ValueError('Incomplete backend state')
    if backend['scaler'] is not None:
        raise ValueError('Native BF16 must persist scaler=null')
    if not isinstance(backend.get('rng'), dict) or \
            not {'python', 'numpy', 'torch', 'cuda'} <= backend['rng'].keys():
        raise ValueError('Backend RNG state incomplete')
    metrics = payload.get('metrics')
    if not isinstance(metrics, list) or len(metrics) != step:
        raise ValueError('Full per-update metric list required')
    previous_errors = 0
    for record in metrics:
        if not isinstance(record, dict) or not set(_METRIC_KEYS) <= record.keys():
            raise ValueError('Metric record incomplete')
        if type(record['update']) is not int or not 1 <= record['update'] <= step:
            raise ValueError('Metric update index invalid')
        if type(record['error_count']) is not int or record['error_count'] < previous_errors:
            raise ValueError('Metric error_count is not monotonic')
        previous_errors = record['error_count']
    errors = payload.get('errors')
    if not isinstance(errors, dict) or type(errors.get('count')) is not int or \
            errors['count'] < 0 or not isinstance(errors.get('entries'), list) or \
            errors['count'] < len(errors['entries']):
        raise ValueError('Error ledger invalid')
    if previous_errors > errors['count']:
        raise ValueError('Metric error count exceeds the ledger')
    if not isinstance(payload.get('role'), str) or not payload['role']:
        raise ValueError('Checkpoint role missing')
    return payload


class TorchSerializer:
    def dump(self, value, stream):
        import torch
        torch.save(value, stream)

    def load(self, stream):
        import torch
        return torch.load(stream, map_location='cpu', weights_only=False)


class JsonSerializer:
    """Stub-tensor serializer for tests; real runs must use TorchSerializer."""

    def dump(self, value, stream):
        text = json.dumps(value, allow_nan=False).encode()
        stream.write(text)

    def load(self, stream):
        return json.loads(stream.read().decode())


class CheckpointsV2:
    def __init__(self, root, identity, kind, provider, scheduler, serializer=None,
                 minimum_free_bytes=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.minimum_free_bytes = minimum_free_bytes
        if kind not in (REAL, SYNTHETIC):
            raise ValueError('Unknown execution kind')
        if getattr(provider, 'execution_kind', None) != kind:
            raise ValueError('Provider mode must match real or explicit synthetic run')
        if not isinstance(scheduler, CosineScheduler):
            raise ValueError('A closed-form scheduler is required')
        if identity.get('updates') != scheduler.total_updates:
            raise ValueError('Identity budget differs from the scheduler')
        if 'source_manifest_sha256' not in identity:
            raise ValueError('Identity must bind the source manifest')
        self.identity, self.kind, self.provider = identity, kind, provider
        self.scheduler = scheduler
        self.serializer = serializer or TorchSerializer()

    def validate(self, payload):
        return validate_payload(payload, self.identity, self.kind, self.scheduler)

    def save(self, payload, label, *, role='scheduled'):
        self.validate(payload)
        if self.minimum_free_bytes is not None:
            free = shutil.disk_usage(self.root).free
            if free < int(self.minimum_free_bytes):
                raise OSError('Free space ' + str(free) + ' is below the contract floor '
                              + str(self.minimum_free_bytes) + ' before save ' + label)
        if not label or any(ch not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for ch in label):
            raise ValueError('Unsafe checkpoint label')
        path = self.root / (label + '.pt')
        temp = self.root / (label + '.pending')
        if temp.exists() and not path.exists():
            # A killed attempt left a partial temp file.  It is not evidence of a
            # committed update; preserve it beside the generation and redo the save.
            os.replace(temp, temp.with_name(temp.name + '.orphan.' + str(time.time_ns())))
        if path.exists() or temp.exists():
            raise FileExistsError('Generation retained; no overwrite')
        with temp.open('xb') as stream:
            self.serializer.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        with temp.open('rb') as stream:
            reloaded = self.serializer.load(stream)
        self.validate(reloaded)
        if reloaded['step'] != payload['step']:
            raise ValueError('Local readback step differs')
        os.link(temp, path)
        temp.unlink()
        local = dict(step=payload['step'], identity=self.identity, execution_kind=self.kind,
                     schema=payload['schema'], sha256=sha_path(path), bytes=path.stat().st_size,
                     role=role, label=label)
        write_json_replace(path.with_suffix('.LOCAL.json'), local)
        return self.finish(path)

    def finish(self, path):
        """Retry persistence of existing exact bytes only; never run an optimizer."""
        path = Path(path).resolve()
        path.relative_to(self.root.resolve())
        local = json.loads(path.with_suffix('.LOCAL.json').read_text(encoding='utf-8'))
        if (local['identity'] != self.identity or local['execution_kind'] != self.kind or
                local['sha256'] != sha_path(path) or local['bytes'] != path.stat().st_size):
            raise ValueError('Pending checkpoint identity/bytes changed')
        receipt_path = path.with_suffix('.COMMITTED.json')
        if receipt_path.exists():
            return self.check(receipt_path)[0]
        receipt = self.provider.commit(path, 'full_training_state')
        tier = TIER_REAL if self.kind == REAL else TIER_SYNTHETIC
        if receipt['tier'] != tier or receipt['sha256'] != local['sha256'] or \
                receipt['bytes'] != local['bytes']:
            raise ValueError('Provider full-byte readback not established')
        committed = dict(local, status='COMMITTED', object=path.name, provider=receipt)
        write_json_replace(receipt_path, committed)
        return dict(committed, receipt_path=str(receipt_path))

    def check(self, receipt_path):
        receipt_path = Path(receipt_path).resolve()
        receipt_path.relative_to(self.root.resolve())
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        path = receipt_path.parent / receipt['object']
        path.resolve().relative_to(self.root.resolve())
        tier = TIER_REAL if self.kind == REAL else TIER_SYNTHETIC
        if (receipt.get('status') != 'COMMITTED' or receipt.get('identity') != self.identity
                or receipt.get('execution_kind') != self.kind
                or receipt.get('sha256') != sha_path(path)
                or receipt.get('bytes') != path.stat().st_size
                or receipt.get('provider', {}).get('tier') != tier
                or receipt['provider'].get('sha256') != receipt['sha256']
                or receipt['provider'].get('bytes') != receipt['bytes']):
            raise ValueError('Committed checkpoint mismatch')
        return dict(receipt, receipt_path=str(receipt_path)), path

    def load(self, receipt_path):
        _, path = self.check(receipt_path)
        with path.open('rb') as stream:
            payload = self.serializer.load(stream)
        return self.validate(payload)

    def receipts(self):
        rows = []
        for receipt_path in sorted(self.root.glob('*.COMMITTED.json')):
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            if receipt.get('identity') != self.identity or receipt.get('execution_kind') != self.kind:
                raise ValueError('Foreign checkpoint in this directory: ' + receipt_path.name)
            rows.append(dict(receipt=receipt, receipt_path=str(receipt_path),
                             label=receipt.get('label'), step=receipt.get('step'),
                             role=receipt.get('role', 'scheduled'),
                             committed_epoch=receipt.get('provider', {}).get('observed_epoch',
                                                                             receipt_path.stat().st_mtime)))
        return rows

    def recover_incomplete(self):
        """Finish exact locally-serialized bytes; archive unprovable leftovers.

        Called only after the old owner has exited and the writer lock is held.
        A .pt with a matching .LOCAL.json is a complete optimizer boundary whose
        provider commit was interrupted: finish() retries the exact bytes and never
        runs an optimizer.  A .pt without .LOCAL.json cannot be proven and is renamed
        out of the namespace (never deleted).
        """
        recovered, orphaned = [], []
        for local_path in sorted(self.root.glob('*.LOCAL.json')):
            stem = local_path.name[:-len('.LOCAL.json')]
            path = self.root / (stem + '.pt')
            receipt = self.root / (stem + '.COMMITTED.json')
            if not path.is_file():
                continue
            if receipt.is_file():
                continue
            result = self.finish(path)
            recovered.append(dict(label=result['label'], step=result['step'],
                                  receipt_path=result['receipt_path'],
                                  sha256=result['sha256']))
        for path in sorted(self.root.glob('*.pt')):
            if path.with_suffix('.LOCAL.json').is_file() or \
                    path.with_suffix('.COMMITTED.json').is_file():
                continue
            target = path.with_name(path.name + '.orphan.' + str(time.time_ns()))
            os.replace(path, target)
            orphaned.append(dict(path=str(path), orphan=str(target),
                                 reason='no LOCAL.json; not provable'))
        for path in sorted(self.root.glob('*.pending')):
            target = path.with_name(path.name + '.orphan.' + str(time.time_ns()))
            os.replace(path, target)
            orphaned.append(dict(path=str(path), orphan=str(target),
                                 reason='partial temp write'))
        return dict(recovered=recovered, orphaned=orphaned)

    def latest(self):
        rows = self.receipts()
        if not rows:
            return None
        row = max(rows, key=lambda item: (item['step'], item['committed_epoch']))
        receipt, path = self.check(row['receipt_path'])
        with path.open('rb') as stream:
            payload = self.serializer.load(stream)
        self.validate(payload)
        return dict(receipt=receipt, receipt_path=row['receipt_path'], path=str(path),
                    label=row['label'], step=row['step'], role=row['role'], payload=payload)

    def scheduled(self, schedule):
        wanted = set(int(step) for step in schedule)
        return [row for row in self.receipts()
                if row['role'] == 'scheduled' and row['step'] in wanted
                and (row['label'] or '').startswith('step')]
