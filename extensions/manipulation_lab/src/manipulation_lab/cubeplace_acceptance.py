"""Verify CP1 evidence before admitting the four registered training jobs."""
import numpy as np

from .storage import digest, file_hash, inside, read_json


def verify_cp1(run, freeze):
    run, freeze = inside(run), inside(freeze)
    envelope = read_json(freeze)
    if digest(envelope['payload']) != envelope['sha256']:
        raise ValueError('Initial-state freeze checksum mismatch')
    manifest = read_json(run / 'manifest.json')
    contract = manifest['identity']
    if digest(contract) != manifest['identity_hash'] or contract['freeze_sha256'] != file_hash(freeze):
        raise ValueError('CP1 identity/freeze mismatch')
    if file_hash(run / 'source.zip') != manifest['source_archive_sha256']:
        raise ValueError('CP1 frozen source archive changed')
    expected = [[row['id'], mode] for row in envelope['payload']['CP1'] for mode in ('expert', 'replay')]
    if contract['jobs'] != expected or len(expected) != 8:
        raise ValueError('CP1 schedule differs from four registered original train cases')
    root = run / 'units'
    if not root.exists() or {p.name for p in root.iterdir()} != {f'{i:03d}' for i in range(8)}:
        raise ValueError('CP1 must contain exactly eight complete committed units')
    receipts = []
    for index, (episode, mode) in enumerate(expected):
        unit = root / f'{index:03d}'
        row = read_json(unit / 'receipt.json')
        if (row['identity'], row['index'], row['episode'], row['mode']) != (manifest['identity_hash'], index, episode, mode):
            raise ValueError('CP1 unit identity/schedule mismatch')
        if not row['passed'] or not row['success'] or not 0 <= row['max_target_error_m'] <= 1e-6:
            raise ValueError('CP1 material or causal target check failed')
        trace = unit / 'trace.npz'
        if file_hash(trace) != row['trace_sha256']:
            raise ValueError('CP1 trace checksum mismatch')
        from .specs import SuccessTracker, TaskSpec, Truth
        tracker = SuccessTracker(TaskSpec(**envelope['payload']['task_spec']))
        with np.load(trace, allow_pickle=False) as blob:
            n = row['steps']
            if blob['action'].shape != (n, 4) or blob['observation.state'].shape != (n + 1, 6):
                raise ValueError('CP1 trace time alignment mismatch')
            for field in Truth.__dataclass_fields__:
                if len(blob[field]) != n + 1 or not np.isfinite(blob[field]).all():
                    raise ValueError('Invalid CP1 truth trajectory')
            for t in range(1, n + 1):
                tracker.update(Truth(**{field: blob[field][t] for field in Truth.__dataclass_fields__}))
            if not tracker.success:
                raise ValueError('CP1 success receipt contradicts raw trajectory')
        receipts.append(row)
    return {'passed': True, 'episodes': 8, 'freeze_sha256': file_hash(freeze),
            'unit_trace_sha256': [row['trace_sha256'] for row in receipts]}
