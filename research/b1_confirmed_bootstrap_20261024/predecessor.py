"""Bind the immediately preceding failed allocation without rewriting its outcome."""
from pathlib import Path
import hashlib
import json

RELATIVE = 'reports/b1_range_successor_20261024/FAILURE_RECONCILIATION_001.json'


def validate_predecessor(root, binding):
    root = Path(root).resolve()
    path = root / RELATIVE
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != binding['immediate_predecessor_sha256']:
        raise ValueError('Immediate predecessor evidence changed')
    record = json.loads(raw)
    expected = dict(
        status='HOST_FAILED_DURING_FIRST_SOURCE_PUT_ENDPOINT_NOW_ABSENT',
        endpoint='gpu-t4-s-ass1c3-1i5w066uhr3ep',
        notebook_uuid='178a2b9c-899d-47bb-bfbe-f5da04dcdd46',
        source_transfer_outcome='UNKNOWN_FIRST_PUT',
        release='UNPROVEN_NO_SUCCESSFUL_UNASSIGN_RECORD',
        allocation_consumed=1, replacements_remaining=0,
        compute_dispatch_intent_exists=False, local_compute_dispatch_attempts=0,
    )
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError('Original unknown transfer/release and consumed allocation must remain preserved')
    run = Path(binding['run_dir']).resolve()
    run.relative_to(root)
    for relative in ('reports/b1_range_successor_20261024', 'reports/b1_formal30_20261024'):
        if run == root / relative or (root / relative) in run.parents:
            raise ValueError('New allocation cannot reopen a predecessor run')
    return record
