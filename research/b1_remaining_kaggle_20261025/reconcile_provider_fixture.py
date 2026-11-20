"""One explicit same-session continuation after provider confirms a prefix.

Retains the original file ID, generation and 600-second wall-clock deadline.
No new upload session, resetting budget, or replaying model operations.
"""
import os
import signal
import time
from pathlib import Path
from .provider_fixture import WORK, REPORT, SPLIT_SHA, SPLIT_BYTES, GENERATION, PARENT
from research.pusht_formal_act_20261024.portable_unit.manifest import read, atomic, sha


def main():
    from research.pusht_formal_act_20261024.runtime_assets.drive_transport import Store, DriveAPI, LocalAuth
    attempt = WORK/'attempt'
    plan = read(attempt/'INTENT.json')
    reconciliation = read(REPORT/'PROVIDER_FIXTURE_RECONCILIATION_001.json')
    journal = attempt/'private/uploads'/('b1-'+GENERATION+'.json')
    saved = read(journal)
    if (plan != read(REPORT/'PROVIDER_FIXTURE_PLAN_001.json')
            or plan['executable_sha256'] != sha(Path(__file__).with_name('provider_fixture.py'))
            or sha(WORK/'split.pt') != SPLIT_SHA
            or reconciliation['http_status'] != 308
            or reconciliation['range'] != 'bytes=0-1048575'
            or saved['file_id'] != reconciliation['file_id']
            or saved['status'] != 'CHUNK_IN_FLIGHT' or saved['offset'] != 0
            or saved['sha256'] != SPLIT_SHA or saved['bytes'] != SPLIT_BYTES
            or saved['parent'] != PARENT or saved['generation'] != GENERATION
            or not saved.get('upload_url')):
        raise ValueError('Exact confirmed original partial session required')
    remaining = (attempt/'INTENT.json').stat().st_mtime + 600 - time.time()
    if remaining <= 0:
        raise ValueError('Original finite wall-clock budget exhausted')
    atomic(attempt/'RESUME_CONFIRMED_PREFIX.json', dict(
        status='EXPLICIT_EXISTING_SESSION_CONTINUATION', file_id=saved['file_id'],
        confirmed_bytes=1048576, remaining_seconds=remaining, new_sessions_allowed=0))
    def deadline(*unused):
        raise TimeoutError('Original transfer deadline exhausted')
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        api = DriveAPI(LocalAuth())
        store = Store(api, private=attempt/'private')
        # Store re-queries this exact existing session and sends only bytes after
        # the provider-confirmed prefix. It cannot create a new ID on this path.
        receipt = store.put(WORK/'split.pt', 'b1', GENERATION, SPLIT_SHA, SPLIT_BYTES)
        if receipt['file_id'] != saved['file_id']:
            raise ValueError('Provider object identity changed')
        atomic(attempt/'PROVIDER_COMMIT.json', receipt)
        pending = WORK/'provider_readback.pt.pending'
        with pending.open('xb') as stream:
            count = api.verify_bytes(receipt['file_id'], SPLIT_SHA, SPLIT_BYTES, stream)
            stream.flush(); os.fsync(stream.fileno())
        if count != SPLIT_BYTES or sha(pending) != SPLIT_SHA:
            raise ValueError('Independent provider bytes differ')
        os.link(pending, WORK/'provider_readback.pt')
        atomic(REPORT/'PROVIDER_FIXTURE_RESULT_001.json', dict(
            status='ACTUAL_SPLIT_PROVIDER_ROUNDTRIP_PASS_NOT_CROSS_KERNEL',
            provider=receipt, bytes=count, source_sha256=SPLIT_SHA,
            model_calls=0, formal_updates=0, cross_kernel_verified=False,
            formal_segment_controller_admitted=False,
            confirmed_prefix_continuation=True))
        print('ACTUAL_SPLIT_PROVIDER_ROUNDTRIP_PASS_NOT_CROSS_KERNEL')
    except BaseException as error:
        atomic(attempt/'RESUME_FAILED.json', dict(error_type=type(error).__name__,
            status='RECONCILE_ORIGINAL_SESSION_NO_FURTHER_AUTOMATIC_CONTINUATION'))
        print(type(error).__name__)
        raise SystemExit(1) from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
