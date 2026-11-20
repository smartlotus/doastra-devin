"""One bounded Drive roundtrip of the already accepted qualification split.

No model calls, formal checkpoints, successor admission or upload retries.
Run prepare on the host, then publish in the existing Ubuntu CLI environment.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import os
import signal
import tarfile
import time

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha
from .host_commit import PARENT

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT/'reports/b1_remaining_kaggle_20261025'
WORK = ROOT/'.runtime/b1_remaining_kaggle_20261025/provider_fixture001'
ARCHIVE_SHA = '1ca15cd579bee61cabf0663f262beb52f1de4478133eb810d44f3d623e45cd75'
SPLIT_SHA = '7367c96c63c5f86fdf1351b4225bc315c099066c7162b5bfd506833a7340784e'
SPLIT_BYTES = 145507185
GENERATION = 'b1-crosskernel-qualification-split001'


def prepare():
    accepted = read(REPORT/'QUALIFICATION_ACCEPTANCE_001.json')
    if (accepted['status'] != 'GPU_CROSS_PROCESS_EVIDENCE_ACCEPTED_NOT_FORMAL_OR_PROVIDER_ADMISSION'
            or accepted['provider_identity']['kernel_id'] != 140710099
            or accepted['optimizer_calls'] != 3):
        raise ValueError('Original GPU qualification required')
    archive = REPORT/'qualification_output001/b1_remaining_qual001/continuous.tar'
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError('Original complete archive differs')
    WORK.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive) as source:
        member = source.getmember('result/split.pt')
        if not member.isfile() or member.size != SPLIT_BYTES:
            raise ValueError('Original split member differs')
        with source.extractfile(member) as src, (WORK/'split.pt').open('xb') as dest:
            while block := src.read(1024**2):
                dest.write(block)
    if sha(WORK/'split.pt') != SPLIT_SHA:
        raise ValueError('Extracted split differs')
    atomic(REPORT/'PROVIDER_FIXTURE_PLAN_001.json', dict(
        scope='B1_SPLIT_PROVIDER_ROUNDTRIP001', generation=GENERATION,
        original_kernel_id=140710099, original_version=1,
        original_archive_sha256=ARCHIVE_SHA, split_sha256=SPLIT_SHA,
        split_bytes=SPLIT_BYTES, parent_id=PARENT, max_seconds=600,
        upload_attempts=1, automatic_replay=False, model_calls=0,
        formal_updates=0, cross_kernel_verified=False,
        acceptance_sha256=sha(REPORT/'QUALIFICATION_ACCEPTANCE_001.json'),
        executable_sha256=sha(Path(__file__)),
        authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'))


def publish():
    if os.name != 'posix':
        raise ValueError('Use existing Ubuntu-24.04 project CLI environment')
    plan = read(REPORT/'PROVIDER_FIXTURE_PLAN_001.json')
    if (plan['executable_sha256'] != sha(Path(__file__))
            or plan['acceptance_sha256'] != sha(REPORT/'QUALIFICATION_ACCEPTANCE_001.json')
            or sha(WORK/'split.pt') != SPLIT_SHA
            or (WORK/'split.pt').stat().st_size != SPLIT_BYTES
            or plan['generation'] != GENERATION or plan['max_seconds'] != 600):
        raise ValueError('Frozen fixture identity differs')
    # Exclusive durable attempt precedes all remote actions; ambiguous writes
    # retain the original Store stable-ID journal and are never replayed here.
    attempt = WORK/'attempt'
    attempt.mkdir(exist_ok=False)
    started = time.monotonic()
    atomic(attempt/'INTENT.json', plan)
    def deadline(*unused):
        raise TimeoutError('Fixture deadline; reconcile original provider journal')
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, 600)
    os.umask(0o077)
    try:
        from research.pusht_formal_act_20261024.runtime_assets.drive_transport import (
            DriveAPI, LocalAuth, Store, API,
        )
        api = DriveAPI(LocalAuth())
        # Reuse the original credential owner but isolate this engineering
        # fixture's journals from historical scientific checkpoint state.
        store = Store(api, private=attempt/'private')
        namespace = dict(schema='doastra.drive.namespace.v1', line='b1',
            parent_id=PARENT, app_property_key='doastra_line', app_property_value='b1')
        store.bind_namespace(namespace, 'b1')
        response = api.request('GET', API+'about', params={'fields':'storageQuota'})
        try:
            quota = response.json()['storageQuota']
        finally:
            response.close()
        if 'limit' in quota and int(quota['limit'])-int(quota.get('usage', 0)) < SPLIT_BYTES:
            raise ValueError('Insufficient Drive capacity; no upload')
        receipt = store.put(WORK/'split.pt', 'b1', GENERATION, SPLIT_SHA, SPLIT_BYTES)
        atomic(attempt/'PROVIDER_COMMIT.json', receipt)
        # A second independent GET saves the actual bytes needed by a future
        # cross-kernel fixture; Store.put already performed its own full GET.
        pending = WORK/'provider_readback.pt.pending'
        with pending.open('xb') as stream:
            count = api.verify_bytes(receipt['file_id'], SPLIT_SHA, SPLIT_BYTES, stream)
            stream.flush(); os.fsync(stream.fileno())
        if count != SPLIT_BYTES or sha(pending) != SPLIT_SHA:
            raise ValueError('Independent provider readback differs')
        os.link(pending, WORK/'provider_readback.pt')
        result = dict(status='ACTUAL_SPLIT_PROVIDER_ROUNDTRIP_PASS_NOT_CROSS_KERNEL',
            observed_utc=datetime.now(timezone.utc).isoformat(), provider=receipt,
            source_sha256=SPLIT_SHA, bytes=count, elapsed_s=time.monotonic()-started,
            plan_sha256=sha(REPORT/'PROVIDER_FIXTURE_PLAN_001.json'),
            model_calls=0, formal_updates=0, cross_kernel_verified=False,
            formal_segment_controller_admitted=False)
        atomic(REPORT/'PROVIDER_FIXTURE_RESULT_001.json', result)
        print(result['status'])
    except BaseException as error:
        atomic(attempt/'FAILED.json', dict(status='RECONCILE_ORIGINAL_ATTEMPT_NO_REPLAY',
            error_type=type(error).__name__, elapsed_s=time.monotonic()-started))
        print(type(error).__name__)
        raise SystemExit(1) from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'publish'))
    action = parser.parse_args().action
    prepare() if action == 'prepare' else publish()
