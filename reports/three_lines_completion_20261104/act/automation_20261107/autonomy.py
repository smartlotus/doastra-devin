"""One bounded owner for the remaining ACT queue and final result delivery."""
import errno
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import controller
from common import (
    ACT, HERE, OUTPUTS, ROOT, acceptance_chain, acceptance_path, lock, observer,
    output, prepared, proof, put, read, require_running_allowed, transaction,
)

MAX_WALL_SECONDS = 7 * 24 * 3600
DISK_RESERVE = 2_000_000_000


class RetryableRead(RuntimeError):
    pass


def latest():
    paths = list(ACT.glob('continuation*/ACCEPTANCE[0-9][0-9][0-9].json'))
    revision = max(int(path.stem[-3:]) for path in paths)
    return revision, acceptance_chain(revision)[-1][1]


def remaining_time(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('Finite automatic queue window expired')
    return remaining


def backoff(revision, deadline, status, delay=120):
    controller.emit(status, revision=revision, retry_in_seconds=delay)
    end = time.monotonic() + min(delay, remaining_time(deadline))
    while time.monotonic() < end:
        require_running_allowed(revision)
        time.sleep(min(10, end - time.monotonic()))


def host_call(command, revision, stage, timeout=1800):
    folder = observer(revision) / 'private'
    folder.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        (folder / f'{stage}_{time.time_ns()}.stderr.private').write_bytes(exc.stderr or b'')
        raise RetryableRead(stage) from exc
    if result.returncode:
        stamp = str(time.time_ns())
        (folder / f'{stage}_{stamp}.stderr.private').write_bytes(result.stderr)
        text = result.stderr.decode('utf8', errors='replace')
        if any(token in text for token in (
                'requests.exceptions.', 'ConnectionError', 'ReadTimeout', 'TimeoutExpired',
                'No space left on device', 'WinError 112', 'WinError 21')):
            raise RetryableRead(stage)
        raise RuntimeError(f'{stage} failed. Inspect {folder} for the preserved error')
    return result


def ensure_inputs(revision, deadline):
    from prepare import ROUTES, bindings

    while True:
        require_running_allowed(revision)
        try:
            if not OUTPUTS.parent.is_dir() or not OUTPUTS.is_dir():
                backoff(revision, deadline, 'WAITING_FOR_EVIDENCE_VOLUME')
                continue
            if shutil.disk_usage(OUTPUTS).free < DISK_RESERVE:
                backoff(revision, deadline, 'WAITING_FOR_EVIDENCE_SPACE')
                continue
            if shutil.disk_usage(ROOT).free < 64_000_000:
                backoff(revision, deadline, 'WAITING_FOR_METADATA_SPACE')
                continue
            records, _, anchor, recent, _, _ = bindings(revision)
            records = dict(records)
            for prior in recent:
                record = records[prior]
                home = Path(record['source_output_root'])
                names = list(ROUTES.values())
                if anchor and prior == anchor['revision']:
                    from common import HISTORY_NAME
                    names.append('../' + HISTORY_NAME)
                missing = False
                for name in names:
                    member = home / name
                    if not member.is_file():
                        missing = True
                        break
                    key = (home.name + '/' + name) if not name.startswith('../') else name[3:]
                    assert proof(member) == record['raw_files'][key], f'Accepted input changed: {member}'
                if missing:
                    controller.emit('RESTORING_ACCEPTED_INPUT', revision=revision, source_revision=prior)
                    host_call([sys.executable, '-B', str(HERE / 'restore_accepted.py'), str(prior)],
                              revision, 'restore_accepted')
            from common import RECOVERY
            base = RECOVERY.parent / 'formal_frontier002/prepared_formal015/flat_input'
            if not all((base / name).is_file() for name in ('PACKET.json', 'ACT_FRONTIER_PACKET.tar.bin')):
                host_call([sys.executable, '-B', str(HERE / 'restore_input015.py')], revision, 'restore_input015')
            return
        except RetryableRead:
            backoff(revision, deadline, 'INPUT_RECOVERY_READ_WAIT')
        except OSError as exc:
            if exc.errno not in (errno.ENOSPC, errno.ENOENT) and getattr(exc, 'winerror', None) not in (3, 21, 112):
                raise
            backoff(revision, deadline, 'EVIDENCE_STORAGE_WAIT')


def prepare_once(revision, deadline):
    ensure_inputs(revision, deadline)
    package = prepared(revision)
    freeze = package / 'FREEZE.json'
    if package.exists():
        try:
            read(freeze)
        except (FileNotFoundError, json.JSONDecodeError):
            assert not transaction(revision).parent.exists(), 'Submitted package needs exact reconciliation'
            from common import RECOVERY, reference
            import hashlib
            claim = RECOVERY / 'save_claims' / (hashlib.sha256(reference(revision).encode()).hexdigest() + '.json')
            assert not claim.exists(), 'Claimed package needs exact reconciliation'
            kept = package.with_name(f'prepared_interrupted_{time.time_ns()}')
            package.rename(kept)
            controller.emit('UNSUBMITTED_PARTIAL_PACKAGE_PRESERVED', revision=revision, path=str(kept))
    for operation, receipt in (('make', 'FREEZE.json'), ('fixture', 'VERIFICATION.json')):
        while not (package / receipt).is_file():
            require_running_allowed(revision)
            try:
                controller.emit('PREPARING_BATCH', revision=revision, operation=operation)
                host_call([sys.executable, '-B', str(HERE / 'prepare.py'), operation, str(revision)],
                          revision, operation)
            except RetryableRead:
                backoff(revision, deadline, 'PREPARATION_STORAGE_WAIT')
                ensure_inputs(revision, deadline)
                if operation == 'make':
                    return False
    from prepare import check
    check(revision)
    controller.emit('BATCH_PREFLIGHT_PASSED', revision=revision)
    return True


def prepare_case(revision, deadline):
    while not prepare_once(revision, deadline):
        remaining_time(deadline)


def submit(revision, deadline):
    tx = transaction(revision)
    while not (tx / 'SAVE_RESPONSE.json').is_file():
        require_running_allowed(revision)
        if (tx / 'SAVE_ATTEMPT.json').exists():
            raise RuntimeError('Save identity is uncertain. Preserve the attempt and reconcile the same ref')
        operation = 'save-resume' if tx.parent.exists() else 'save'
        try:
            result = controller.provider_call(operation, revision, timeout=600)
        except subprocess.TimeoutExpired:
            if (tx / 'SAVE_ATTEMPT.json').exists():
                raise RuntimeError('Save timed out after the send boundary. Reconcile the same ref') from None
            backoff(revision, deadline, 'PRE_SEND_NETWORK_WAIT')
            continue
        if result.returncode == 23:
            quota = json.loads(result.stdout.decode().splitlines()[-1])
            assert quota['status'] == 'GPU_QUOTA_INSUFFICIENT'
            controller.emit('GPU_QUOTA_WAIT', revision=revision,
                            seconds_available=quota['available_seconds'],
                            next_refresh=quota.get('next_refresh'))
            backoff(revision, deadline, 'WAITING_FOR_GPU_QUOTA', delay=300)
            continue
        if result.returncode:
            folder = observer(revision) / 'private'
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f'save_failure_{time.time_ns()}.stderr.private').write_bytes(result.stderr)
            if (tx / 'SAVE_ATTEMPT.json').exists():
                raise RuntimeError('Save failed after the send boundary. Reconcile the same ref')
            error = result.stderr.decode('utf8', errors='replace')
            if not any(token in error for token in ('requests.exceptions.', 'ConnectionError', 'TimeoutExpired')):
                raise RuntimeError(f'Pre-send validation failed. Inspect {folder}')
            backoff(revision, deadline, 'PRE_SEND_NETWORK_WAIT')
            continue
        print(result.stdout.decode().strip(), flush=True)
    saved = read(tx / 'SAVE_RESPONSE.json')
    from common import reference
    assert saved['kernelId'] and saved['versionNumber'] == 1
    assert saved['ref'].removeprefix('/code/') == reference(revision)
    assert not any(value for key, value in saved.items() if key.startswith('invalid'))


def finish(revision, deadline):
    import requests
    while True:
        try:
            if acceptance_path(revision).is_file():
                return acceptance_chain(revision)[-1][1]
            # Reuse the existing source-bound observer, resumable collector and verifier.
            return controller.finish(revision)
        except (requests.RequestException, controller.IncompleteMember, subprocess.TimeoutExpired):
            backoff(revision, deadline, 'TERMINAL_COLLECTION_NETWORK_WAIT')
        except OSError as exc:
            if exc.errno not in (errno.ENOSPC, errno.ENOENT) and getattr(exc, 'winerror', None) not in (3, 21, 112):
                raise
            backoff(revision, deadline, 'TERMINAL_COLLECTION_STORAGE_WAIT')
        except RuntimeError as exc:
            if str(exc) != 'Observation deadline without terminal identity; reconcile same Save':
                raise
            backoff(revision, deadline, 'SAME_SAVE_OBSERVATION_WAIT')
        except AssertionError as exc:
            if str(exc) not in ('Exact terminal inventory unavailable',
                                'Exact terminal inventory refresh failed',
                                'ACT collection deadline'):
                raise
            backoff(revision, deadline, 'SAME_SAVE_COLLECTION_READ_WAIT')


def run(wall_seconds=MAX_WALL_SECONDS):
    assert 0 < wall_seconds <= MAX_WALL_SECONDS
    deadline = time.monotonic() + wall_seconds
    with lock(HERE / '.act_chain.lock'):
        last, prior = latest()
        controller.emit('AUTOMATIC_ACT_QUEUE_STARTED', last_accepted=last,
                        partition=prior['formal_partition_after'], wall_seconds=wall_seconds)
        # At least one new accepted unit per batch gives a finite iteration bound.
        for _ in range(prior['formal_partition_after']['known_unexecuted']):
            if prior['formal_partition_after']['known_unexecuted'] == 0:
                break
            revision = last + 1
            remaining_time(deadline)
            require_running_allowed(revision)
            prepare_case(revision, deadline)
            submit(revision, deadline)
            prior = finish(revision, deadline)
            last = revision
            from science import analyze
            analyze(revision)
            controller.emit('BATCH_ACCEPTED', revision=revision,
                            partition=prior['formal_partition_after'],
                            acceptance=str(acceptance_path(revision)),
                            sha256=proof(acceptance_path(revision))['sha256'])
        assert prior['formal_partition_after'] == dict(accepted=382, unknown_no_replay=2, known_unexecuted=0)
        from finalize import finalize
        while True:
            try:
                result = finalize(last)
                break
            except OSError as exc:
                if exc.errno not in (errno.ENOSPC, errno.ENOENT) and getattr(exc, 'winerror', None) not in (3, 21, 112):
                    raise
                backoff(last + 1, deadline, 'FINAL_DELIVERY_STORAGE_WAIT')
        controller.emit('ACT_QUEUE_COMPLETE', last_accepted=last, delivery=result)
