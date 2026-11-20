"""Bounded ACT continuation through the exact next frozen unit until the queue closes."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from common import (
    DNS, HERE, ROOT, SDK, acceptance_chain, acceptance_path, case, lock, observer, output,
    prepared, proof, put, read, reference, require_running_allowed, transaction,
)
from collect import IncompleteMember, TERMINAL, collect, inventory_path


def emit(status, **detail):
    print(json.dumps(dict(status=status, observed_epoch=time.time(), **detail)), flush=True)


def provider_call(operation, revision, timeout=180):
    command = [str(SDK), '-B', str(DNS), str(HERE / 'provider.py'), operation, str(revision)]
    return subprocess.run(command, cwd=ROOT, capture_output=True, timeout=timeout)


def observed_snapshot(revision, *, refresh=False):
    path = inventory_path(revision)
    old_identity = None
    if refresh and path.exists():
        prior = read(path)
        old_identity = prior['identity']
        path.rename(path.with_name(f'DOWNLOAD_INVENTORY.{time.time_ns()}.private.json'))
    result = provider_call('snapshot', revision)
    if result.returncode:
        folder = observer(revision) / 'private'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'snapshot_failure_{time.time_ns()}.stderr.private').write_bytes(result.stderr)
        return None
    value = json.loads(result.stdout.decode().splitlines()[-1])
    saved = read(transaction(revision) / 'SAVE_RESPONSE.json')
    assert (value['ref'], value['kernel_id'], value['version']) == (reference(revision), saved['kernelId'], 1)
    if old_identity:
        # The refresh must address the same immutable terminal original.
        new = read(path)
        for key in ('ref', 'kernel_id', 'version', 'provider_status', 'source_binding',
                    'source_sha256', 'frozen_notebook'):
            assert new['identity'][key] == old_identity[key], key
        assert sorted(e['name'] for e in prior['entries']) == sorted(e['name'] for e in new['entries'])
    return value


def wait_terminal(revision):
    deadline = time.monotonic() + 3000
    last = None
    delay = 45
    while time.monotonic() < deadline:
        try:
            value = observed_snapshot(revision)
        except subprocess.TimeoutExpired:
            value = None
        state = value['provider_status'] if value else 'READ_ERROR'
        if state != last:
            emit('PROVIDER_OBSERVATION', revision=revision, state=state)
            delay = 45
        if state in TERMINAL:
            return
        time.sleep(min(delay, max(0, deadline - time.monotonic())))
        last = state
        delay = min(delay + 15, 150)
    raise RuntimeError('Observation deadline without terminal identity; reconcile same Save')


def finish_cloud(revision):
    """Accept the exact saved run without downloading its raw archive."""
    from accept_cloud import accept
    import requests

    if acceptance_path(revision).is_file():
        return read(acceptance_path(revision))
    wait_terminal(revision)
    for attempt in range(3):
        try:
            if not inventory_path(revision).exists():
                assert observed_snapshot(revision), 'Exact terminal inventory unavailable'
            elif attempt:
                assert observed_snapshot(revision, refresh=True), 'Exact terminal inventory refresh failed'
            return accept(revision)
        except (requests.RequestException, subprocess.TimeoutExpired) as exc:
            emit('COLLECTION_READ_INTERRUPTED', revision=revision, attempt=attempt + 1,
                 error_type=type(exc).__name__, same_save=True)
            if attempt == 2:
                raise
            time.sleep(20 * (attempt + 1))


def finish(revision):
    if (HERE / 'CLOUD_FIRST').is_file():
        return finish_cloud(revision)
    out = output(revision)
    if not (out / 'ROOT_COLLECTION.json').is_file():
        wait_terminal(revision)
        import requests
        for attempt in range(3):
            try:
                if not inventory_path(revision).exists():
                    assert observed_snapshot(revision), 'Exact terminal inventory unavailable'
                elif attempt:
                    assert observed_snapshot(revision, refresh=True), 'Exact terminal inventory refresh failed'
                collect(revision)
                break
            except (IncompleteMember, requests.RequestException, subprocess.TimeoutExpired) as exc:
                emit('COLLECTION_READ_INTERRUPTED', revision=revision, attempt=attempt + 1,
                     error_type=type(exc).__name__, same_save=True)
                if attempt == 2:
                    raise
                time.sleep(20 * (attempt + 1))
    command = [sys.executable, '-B', str(HERE / 'provider.py'), 'accept', str(revision), '--output', str(out)]
    subprocess.run(command, cwd=ROOT, check=True, timeout=900)
    return read(acceptance_path(revision))


def prepare_case(revision):
    for operation, receipt in (('make', 'FREEZE.json'), ('fixture', 'VERIFICATION.json')):
        if not (prepared(revision) / receipt).is_file():
            command = [sys.executable, '-B', str(HERE / 'prepare.py'), operation, str(revision)]
            subprocess.run(command, cwd=ROOT, check=True, timeout=1800)
    from prepare import check
    check(revision)


def saved_case(revision, deadline):
    tx = transaction(revision)
    response = tx / 'SAVE_RESPONSE.json'
    while not response.exists():
        require_running_allowed(revision)
        assert not tx.parent.exists(), 'Save intent without receipt: reconcile exact existing transaction'
        result = provider_call('save', revision, timeout=600)
        if result.returncode == 23:
            quota = json.loads(result.stdout.decode().splitlines()[-1])
            assert quota['status'] == 'GPU_QUOTA_INSUFFICIENT'
            refresh = quota.get('next_refresh')
            emit('QUOTA_WAIT', revision=revision, seconds_available=quota['available_seconds'],
                 next_refresh=refresh, provider_mutations=0)
            if not refresh:
                return False
            reset = datetime.datetime.fromisoformat(refresh.replace('Z', '+00:00')).timestamp()
            until = reset - time.time() + 60
            if not 0 < until < deadline - time.monotonic():
                return False
            # The quota window is provider evidence. No VM is started while waiting.
            end = time.monotonic() + until
            while time.monotonic() < end:
                require_running_allowed(revision)
                time.sleep(min(300, max(0, end - time.monotonic())))
            continue
        if result.returncode:
            folder = observer(revision) / 'private'
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f'save_failure_{time.time_ns()}.stderr.private').write_bytes(result.stderr)
            raise RuntimeError('Save did not return success; inspect exact transaction before proceeding')
        print(result.stdout.decode().strip(), flush=True)
    saved = read(response)
    assert saved['kernelId'] and saved['versionNumber'] == 1
    assert saved['ref'].removeprefix('/code/') == reference(revision)
    assert not any(v for k, v in saved.items() if k.startswith('invalid'))
    return True


def adopt_034():
    """Wait for the existing ACT034 observer; that observer remains the only collector."""
    import psutil

    revision = 34
    launch = read(observer(revision) / 'LAUNCH.json')
    saved = read(transaction(revision) / 'SAVE_RESPONSE.json')
    assert saved['kernelId'] and saved['versionNumber'] == 1
    assert saved['ref'].removeprefix('/code/') == reference(revision)
    out = Path(launch['output']).resolve()
    assert out == output(revision).resolve()
    try:
        process = psutil.Process(launch['pid'])
        same = abs(process.create_time() - launch['create_time']) < .01
        if same:
            emit('WAITING_FOR_EXISTING_OBSERVER', revision=revision, pid=process.pid,
                 create_time=process.create_time(), kernel_id=saved['kernelId'])
            process.wait(timeout=4200)
    except psutil.NoSuchProcess:
        pass
    assert (out / 'ROOT_COLLECTION.json').is_file(), 'Existing ACT034 observer needs exact collection reconciliation'
    if not acceptance_path(revision).exists():
        subprocess.run([sys.executable, '-B', str(case(revision) / 'provider034.py'),
                        'accept', '--output', str(out)], cwd=ROOT, check=True, timeout=900)
    from science import analyze
    analyze(revision)
    partition = read(acceptance_path(revision))['formal_partition_after']
    emit('BATCH_ACCEPTED', revision=revision, partition=partition,
         sha256=proof(acceptance_path(revision))['sha256'])


def run(start, max_batches, wall_seconds, adopt_previous=False):
    assert 35 <= start < 380 and 1 <= max_batches <= 351 and 0 < wall_seconds <= 172800
    deadline = time.monotonic() + wall_seconds
    with lock(HERE / '.act_chain.lock'):
        if adopt_previous:
            assert start == 35
            if not acceptance_path(34).is_file():
                adopt_034()
        last_accepted, prior = acceptance_chain(start - 1)[-1]
        for revision in range(start, start + max_batches):
            before = prior['formal_partition_after']
            if before['known_unexecuted'] == 0:
                break
            if time.monotonic() >= deadline:
                emit('HOST_WINDOW_FINISHED', last_accepted=revision - 1, partition=before)
                return
            require_running_allowed(revision)
            if acceptance_path(revision).is_file():
                last_accepted, prior = acceptance_chain(revision)[-1]
                continue
            prepare_case(revision)
            if not saved_case(revision, deadline):
                return
            prior = finish(revision)
            last_accepted = revision
            after = prior['formal_partition_after']
            assert after['accepted'] > before['accepted'] and after['unknown_no_replay'] == 2
            emit('BATCH_ACCEPTED', revision=revision, partition=after,
                 acceptance=str(acceptance_path(revision)), sha256=proof(acceptance_path(revision))['sha256'])
            from science import analyze
            analyze(revision)
        partition = prior['formal_partition_after']
        if partition == dict(accepted=382, unknown_no_replay=2, known_unexecuted=0):
            from closeout import ACT, audit
            closure = ACT / 'ACT_EXECUTABLE_CLOSEOUT.json'
            result = audit(last_accepted)
            assert result['partition'] == partition
            if closure.exists():
                assert read(closure) == result
            else:
                put(closure, result)
            emit('EXECUTABLE_ACT_QUEUE_CLOSED', partition=partition, audit=proof(closure),
                 confirmatory_statistics_allowed=False)
        else:
            emit('FINITE_CHAIN_BOUNDARY', partition=partition)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--max-batches', type=int, required=True)
    parser.add_argument('--wall-seconds', type=int, required=True)
    parser.add_argument('--adopt-034', action='store_true')
    args = parser.parse_args()
    try:
        run(args.start, args.max_batches, args.wall_seconds, args.adopt_034)
    except Exception as exc:
        emit('CHAIN_STOPPED_RECONCILE', error_type=type(exc).__name__, reason=str(exc))
        raise


if __name__ == '__main__':
    main()
