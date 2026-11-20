"""Observe and accept registered A03 shards in order within one bounded session."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import os
import time

import operate_a02_native_runtime as runtime


TRANSFER_WAIT = {'CLOUD_TRANSFER_EVENT_PENDING', 'queued', 'in_progress', 'waiting', 'requested', 'pending'}


def event(status, **fields):
    print(json.dumps(dict(status=status, observed_utc=datetime.now(timezone.utc).isoformat(),
                          automatic_replay=False, **fields)), flush=True)


def delay(deadline):
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise TimeoutError('Observation window expired; reconcile the same run')
    time.sleep(min(60, remaining))


def read_with_retries(action, deadline):
    """Only retry transport failures in read operations within the existing window."""
    from requests.exceptions import ConnectionError, HTTPError, Timeout

    while True:
        try:
            return action()
        except (ConnectionError, HTTPError, Timeout) as error:
            if isinstance(error, HTTPError) and getattr(error.response, 'status_code', None) not in (429, 502, 503, 504):
                raise
            event('READ_TRANSPORT_WAIT', error_type=type(error).__name__)
            delay(deadline)


def check_quota(api, seconds):
    from research.kaggle_adapter_20261024.account import normalized_quota

    with api.build_kaggle_client() as client:
        quota = normalized_quota(client.kernels.kernels_api_client.get_accelerator_quota_statistics())['gpuQuota']
    total, used, reserved = (float(quota[key].removesuffix('s')) for key in
                             ('totalTimeAllowed', 'timeUsed', 'timeReserved'))
    if total-used-reserved < seconds:
        raise RuntimeError('Provider GPU time is below the registered session cap')


def observe_compute(api, operator, deadline):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    readback = operator.FOLDER/'READBACK.json'
    if readback.exists():
        return runtime.read(readback)
    prior = None
    while True:
        status = read_with_retries(lambda: sdk_read(api, 'get_kernel_session_status',
            operator.request(ApiGetKernelSessionStatusRequest)), deadline).status.name
        if status != prior:
            saved = runtime.read(operator.FOLDER/'SAVE_RESPONSE.json')
            event(status, run_id=operator.RUN_ID, kernel_id=saved['kernelId'], version=saved['versionNumber'])
            prior = status
        if status in runtime.TERMINAL:
            with operator.publisher.writer(operator.PUBLISH):
                return read_with_retries(lambda: operator.observe(api), deadline)
        delay(deadline)


def accept_archive(operator, source_commit, deadline):
    acceptance = operator.PUBLISH/'ACCEPTANCE.json'
    if acceptance.exists():
        return runtime.read(acceptance)
    with operator.publisher.writer(operator.PUBLISH):
        if not (operator.PUBLISH/'TRANSFER_ATTEMPT.json').exists():
            attempt = operator.publisher.dispatch(source_commit, folder=operator.PUBLISH, bound=operator.binding())
            event('TRANSFER_DISPATCHED', run_id=operator.RUN_ID, drive_file_id=attempt['drive_file_id'])
    previous = None
    while True:
        with operator.publisher.writer(operator.PUBLISH):
            value = operator.publisher.observe(folder=operator.PUBLISH, bound=operator.binding(),
                accept=operator.accept, compact_name=operator.RESULT)
        status = value['status']
        if status != previous:
            event(status, run_id=operator.RUN_ID, github_run=value.get('github_run'), archive=value.get('archive'))
            previous = status
        if status not in TRANSFER_WAIT:
            if not acceptance.exists():
                raise RuntimeError('Reconcile the same Drive object and hosted transfer')
            return runtime.read(acceptance)
        delay(deadline)


def follow(api, first, through, contract_id, source_commit, seconds):
    import freeze_a03_matrix as freezer
    import operate_a03_matrix as operator

    deadline = time.monotonic()+seconds
    contract = runtime.read(freezer.ROOT/'CONTRACT.json')
    if contract['contract_id'] != contract_id or freezer.canonical(
            {key: value for key, value in contract.items() if key != 'contract_id'}) != contract_id:
        raise ValueError('Exact registered A03 contract is required')
    for shard in range(first, through+1):
        if time.monotonic() >= deadline:
            raise TimeoutError('Observation window expired before the next shard')
        os.environ['AB_A_MATRIX_SHARD'] = str(shard)
        freezer = importlib.reload(freezer)
        operator = importlib.reload(operator)
        publisher = operator.publisher
        publisher.allowed(operator.PUBLISH)
        saved = operator.FOLDER/'SAVE_RESPONSE.json'
        if not saved.exists():
            if (operator.FOLDER/'SAVE_ATTEMPT.json').exists():
                raise RuntimeError('Reconcile the existing Kaggle Save attempt')
            if shard == first:
                raise ValueError('Start from an already submitted shard')
            freezer.preceding_roots(contract, shard)
            check_quota(api, 3900)
            if not (operator.FOLDER/'FREEZE.json').exists():
                freezer.prepare_shard()
            with publisher.writer(operator.PUBLISH):
                value = operator.launch(api, source_commit)
            event('SAVE_CONFIRMED', run_id=operator.RUN_ID, kernel_id=value['kernelId'], version=value['versionNumber'])
        compute = observe_compute(api, operator, deadline)
        if compute['provider_status'] != 'COMPLETE':
            raise RuntimeError('Kaggle reached a non-COMPLETE terminal state; preserve the same run')
        accepted = accept_archive(operator, source_commit, deadline)
        if (accepted['status'] != operator.PASS or accepted['compute'] != compute
                or accepted['archive']['provider_readback'] != 'FULL_BYTE_SHA256_PASS'):
            raise RuntimeError('Shard storage is reconciled; inspect its scientific disposition before continuing')
        event('SHARD_ACCEPTED', run_id=operator.RUN_ID, kernel_id=compute['kernel_id'],
              episodes=accepted['result']['units_attempted'], archive=accepted['archive'])
    return 0


def main():
    from research.kaggle_adapter_20261024.account import authenticated_api

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first', type=int, choices=range(1, 5), required=True)
    parser.add_argument('--through', type=int, choices=range(1, 5), required=True)
    parser.add_argument('--contract-id', required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--seconds', type=int, default=14400)
    args = parser.parse_args()
    if not args.first <= args.through or not 60 <= args.seconds <= 18000:
        parser.error('Use registered shard order and a finite observation window')
    os.environ.setdefault('AB_A_DRIVE_PROXY', '')
    try:
        deadline = time.monotonic()+args.seconds
        api = read_with_retries(authenticated_api, deadline)
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Observation window expired during authentication')
        return follow(api, args.first, args.through, args.contract_id,
                      args.source_commit, remaining)
    except Exception as error:
        event('RECONCILE_SAME_RUN', error_type=type(error).__name__, shard=os.environ.get('AB_A_MATRIX_SHARD'))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
