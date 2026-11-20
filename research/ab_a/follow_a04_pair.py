"""Reconcile one saved A04 compute and cloud archive, without scientific replay."""
import argparse
import os
import time

from follow_a03_matrix import accept_archive, event, observe_compute, read_with_retries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=('qualification', 'fit'))
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--binding', required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--seconds', type=int, required=True)
    args = parser.parse_args()
    if not 60 <= args.seconds <= 18000:
        parser.error('Use a finite observation window')
    os.environ['AB_A_PAIR_MODE'] = args.mode
    os.environ.setdefault('AB_A_DRIVE_PROXY', '')
    import operate_a04_pair as operator
    from research.kaggle_adapter_20261024.account import authenticated_api

    deadline = time.monotonic()+args.seconds
    try:
        frozen = operator.freeze()
        saved = operator.runtime.read(operator.FOLDER/'SAVE_RESPONSE.json')
        attempt = operator.runtime.read(operator.FOLDER/'SAVE_ATTEMPT.json')
        if (operator.RUN_ID != args.run_id or frozen['spec']['binding'] != args.binding
                or attempt['publisher_commit'] != args.source_commit or saved['versionNumber'] != 1):
            raise ValueError('A04 observer must bind the exact existing Save')
        api = read_with_retries(authenticated_api, deadline)
        compute = observe_compute(api, operator, deadline)
        if compute['provider_status'] != 'COMPLETE':
            raise ValueError('A04 terminal compute requires same-run reconciliation')
        accepted = accept_archive(operator, args.source_commit, deadline)
        if (accepted['compute'] != compute
                or accepted['archive']['provider_readback'] != 'FULL_BYTE_SHA256_PASS'):
            raise ValueError('A04 archive identity differs')
        event('A04_ACCEPTED', run_id=args.run_id, scientific_status=accepted['status'],
              kernel_id=compute['kernel_id'], archive=accepted['archive'])
        return 0
    except Exception as error:
        event('RECONCILE_SAME_RUN', run_id=args.run_id, error_type=type(error).__name__)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
