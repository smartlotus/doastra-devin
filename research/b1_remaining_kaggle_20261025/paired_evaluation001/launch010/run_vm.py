"""Standalone prepare-only Kaggle wrapper: refuse incompatible whole jobs.

This version deliberately has no setup, credential, provider or execution path.
The existing successor entry reserves 9900 seconds, while this wrapper's user
cap is 2400 seconds. A new phase interface is required before VM work is useful.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

USER_KERNEL_CAP_SECONDS = 2400
ORIGINAL_JOB_BUDGET = dict(max_job_seconds=9900, closeout_seconds=900,
                           max_attempted_queries=80)


def budget_evidence(job=None, *, kernel_seconds=USER_KERNEL_CAP_SECONDS):
    if (type(kernel_seconds) not in (int, float) or not math.isfinite(kernel_seconds)
            or not 0 < kernel_seconds <= USER_KERNEL_CAP_SECONDS):
        raise ValueError('User per-kernel cap must remain positive and <=2400 seconds')
    if job is None:
        diagnostics, native_seconds, cells = 1500, 1250, 5
    else:
        if job['budget'] != ORIGINAL_JOB_BUDGET:
            raise ValueError('Existing whole-job budget cannot be silently changed')
        specs = job['diagnostics']
        if (len(specs) != 5 or any(row['reserved_seconds'] != 300 or
                row['max_attempted_queries'] != 16 for row in specs.values())):
            raise ValueError('Exact five repeated diagnostics and 80 new queries required')
        diagnostics = sum(row['reserved_seconds'] for row in specs.values())
        native = job['matrix_blueprint']['budget']
        native_seconds, cells = native['max_new_native_seconds'], native['max_new_cases']
        if (native_seconds, cells) != (1250, 5):
            raise ValueError('Exact five-cell successor envelope required')
    return dict(kernel_seconds=kernel_seconds, whole_job_seconds=9900,
        diagnostic_seconds=diagnostics, closeout_seconds=900,
        entry_minimum_seconds=diagnostics + 850 + 900,
        diagnostics_plus_native_reserves_seconds=diagnostics + native_seconds + 900,
        diagnostics_plus_all_cell_walls_seconds=diagnostics + cells * 850 + 900,
        setup_seconds_included=False, setup_and_additional_persistence_seconds=None,
        compatible=False,
        reason='2400 cap cannot contain immutable 9900 job; even entry minimum is3250 before setup')


def assert_launchable(job=None, *, kernel_seconds=USER_KERNEL_CAP_SECONDS):
    evidence = budget_evidence(job, kernel_seconds=kernel_seconds)
    raise TimeoutError(evidence['reason'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel-seconds', type=int, default=USER_KERNEL_CAP_SECONDS)
    parser.add_argument('--job', help='Optional public frozen JOB, never a credential file')
    parser.add_argument('--inventory-sha256')
    parser.add_argument('--result', required=True)
    args = parser.parse_args(argv)
    # No environment install, exchange creation, credential read, provider call,
    # model open or JOB_STARTED may precede this bound check.
    job = None if args.job is None else json.loads(Path(args.job).read_text(encoding='utf-8-sig'))
    evidence = budget_evidence(job, kernel_seconds=args.kernel_seconds)
    result = dict(schema='doastra.b1.launch010.prepare_only.v1',
        status='REFUSED_INCOMPATIBLE_WHOLE_JOB_BEFORE_SETUP', budget=evidence,
        inventory_sha256=args.inventory_sha256,
        job_id=None if job is None else job['job_id'],
        wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        environment_installed=False, credential_read=False, provider_calls=0,
        model_queries=0, job_started=False, execution_admissible=False)
    path = Path(args.result)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    print(result['status'])
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
