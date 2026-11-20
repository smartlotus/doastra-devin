"""Root-only bounded recovery of already completed ACT039 output; no compute."""
import json
import argparse
import os
import re
from pathlib import Path
import subprocess
import time

from research.kaggle_adapter_20261024.kernel_transport044 import adapter as transfer
from research.b2_kaggle_20261026.readback039.adapter import bounded

ROOT = transfer.ROOT
REPORT_ROOT = ROOT / 'reports/kaggle_adapter_20261024/kernel_collect045'


def full_archive_worker(pipe, operation, payload):
    """Whole-file SHA validation does not require resumable entity metadata."""
    stage = 'source_and_output_binding'
    try:
        hard_deadline = payload['deadline']
        import requests
        original = requests.sessions.Session.send
        def limited(session, request, **kwargs):
            kwargs['timeout'] = (15, 20)
            kwargs['verify'] = True
            return original(session, request, **kwargs)
        requests.sessions.Session.send = limited
        from research.kaggle_adapter_20261024.account import authenticated_api
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            response, proof = transfer.exact_response(authenticated_api())
        try:
            tag = response.headers.get('ETag', '')
            strong_tag = bool(re.fullmatch(r'"[\x21\x23-\x7e]+"', tag))
            seconds = int(hard_deadline - time.monotonic() - 5)
            if seconds <= 0:
                raise TimeoutError('No transfer time remaining')
            config = transfer.ranges.previous.curl_config(response, seconds, transfer.ROW['bytes'])
        finally:
            response.close()
        destination = Path(payload['destination'])
        destination.resolve().relative_to(transfer.PRIVATE.resolve())
        import shutil
        if shutil.disk_usage(destination).free < transfer.ranges.FLOOR + transfer.ROW['bytes']:
            raise OSError('Disk floor')
        stage = 'whole_file_download'
        raw = destination/'MEASUREMENT.tar'
        code = transfer.ranges.curl_transfer(config, raw, destination/'response.headers', seconds)
        count = raw.stat().st_size if raw.exists() else 0
        digest = transfer.ranges.sha(raw) if raw.exists() else None
        passed = code == 0 and count == transfer.ROW['bytes'] and digest == transfer.ROW['sha256']
        pipe.send(dict(ok=True, result=dict(status='SHA_VERIFIED' if passed else 'FAILED_RETAIN_PARTIAL',
            source_binding=proof, strong_etag_present=strong_tag, curl_exit_code=code,
            bytes=count, sha256=digest, artifact=str(raw), scientific_acceptance=False)))
    except BaseException as error:
        pipe.send(dict(ok=True, result=dict(status='FAILED', stage=stage, error_type=type(error).__name__)))
    finally:
        pipe.close()


def write(path, value):
    with path.open('x', encoding='utf8') as out:
        json.dump(value, out, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--max-chunks', type=int, default=9)
    parser.add_argument('--full-archive', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9_-]+', args.attempt) or not 1 <= args.max_chunks <= 9:
        raise ValueError('Explicit fresh attempt and finite chunk count required')
    REPORT = REPORT_ROOT / args.attempt
    REPORT.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    deadline = start + (300 if args.full_archive else 900)
    write(REPORT / 'INTENT.json', dict(
        kernel_id=transfer.KERNEL_ID, version=1, ref=transfer.REF,
        archive=transfer.ROW, collection_seconds=300 if args.full_archive else 900, max_chunks=args.max_chunks,
        gpu_budget_changed=False, provider_mutations=0, stop_on_first_failure=True))
    prior = None
    ready = False
    final = dict(status='COLLECTION_BUDGET_ENDED')
    try:
        for index in range(args.max_chunks + 1):
            if deadline-time.monotonic() < 125:
                break
            operation = 'finalize' if index == args.max_chunks else 'chunk'
            if operation == 'finalize' and not ready:
                final = dict(status='PARTIAL_VERIFIED_FOR_RESUME')
                break
            destination = transfer.PRIVATE / f'collect045_{args.attempt}_{index:02d}'
            destination.mkdir(parents=True, exist_ok=False)
            subprocess.run(['icacls', str(destination), '/inheritance:r', '/grant:r',
                            os.environ['USERDOMAIN']+'\\'+os.environ['USERNAME']+':(OI)(CI)F',
                            '*S-1-5-18:(OI)(CI)F'], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            remaining = deadline - time.monotonic()
            operation_seconds = min(285, remaining - 10) if args.full_archive else 115
            result = bounded(operation, dict(destination=str(destination), prior=prior,
                             deadline=time.monotonic()+operation_seconds-10),
                             operation_seconds,
                             target=full_archive_worker if args.full_archive else transfer.bounded_worker)
            write(REPORT / f'{index:02d}.json', result)
            if args.full_archive:
                final = result
                break
            if result['status'] == 'SHA_VERIFIED':
                final = result
                break
            if result['status'] not in ('PARTIAL_VERIFIED_FOR_RESUME', 'READY_TO_VERIFY'):
                final = dict(status='STOPPED', result=result)
                break
            prior = result['accepted_state']
            ready = result['status'] == 'READY_TO_VERIFY'
            if ready and index != 8:
                # Complete ranges may only be shorter on timeout, never larger.
                raise ValueError('Unexpected full-size chunk accounting')
    except Exception as error:
        final = dict(status='FAILED_RETAIN_ALL_CHUNKS', error_type=type(error).__name__)
        # The bounded owner only reports a class name. Never persist arbitrary
        # provider exception text, which can contain signed URLs.
        match = re.fullmatch(r'Readonly operation failed: ([A-Za-z][A-Za-z0-9_]*)', str(error))
        if match:
            final['worker_error_type'] = match.group(1)
    final.update(elapsed_seconds=time.monotonic()-start, latest_prior=prior,
                 scientific_acceptance=False, original_compute_restarted=False)
    write(REPORT / 'RESULT.json', final)
    print(json.dumps(final))


if __name__ == '__main__':
    main()
