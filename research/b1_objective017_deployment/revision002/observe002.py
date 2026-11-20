"""Read-only bounded retrieval for Objective017 attempt 002 (pair002).

This is the observe001 machinery re-pointed at the attempt 002 identity. It does not
import or modify the frozen attempt 001 ``request.KERNEL``, because that string is
already bound into attempt 001's journal; a new attempt gets a new revision module.

Two stated deviations from the original, both earned by observation rather than
assumed:

1. It does not poll from submission time. The original host deadline
   (submitted_at + 2400 s) had elapsed before Root retrieved, so pretending to poll
   would have written HOST_BUDGET_ENDED_PROVIDER_UNKNOWN_NO_REPLAY as an artefact of
   Root's own timing instead of a provider fact. The terminal state was established by
   the dispatched read-only observer; this module reconfirms it with one status call.
2. It narrows the first download to ARCHIVE.json alone and gives downloads a longer
   cap. The first retrieval (pair002_retrieval001) died inside the original helper's
   fixed 300 s per-call cap, because the session listing spans 7,675 entries over 77
   pages and the requested pattern also pulled every environment_evidence file.
   ARCHIVE.json is the receipt that read_archive verifies the tar against, so it
   declares the tar's exact byte count, which the provider listing does not.

No submit, no retry-create, no stop, no resume, no replay. Retrieval is read-only, so
re-issuing it into a fresh evidence directory is not a replay of a consumed attempt.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from research.b1_exposure_screen_20261025.worker import write_new
from research.b1_objective017_deployment import observe
from research.b1_objective017_deployment.packet import ROOT
from research.b1_objective017_deployment.revision002 import host002, request002

JOURNAL = host002.LIFECYCLE
OBSERVER_EVIDENCE = (ROOT / 'reports/project_status_20261029/root_continuation003'
                     / 'attempt002_observe001/OBSERVATION.json')
DOWNLOAD_CAP_SECONDS = 600
FREE_FLOOR_BYTES = 2 * 1024 ** 3
TERMINAL_STATES = ('COMPLETE', 'ERROR', 'CANCELLED', 'CANCELED')
ARCHIVE_CODE = """import contextlib,io,json,sys
from research.kaggle_adapter_20261024.account import authenticated_api
api=authenticated_api()
with contextlib.redirect_stdout(io.StringIO()):
 files,token=api.kernels_output(sys.argv[1]+'/1',path=sys.argv[2],quiet=True,
  file_pattern=r'^b1_objective017/ARCHIVE[.]json$')
if token: raise ValueError('Output pagination incomplete; do not certify retrieval')
print(json.dumps({'status':'ARCHIVE_RECEIPT_RETRIEVED','files':files}))
"""


ADMITTED_CONTRACT_STATUS_NOTE = 'attempt 002 is admitted by the frozen pair contract'


class RetrievalIncomplete(Exception):
    """A read-only retrieval that did not finish. Carries a code, never a result."""

    def __init__(self, code, message, **observed):
        super().__init__(code + ': ' + message)
        self.code, self.message, self.observed = code, message, observed


def download(code, args, cap=DOWNLOAD_CAP_SECONDS, *, runner=subprocess.run):
    """Run one bounded read-only retrieval in a child interpreter.

    Provider stdout is discarded by the child, so signed download URLs cannot reach
    this process' output or any evidence file. A timeout or transport fault is
    classified rather than raised raw: this host intermittently exhausts ephemeral
    ports, and an empty read must never be mistaken for a provider outcome.
    """
    try:
        result = runner([sys.executable, '-B', '-c', code, *map(str, args)],
                        cwd=ROOT, capture_output=True, text=True, timeout=cap)
    except Exception as error:
        raise RetrievalIncomplete('RETRIEVAL_INCOMPLETE',
                                  'read-only retrieval did not complete; documents retained',
                                  error_type=type(error).__name__,
                                  detail=str(error)[:200],
                                  automatic_replay=False, release_verified=False) from error
    if result.returncode:
        raise RuntimeError('Retrieval failed with type ' +
                           (result.stderr.strip().splitlines()[-1] if result.stderr.strip() else 'unknown')[:200])
    return json.loads(result.stdout.strip().splitlines()[-1])


def declared_tar_bytes(destination: Path):
    for path in sorted(Path(destination).rglob('ARCHIVE.json')):
        receipt = json.loads(path.read_bytes())
        if isinstance(receipt, dict) and isinstance(receipt.get('bytes'), int):
            return receipt['bytes'], receipt
    return None, None


def validate_journal():
    binding = json.loads((JOURNAL / 'HOST_BINDING.json').read_bytes())
    saved = json.loads((JOURNAL / 'SAVE_RESPONSE.json').read_bytes())
    clock_values = json.loads((JOURNAL / 'DISPATCH_CLOCK.json').read_bytes())
    if (binding['kernel_ref'] != request002.KERNEL
            or saved['ref'].removeprefix('/code/') != request002.KERNEL):
        raise ValueError('Journal reference is not the attempt 002 identity')
    if binding['candidate_id'] != host002.CANDIDATE:
        raise ValueError('Journal candidate differs from the revision 002 constant')
    if saved['versionNumber'] != 1 or type(saved['kernelId']) is not int:
        raise ValueError('Original first-version submission required')
    if clock_values['total_seconds'] != 2400 or not math.isfinite(clock_values['submitted_at_epoch']):
        raise ValueError('Original submission clock required')
    if (JOURNAL / 'SAVE_ERROR.json').exists():
        raise ValueError('Attempt 002 recorded a save error; reconcile only')
    return saved, binding, clock_values


def retrieve(destination: Path, *, clock=time.time):
    saved, binding, clock_values = validate_journal()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    started = clock()
    host_poll_deadline = clock_values['submitted_at_epoch'] + 2400

    write_new(destination / 'INTENT.json', {
        'kernel_id': saved['kernelId'], 'version': 1, 'ref': request002.KERNEL,
        'candidate_id': host002.CANDIDATE, 'notebook_sha256': binding['notebook_sha256'],
        'mode': 'terminal_reconfirmation_and_retrieval',
        'host_poll_deadline_epoch': host_poll_deadline,
        'host_poll_deadline_elapsed_before_this_run': host_poll_deadline <= started,
        'polling_performed_by': 'dispatched read-only observer',
        'observer_evidence': str(OBSERVER_EVIDENCE) if OBSERVER_EVIDENCE.exists() else 'ABSENT',
        'download_cap_seconds': DOWNLOAD_CAP_SECONDS,
        'prior_retrieval_timeout': str(destination.parent / 'pair002_retrieval001'),
        'automatic_replay': False, 'release_verified': False})

    row = {'observed_utc': datetime.now(timezone.utc).isoformat(),
           'kernel_id': saved['kernelId'], 'version': 1, 'ref': request002.KERNEL,
           'provider': observe.operation(observe.STATUS_CODE, [request002.KERNEL],
                                         started + 300)}
    (destination / 'OBSERVATIONS.jsonl').open('x', encoding='utf-8').write(json.dumps(row) + '\n')
    write_new(destination / 'TERMINAL.json', row)
    status = str(row['provider'].get('status', '')).upper()
    if status not in TERMINAL_STATES:
        return write_new(destination / 'RETURN.json', {
            'status': 'NOT_TERMINAL_NO_RETRIEVAL_NO_REPLAY', 'provider_status': status,
            'release_verified': False})

    source = observe.operation(observe.SOURCE_CODE, [request002.KERNEL], clock() + 300)
    if (source['metadata']['id'], source['metadata']['currentVersionNumber']) != (saved['kernelId'], 1):
        raise ValueError('Provider identity changed from the original submission')
    write_new(destination / 'SOURCE.json', source)

    archive = download(ARCHIVE_CODE, [request002.KERNEL, destination / 'output'])
    write_new(destination / 'DOWNLOAD_ARCHIVE.json', archive)
    needed, receipt = declared_tar_bytes(destination / 'output')
    free = shutil.disk_usage(ROOT).free
    write_new(destination / 'DISK.json', {'declared_results_tar_bytes': needed,
                                          'archive_receipt_keys': sorted(receipt) if receipt else [],
                                          'free_bytes_before_tar': free,
                                          'floor_bytes': FREE_FLOOR_BYTES,
                                          'headroom_after_declared_tar': (free - needed) if needed else None})
    if needed is None:
        return write_new(destination / 'RETURN.json', {
            'status': 'TAR_SIZE_UNDECLARED_NO_BLIND_DOWNLOAD', 'free_bytes': free,
            'release_verified': False})
    if free - needed < FREE_FLOOR_BYTES:
        return write_new(destination / 'RETURN.json', {
            'status': 'DISK_FLOOR_BLOCKED_ARCHIVE_RETAINED', 'needed_bytes': needed,
            'free_bytes': free, 'floor_bytes': FREE_FLOOR_BYTES, 'release_verified': False})

    full = download(observe.OUTPUT_CODE, [request002.KERNEL, destination / 'output'])
    write_new(destination / 'DOWNLOAD.json', full)
    return write_new(destination / 'RETURN.json', {
        'status': 'OUTPUT_RETRIEVED_AUDIT_AND_RELEASE_PENDING', 'provider_status_at_read': status,
        'files': full['files'], 'declared_results_tar_bytes': needed,
        'elapsed_seconds': round(clock() - started, 1), 'release_verified': False,
        'automatic_replay': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True, type=Path)
    args = parser.parse_args()
    result = retrieve(args.destination)
    print(json.dumps(result if isinstance(result, dict) else {'written': result},
                     indent=2, sort_keys=True, default=str))
