"""Read-only bounded observation and retrieval of one submitted Objective017 job.

No submit, retry-create, stop, or resume operations. Queue time consumes this
conservative host deadline; a timeout is UNKNOWN, never proof of release.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from .packet import ROOT
from .request import KERNEL
from research.b1_exposure_screen_20261025.worker import write_new


def remaining(deadline, *, clock=time.time):
    if not math.isfinite(deadline):
        raise ValueError('Finite original host deadline required')
    seconds = deadline - clock()
    if seconds <= 0:
        raise TimeoutError('Original host budget exhausted; no replay')
    return min(300, seconds)


def operation(code, args, deadline, *, runner=subprocess.run, clock=time.time):
    result = runner([sys.executable, '-B', '-c', code, *map(str, args)],
                    cwd=ROOT, capture_output=True, text=True,
                    timeout=remaining(deadline, clock=clock))
    if result.returncode:
        # Do not expose provider URLs, signed download links or credentials.
        raise RuntimeError('Read-only operation failed, exit='+str(result.returncode))
    return json.loads(result.stdout) if result.stdout.strip() else None


STATUS_CODE = """import json,sys
from research.kaggle_adapter_20261024.account import authenticated_api
api=authenticated_api()
print(json.dumps(api.kernels_status(sys.argv[1]+'/1').to_dict()))
"""
SOURCE_CODE = """import json,sys
from research.kaggle_adapter_20261024.account import authenticated_api
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
api=authenticated_api(); request=ApiGetKernelRequest()
request.user_name,request.kernel_slug=sys.argv[1].split('/')
with api.build_kaggle_client() as client:
 value=client.kernels.kernels_api_client.get_kernel(request).to_dict()
print(json.dumps(value))
"""
OUTPUT_CODE = """import contextlib,io,json,sys
from research.kaggle_adapter_20261024.account import authenticated_api
api=authenticated_api()
with contextlib.redirect_stdout(io.StringIO()):
 files,token=api.kernels_output(sys.argv[1]+'/1',path=sys.argv[2],quiet=True,
  file_pattern=r'^b1_objective017/(RESULTS[.]tar|ARCHIVE[.]json|PROVIDER_CLOCK[.]json|CLOSEOUT_CLOCK[.]json|NOTEBOOK_TERMINAL[.]json|NOTEBOOK_FAILURE[.]json|ENVIRONMENT_EVIDENCE_FAILURE[.]json|environment_evidence/[^/]+)$')
if token: raise ValueError('Output pagination incomplete; do not certify retrieval')
print(json.dumps({'status':'DOWNLOAD_RETURNED_NOT_ACCEPTANCE','files':files}))
"""


def observe(submission_path, dispatch_clock_path, destination):
    submission = json.loads(Path(submission_path).read_bytes())
    if (submission['ref'].removeprefix('/code/'), submission['versionNumber']) != (KERNEL, 1):
        raise ValueError('Exact original submission required')
    frozen = json.loads(Path(dispatch_clock_path).read_bytes())
    started = frozen['submitted_at_epoch']
    if not math.isfinite(started) or started > time.time() or frozen['total_seconds'] != 2400:
        raise ValueError('Original submission clock required')
    deadline = started + 2400
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    write_new(destination/'INTENT.json', {'kernel_id': submission['kernelId'], 'version': 1,
        'ref': KERNEL, 'host_deadline_epoch': deadline, 'automatic_replay': False})
    delay = 30
    with (destination/'OBSERVATIONS.jsonl').open('x', encoding='utf-8') as log:
        while time.time() < deadline:
            row = {'observed_utc': datetime.now(timezone.utc).isoformat(),
                   'kernel_id': submission['kernelId'], 'version': 1, 'ref': KERNEL}
            try:
                row['provider'] = operation(STATUS_CODE, [KERNEL], deadline)
            except (RuntimeError, TimeoutError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
                row['observation'] = 'QUERY_UNKNOWN_NOT_TERMINAL'
                row['error_type'] = type(error).__name__
            log.write(json.dumps(row)+'\n'); log.flush()
            status = str(row.get('provider', {}).get('status', '')).upper()
            if status in ('COMPLETE', 'ERROR', 'CANCELLED', 'CANCELED'):
                write_new(destination/'TERMINAL.json', row)
                closeout = min(deadline, time.time()+900)
                try:
                    source = operation(SOURCE_CODE, [KERNEL], closeout)
                    if (source['metadata']['id'], source['metadata']['currentVersionNumber']) != (submission['kernelId'], 1):
                        raise ValueError('Original provider identity changed')
                    write_new(destination/'SOURCE.json', source)
                    result = operation(OUTPUT_CODE, [KERNEL, destination/'output'], closeout)
                    write_new(destination/'DOWNLOAD.json', result)
                    write_new(destination/'RETURN.json', {'status': 'OUTPUT_RETRIEVED_AUDIT_AND_RELEASE_PENDING',
                        'closeout_deadline_epoch': closeout, 'release_verified': False})
                except Exception as error:
                    write_new(destination/'RETURN.json', {'status': 'RETRIEVAL_FAILED_PRESERVE_PARTIAL_NO_REPLAY',
                        'error_type': type(error).__name__, 'release_verified': False})
                return
            time.sleep(min(delay, max(0, deadline-time.time())))
            delay = min(120, delay*2)
    write_new(destination/'RETURN.json', {'status': 'HOST_BUDGET_ENDED_PROVIDER_UNKNOWN_NO_REPLAY',
                                         'release_verified': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('submission', 'dispatch-clock', 'destination'):
        p.add_argument('--'+name, required=True)
    a = p.parse_args()
    observe(a.submission, a.dispatch_clock, a.destination)
