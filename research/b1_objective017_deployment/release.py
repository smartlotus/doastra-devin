"""Read-only release evidence for the original Objective017 submission."""
import argparse
import json
from pathlib import Path
import time

from .observe import operation, SOURCE_CODE, STATUS_CODE
from .request import KERNEL
from research.b1_exposure_screen_20261025.worker import write_new

QUOTA_CODE = '''import json
from research.kaggle_adapter_20261024.account import inspect_account
print(json.dumps(inspect_account()['quota']))
'''


def classify(submission, source, status, quota):
    if (submission['ref'].removeprefix('/code/'), submission['versionNumber']) != (KERNEL, 1):
        raise ValueError('Original first-version submission required')
    meta = source['metadata']
    if (meta['id'], meta['currentVersionNumber']) != (submission['kernelId'], 1):
        raise ValueError('Provider identity changed')
    terminal = str(status.get('status', '')).upper() in ('COMPLETE', 'ERROR', 'CANCELLED', 'CANCELED')
    # Account quota alone cannot prove a specific session stopped.
    reserved = quota.get('gpuQuota', {}).get('timeReserved')
    released = terminal and reserved == '0s'
    return {'ref': KERNEL, 'kernel_id': submission['kernelId'], 'version': 1,
            'provider_status': status.get('status'), 'account_reserved': reserved,
            'release_verified': released,
            'status': 'ORIGINAL_TERMINAL_AND_ZERO_RESERVED' if released else 'RELEASE_UNCONFIRMED',
            'scientific_acceptance': False, 'automatic_replay': False}


def collect(submission_path, destination):
    submission = json.loads(Path(submission_path).read_bytes())
    if (submission['ref'].removeprefix('/code/'), submission['versionNumber']) != (KERNEL, 1):
        raise ValueError('Original first-version submission required')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    deadline = time.time() + 300
    write_new(destination/'INTENT.json', {'ref': KERNEL, 'read_only': True,
        'observation_deadline_epoch': deadline, 'gpu_submissions': 0})
    try:
        source = operation(SOURCE_CODE, [KERNEL], deadline)
        status = operation(STATUS_CODE, [KERNEL], deadline)
        quota = operation(QUOTA_CODE, [], deadline)
        # Re-read version after the observations to reject intervening versions.
        after = operation(SOURCE_CODE, [KERNEL], deadline)
        result = classify(submission, source, status, quota)
        classify(submission, after, status, quota)
        write_new(destination/'OBSERVATION.json', {'metadata_before': source['metadata'],
            'metadata_after': after['metadata'], 'provider': status, 'quota': quota,
            'observed_at_epoch': time.time()})
    except Exception as error:
        result = {'status': 'RELEASE_UNKNOWN', 'release_verified': False,
                  'error_type': type(error).__name__, 'automatic_replay': False}
    write_new(destination/'RESULT.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--submission', required=True)
    p.add_argument('--destination', required=True)
    a = p.parse_args()
    print(json.dumps(collect(a.submission, a.destination)))
