"""One bounded, read-only metadata probe for the original uncertain publication.

This cannot establish absence or admit a kernel. Full bytes still go through the
original overlay.reconcile. No upload journal content or provider error text is
copied into the public receipt.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
REF = 'lotus30/doastra-b1-objective017-source001'
ORIGINAL = ROOT / 'reports/project_status_20261028/b1_objective017_deployment/overlay001'


def request():
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetMetadataRequest
    value = ApiGetDatasetMetadataRequest()
    value.owner_slug, value.dataset_slug = REF.split('/')
    return value


def probe(api):
    result = {'ref': REF, 'status': 'PUBLICATION_UNKNOWN_NO_REPLAY',
              'endpoint': 'GetDatasetMetadata', 'read_only': True,
              'create_calls': 0, 'gpu_calls': 0, 'kernel_admitted': False}
    try:
        with api.build_kaggle_client() as client:
            response = client.datasets.dataset_api_client.get_dataset_metadata(request())
        info = response.info
        if response.error_message or info is None:
            result['observation'] = 'EMPTY_OR_ERROR_RESPONSE'
        elif (info.owner_user, info.dataset_slug, info.is_private) != (*REF.split('/'), True):
            result['observation'] = 'IDENTITY_OR_PRIVACY_MISMATCH'
        elif type(info.dataset_id) is not int or info.dataset_id <= 0:
            result['observation'] = 'MISSING_DATASET_ID'
        else:
            result.update(observation='EXACT_PRIVATE_METADATA_ACCESSIBLE', dataset_id=info.dataset_id,
                          next_step='Original overlay.reconcile; metadata alone has no version or byte proof')
    except Exception as error:
        result.update(observation='QUERY_UNKNOWN', error_type=type(error).__name__)
        code = getattr(getattr(error, 'response', None), 'status_code', None)
        if type(code) is int:
            result['http_status'] = code
    return result


def run(destination, *, runner=subprocess.run):
    intent = json.loads((ORIGINAL / 'INTENT.json').read_bytes())
    if intent['ref'] != REF or intent['private'] is not True or intent['automatic_replay'] is not False:
        raise ValueError('Original publication intent differs')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    base = {'ref': REF, 'observed_utc': datetime.now(timezone.utc).isoformat(),
            'read_only': True, 'create_calls': 0, 'gpu_calls': 0, 'kernel_admitted': False}
    (destination / 'INTENT.json').write_text(json.dumps(base, indent=2), encoding='utf-8')
    try:
        completed = runner([sys.executable, '-B', '-m',
            'research.b1_objective017_deployment.reconcile038.probe', '--worker'],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
        if completed.returncode:
            result = dict(status='PUBLICATION_UNKNOWN_NO_REPLAY', observation='WORKER_FAILED',
                          returncode=completed.returncode)
        else:
            result = json.loads(completed.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        result = dict(status='PUBLICATION_UNKNOWN_NO_REPLAY', observation='QUERY_UNKNOWN',
                      error_type=type(error).__name__)
    result.update(base)
    (destination / 'RESULT.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--destination', type=Path)
    group.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        from research.kaggle_adapter_20261024.account import authenticated_api
        result = probe(authenticated_api())
    else:
        result = run(args.destination)
    print(json.dumps(result))
