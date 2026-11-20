"""Single private migration of the compact original-condition packet."""
from datetime import datetime, timezone
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WORK = ROOT / '.runtime/ab_b_local_20261110/rgb_context_fit_cpu_001'
REF = 'lotus30/doastra-b-rgb-context-input-20261115-001'
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(path.read_bytes())


def proof(raw):
    from hashlib import sha256
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def create():
    packet = read(WORK / 'PACKET_001.json')
    staging = WORK / 'input'
    require(not (WORK / 'CREATE_INTENT.json').exists(), 'existing input create must be reconciled')
    require(proof((staging / 'RGB_CONTEXT_INPUT.npz').read_bytes()) == packet['packet'], 'original packet changed')
    require(read(staging / 'INPUT_MANIFEST.json') == packet, 'input manifest changed')
    write(staging / 'dataset-metadata.json', dict(id=REF, title=REF.split('/')[1], licenses=[dict(name='CC0-1.0')]))
    from research.kaggle_adapter_20261024.account import authenticated_api
    api = authenticated_api()
    intent = dict(dataset_ref=REF, version=1, private=True, observed_utc=datetime.now(timezone.utc).isoformat(),
                  files={name: proof((staging / name).read_bytes()) for name in ('RGB_CONTEXT_INPUT.npz', 'INPUT_MANIFEST.json')},
                  authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; private input migration for B CPU work',
                  automatic_replay=False)
    write(WORK / 'CREATE_INTENT.json', intent)
    original_retry, original_temp = api.with_retry, tempfile.tempdir
    temporary = WORK / 'temporary'
    temporary.mkdir()
    tempfile.tempdir = str(temporary.resolve())
    def retry(function, *args, **kwargs):
        if getattr(function, '__name__', '') == 'create_dataset':
            return original_retry(function, max_retries=1)
        return original_retry(function, *args, **kwargs)
    api.with_retry = retry
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = api.dataset_create_new(str(staging.resolve()), public=False, quiet=True,
                                            convert_to_csv=False, dir_mode='skip').to_dict()
        response = {key: value for key, value in result.items() if key in ('ref', 'id', 'status', 'datasetId', 'dataset_id')}
        write(WORK / 'CREATE_RESPONSE.json', dict(dataset_ref=REF, safe_response=response))
        return dict(status='CREATE_RETURNED_UNVERIFIED', dataset_ref=REF)
    except Exception as error:
        write(WORK / 'CREATE_ERROR.json', dict(error_type=type(error).__name__, automatic_replay=False))
        return dict(status='CREATE_UNKNOWN_RECONCILE_ONLY', error_type=type(error).__name__, dataset_ref=REF)
    finally:
        api.with_retry, tempfile.tempdir = original_retry, original_temp


def observe():
    from research.kaggle_adapter_20261024.account import authenticated_api
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata, indexed_files
    api = authenticated_api()
    intent = read(WORK / 'CREATE_INTENT.json')
    require(intent['dataset_ref'] == REF and intent['private'] is True, 'input intent differs')
    require(metadata(api, REF) == dict(private=True, version=1), 'exact private version1 unavailable')
    actual = indexed_files(api, REF + '/1')
    expected = {name: pin['bytes'] for name, pin in intent['files'].items()}
    if actual != expected:
        return dict(status='INPUT_INDEX_PENDING', indexed_files=len(actual), dataset_ref=REF)
    receipt = dict(status='PRIVATE_VERSION1_INDEX_VERIFIED', dataset_ref=REF + '/1', files=intent['files'],
                   cloud_byte_verification='Required on the mounted original packet before training', private=True)
    path = WORK / 'INPUT_INDEX_001.json'
    if path.exists():
        require(read(path) == receipt, 'stored index receipt differs')
    else:
        write(path, receipt)
    return receipt


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('create', 'observe'))
    operation = parser.parse_args().operation
    try:
        print(json.dumps(globals()[operation]()))
    except Exception as error:
        print(json.dumps(dict(status='READ_OR_INPUT_PREREQUISITE_UNVERIFIED', error_type=type(error).__name__)))
        raise SystemExit(1)
