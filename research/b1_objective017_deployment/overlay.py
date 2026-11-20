"""Private source-overlay publication only; never allocate or submit a kernel."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

from .packet import ROOT
from research.b1_exposure_screen_20261025.worker import write_new
from research.b1_remaining_kaggle_20261025.paired_evaluation001.cpu_dispatch001.transport import metadata, indexed_files

REF = 'lotus30/doastra-b1-objective017-source001'
BASE = ROOT / '.runtime/b1_objective017_deployment'
REPORT = ROOT / 'reports/project_status_20261028/b1_objective017_deployment'


def verify_files(folder):
    folder = Path(folder)
    expected = json.loads((REPORT/'PACKET_RECEIPT.json').read_bytes())
    binding = json.loads((folder/'PAIR_BINDING.json').read_bytes())
    if binding != expected:
        raise ValueError('Binding differs from reviewed packet receipt')
    if identity(folder/'pair_source.bin') != {'bytes': expected['source_bytes'], 'sha256': expected['source_sha256']}:
        raise ValueError('Source archive differs')
    return {name: identity(folder/name) for name in ('PAIR_BINDING.json', 'pair_source.bin')}


def identity(path):
    path = Path(path)
    with path.open('rb') as stream:
        return {'bytes': path.stat().st_size, 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}


def prepare(packet, folder):
    packet, folder = Path(packet), Path(folder)
    raw = (packet / 'PAIR_BINDING.json').read_bytes()
    binding = json.loads(raw)
    # Compare to the locally frozen contract, not a caller-selected candidate.
    from research.b1_objective_pair_20261028.entry import load_contract
    contract = load_contract(ROOT / 'reports/project_status_20261028/b1_objective017/CONTRACT_CANDIDATE.json')
    if binding['candidate_id'] != contract['candidate_id']:
        raise ValueError('Candidate differs')
    if identity(packet/'pair_source.bin') != {'bytes': binding['source_bytes'], 'sha256': binding['source_sha256']}:
        raise ValueError('Source archive differs')
    folder.mkdir(parents=True, exist_ok=False)
    for name in ('PAIR_BINDING.json', 'pair_source.bin'):
        os.link(packet/name, folder/name)
    write_new(folder/'dataset-metadata.json', {'id': REF, 'title': 'Doastra B1 Objective017 source001',
                                              'licenses': [{'name': 'other'}]})
    return {name: identity(folder/name) for name in ('PAIR_BINDING.json', 'pair_source.bin')}


def publish(api, folder, operation):
    folder, operation = Path(folder), Path(operation)
    if {p.name for p in folder.iterdir()} != {'PAIR_BINDING.json', 'pair_source.bin', 'dataset-metadata.json'}:
        raise ValueError('Unexpected upload file')
    metadata_local = json.loads((folder/'dataset-metadata.json').read_bytes())
    if metadata_local['id'] != REF:
        raise ValueError('Dataset identity differs')
    files = verify_files(folder)
    operation.mkdir(parents=True, exist_ok=False)
    write_new(operation/'INTENT.json', {'ref': REF, 'files': files, 'private': True,
              'automatic_replay': False, 'gpu_calls': 0})
    original_retry, old_temp = api.with_retry, tempfile.tempdir
    temporary = operation/'temporary'; temporary.mkdir()
    tempfile.tempdir = str(temporary.resolve())
    def retry(func, *args, **kwargs):
        if getattr(func, '__name__', '') == 'create_dataset':
            return original_retry(func, max_retries=1)
        return original_retry(func, *args, **kwargs)
    api.with_retry = retry
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = api.dataset_create_new(str(folder.resolve()), public=False, quiet=True,
                                           convert_to_csv=False, dir_mode='skip').to_dict()
        write_new(operation/'RESPONSE.json', result)
        if result.get('error') or str(result.get('status', '')).lower() in ('error', 'failed'):
            raise RuntimeError('Provider rejected source publication')
        return {'status': 'PUBLICATION_RETURNED_READBACK_REQUIRED', 'ref': REF, 'gpu_calls': 0}
    except BaseException as error:
        write_new(operation/'ERROR.json', {'status': 'UNKNOWN_RECONCILE_NO_RETRY', 'error_type': type(error).__name__})
        raise
    finally:
        api.with_retry, tempfile.tempdir = original_retry, old_temp


def reconcile(api, operation):
    operation = Path(operation)
    intent = json.loads((operation/'INTENT.json').read_bytes())
    if intent['ref'] != REF or not intent['private']:
        raise ValueError('Publication identity differs')
    if metadata(api, REF) != {'private': True, 'version': 1}:
        raise ValueError('Exact private dataset v1 required')
    expected = intent['files']
    if indexed_files(api, REF+'/1') != {k: v['bytes'] for k, v in expected.items()}:
        return {'status': 'INDEX_PENDING_NO_GPU', 'ref': REF}
    # Preserve downloads for inspection; reruns verify existing complete files.
    destination = operation/'readback'; destination.mkdir(exist_ok=True)
    for name, pinned in expected.items():
        target = destination/name
        if not target.exists():
            attempt = Path(tempfile.mkdtemp(prefix='read-', dir=destination))
            with contextlib.redirect_stdout(io.StringIO()):
                api.dataset_download_file(REF+'/1', name, path=str(attempt.resolve()),
                                          force=False, quiet=True, unzip=False)
            candidate = attempt/name
            if not candidate.is_file():
                with zipfile.ZipFile(attempt/(name+'.zip')) as archive:
                    if archive.namelist() != [name] or archive.getinfo(name).file_size != pinned['bytes']:
                        raise ValueError('Download envelope differs')
                    with archive.open(name) as src, candidate.open('xb') as dst:
                        import shutil
                        shutil.copyfileobj(src, dst)
            if identity(candidate) != pinned:
                raise ValueError('Provider bytes differ; retained, no overwrite')
            os.link(candidate, target)
        if identity(target) != pinned:
            raise ValueError('Readback changed')
    if metadata(api, REF) != {'private': True, 'version': 1}:
        raise ValueError('Dataset changed during readback')
    result = {'status': 'PRIVATE_VERSION1_FULL_BYTES_VERIFIED', 'ref': REF+'/1',
              'files': expected, 'gpu_calls': 0}
    receipt = operation/'READBACK.json'
    if receipt.exists():
        if json.loads(receipt.read_bytes()) != result:
            raise ValueError('Existing receipt differs')
    else:
        write_new(receipt, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'publish', 'reconcile'])
    args = parser.parse_args()
    folder, operation = BASE/'overlay001', REPORT/'overlay001'
    if args.command == 'prepare':
        result = prepare(BASE/'packet001', folder)
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api
        api = authenticated_api()
        result = publish(api, folder, operation) if args.command == 'publish' else reconcile(api, operation)
    print(json.dumps(result))
