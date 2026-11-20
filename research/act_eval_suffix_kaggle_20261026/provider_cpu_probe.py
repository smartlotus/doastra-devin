"""Root-operated, one-attempt private CPU runtime probe. No provider calls on import.

prepare/check are local. All other commands authenticate through the existing
project SDK account helper. UNKNOWN mutations are reconciled, never repeated.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import uuid
import zipfile

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha, digest
from research.b1_remaining_kaggle_20261025 import provider_lifecycle as lifecycle
from research.b1_remaining_kaggle_20261025.dataset_transport import metadata, indexed_files
from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
from research.b1_exposure_screen_20261025.provider_readback import code_identity

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / '.runtime/act_eval_suffix_kaggle_20261026/provider_cpu001'
REF = 'lotus30/act-exact-runtime-cpu001'
DATASET = 'lotus30/act-exact-runtime-cpu001-input'
ZIP_NAME = 'act_exact_python31316_input001.zip'
ZIP_SHA = '87eecdf37c532b14f5a947467b05266d9bedc7cea81ea85130f1017deeae4e1f'
NOTEBOOK_SHA = '56a5d6153efe95142ef1510f868d1c744592d1e62723439d19adc453e058f860'
EXPECTED = '3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]'
OUTPUT = 'act_exact_runtime_probe001/CPU_RUNTIME_READBACK.json'


def publish(path, value):
    lifecycle.publish_exact(path, value)
    return value


def prepare():
    source = Path(__file__).with_name('exact_runtime_cpu_probe001.ipynb')
    package = ROOT / '.runtime/act_eval_suffix_kaggle_20261026/exact_runtime001' / ZIP_NAME
    if sha(source) != NOTEBOOK_SHA or sha(package) != ZIP_SHA:
        raise ValueError('Previously verified source/input changed')
    BASE.mkdir(parents=True, exist_ok=False)
    packet = BASE / 'input'; packet.mkdir()
    shutil.copyfile(package, packet / ZIP_NAME)
    atomic(packet / 'dataset-metadata.json', dict(id=DATASET, title='act-exact-runtime-cpu001-input',
        licenses=[dict(name='other')], description='Original public CPython Debian binaries; original package licenses apply. Private CPU interpreter check only.'))
    notebook = read(source)
    cell = next(c for c in notebook['cells'] if c['cell_type'] == 'code')
    # Also bound executed notebook code, independently of the provider request.
    prefix = ('import signal\ndef _cpu_deadline(signum, frame):\n'
              ' raise TimeoutError("CPU runtime probe 600s wall cap")\n'
              'signal.signal(signal.SIGALRM, _cpu_deadline)\nsignal.alarm(600)\n')
    cell['source'] = prefix.splitlines(keepends=True) + cell['source']
    atomic(BASE / 'notebook.ipynb', notebook)
    value = dict(ref=REF, dataset=DATASET, dataset_version=1, private=True,
        internet=False, gpu=False, tpu=False, wall_seconds=600, automatic_replay=False,
        model_calls=0, native_simulation_calls=0, scientific_qualification_calls=0,
        notebook_sha256=sha(BASE / 'notebook.ipynb'), module_sha256=sha(__file__),
        dataset_metadata_sha256=sha(packet / 'dataset-metadata.json'),
        package_sha256=ZIP_SHA, package_bytes=package.stat().st_size)
    atomic(BASE / 'PREPARED.json', value)
    return check()


def check():
    if (BASE / 'layout_revision001/PREPARED.json').exists():
        from .provider_cpu_layout_revision import check as revision_check
        return revision_check()
    value = read(BASE / 'PREPARED.json')
    if (value['ref'] != REF or value['dataset'] != DATASET or value['wall_seconds'] != 600
            or value['notebook_sha256'] != sha(BASE / 'notebook.ipynb')
            or value['module_sha256'] != sha(__file__)
            or value['dataset_metadata_sha256'] != sha(BASE / 'input/dataset-metadata.json')
            or sha(BASE / 'input' / ZIP_NAME) != ZIP_SHA):
        raise ValueError('Prepared CPU identity drift')
    if set(p.name for p in (BASE / 'input').iterdir()) != {ZIP_NAME, 'dataset-metadata.json'}:
        raise ValueError('Unexpected upload member')
    if read(BASE / 'input/dataset-metadata.json')['id'] != DATASET:
        raise ValueError('Dataset metadata drift')
    code_identity(read(BASE / 'notebook.ipynb'))
    return value


def notebook_path():
    if (BASE / 'layout_revision001/PREPARED.json').exists():
        return BASE / 'layout_revision001/notebook.ipynb'
    return BASE / 'notebook.ipynb'


def absent(api, kind):
    token = None; seen = set()
    for unused in range(12):
        if kind == 'dataset':
            response = api.dataset_list_with_response(mine=True, page_token=token, page_size=100)
            if response is None: raise ValueError('Own dataset inventory unavailable')
            rows = response.datasets; target = DATASET
        else:
            response = api.kernels_list_with_response(mine=True, page_token=token, page_size=100)
            if response is None: raise ValueError('Own notebook inventory unavailable')
            rows = response.kernels; target = REF
        if response is None: raise ValueError('Own inventory unavailable')
        if any(row.ref.removeprefix('/code/') == target for row in rows or []):
            raise ValueError('Target already exists; reconcile original identity only')
        token = response.next_page_token
        if not token: return
        if token in seen: raise ValueError('Repeated inventory cursor')
        seen.add(token)
    raise ValueError('Own inventory exceeds bounded pages')


def upload(api):
    check(); op = BASE / 'upload'
    if op.exists(): raise FileExistsError('Existing upload attempt: input-readback only')
    absent(api, 'dataset')
    op.mkdir()
    atomic(op / 'INTENT.json', dict(ref=DATASET, version=1, package_sha256=ZIP_SHA, automatic_replay=False))
    original = api.with_retry; old_temp = tempfile.tempdir
    (op / 'temporary').mkdir(); tempfile.tempdir = str(op / 'temporary')
    def once(func, *args, **kwargs):
        if getattr(func, '__name__', '') == 'create_dataset':
            return original(func, max_retries=1)
        return original(func, *args, **kwargs)
    api.with_retry = once
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            raw = api.dataset_create_new(str(BASE / 'input'), public=False, quiet=True,
                convert_to_csv=False, dir_mode='skip').to_dict()
        atomic(op / 'CREATE_RESPONSE.json', raw)
        return dict(status='CREATE_RETURNED_READBACK_REQUIRED', ref=DATASET)
    except BaseException as exc:
        atomic(op / 'ERROR.json', dict(status='UNKNOWN_RECONCILE_NO_RETRY', error_type=type(exc).__name__))
        raise
    finally:
        api.with_retry = original; tempfile.tempdir = old_temp


def input_readback(api):
    if (BASE / 'layout_revision001/PREPARED.json').exists():
        from .provider_cpu_layout_revision import input_readback as revised_readback
        return revised_readback(api)
    value = check(); op = BASE / 'upload'
    if read(op / 'INTENT.json')['ref'] != DATASET: raise ValueError('Original upload intent required')
    if metadata(api, DATASET) != dict(private=True, version=1): raise ValueError('Private version1 required')
    if indexed_files(api, DATASET + '/1') != {ZIP_NAME: value['package_bytes']}:
        return dict(status='INDEX_PENDING_NO_SUBMISSION')
    destination = op / 'readback'; destination.mkdir(exist_ok=True)
    target = destination / ZIP_NAME
    if not target.exists():
        attempt = destination / uuid.uuid4().hex; attempt.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            api.dataset_download_file(DATASET + '/1', ZIP_NAME, path=str(attempt), quiet=True,
                force=False, unzip=False)
        candidate = attempt / ZIP_NAME
        if not candidate.exists() and candidate.with_suffix(candidate.suffix + '.zip').exists():
            with zipfile.ZipFile(candidate.with_suffix(candidate.suffix + '.zip')) as archive:
                if archive.namelist() != [ZIP_NAME]: raise ValueError('Unexpected compression envelope')
                with candidate.open('xb') as output: output.write(archive.read(ZIP_NAME))
        if sha(candidate) != ZIP_SHA: raise ValueError('Full-byte input readback differs')
        shutil.copyfile(candidate, target)
    if sha(target) != ZIP_SHA or metadata(api, DATASET) != dict(private=True, version=1):
        raise ValueError('Readback identity changed')
    return publish(op / 'READBACK.json', dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED',
        ref=DATASET + '/1', sha256=ZIP_SHA, bytes=value['package_bytes']))


def request():
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    check(); value = ApiSaveKernelRequest()
    value.slug = REF; value.new_title = 'act-exact-runtime-cpu001'
    value.text = notebook_path().read_text(encoding='utf8')
    value.language = 'python'; value.kernel_type = 'notebook'; value.is_private = True
    value.enable_gpu = False; value.enable_tpu = False; value.enable_internet = False
    value.dataset_data_sources = [DATASET + '/1']; value.kernel_data_sources = []
    value.session_timeout_seconds = 600
    value.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    return value


def submit(api):
    value = check(); op = BASE / 'lifecycle'
    if op.exists(): raise FileExistsError('Existing lifecycle: reconcile only')
    if input_readback(api)['status'] != 'PRIVATE_VERSION1_FULL_BYTES_VERIFIED':
        raise ValueError('Input readback pending')
    absent(api, 'kernel'); req = request()
    lifecycle.create(op, unit='ACT_EXACT_RUNTIME_CPU_ONLY', kernel_ref=REF,
        notebook_sha256=value['notebook_sha256'], runtime_revision_sha256=value['module_sha256'],
        budget_seconds=600, budget_snapshot_sha256=digest(value))
    atomic(op / 'REQUEST.json', req.to_dict())
    def send():
        with api.build_kaggle_client() as client, single_save_transport(client):
            return client.kernels.kernels_api_client.save_kernel(req).to_dict()
    return lifecycle.save_once(op, send)


def source(api):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    req = ApiGetKernelRequest(); req.user_name = 'lotus30'; req.kernel_slug = REF.split('/')[1]
    return sdk_read(api, 'get_kernel', req).to_dict()


def verify_source(value, submission=None):
    meta = value['metadata']
    if (meta.get('isPrivate') is not True or meta.get('enableGpu', False)
            or meta.get('enableTpu', False) or meta.get('enableInternet', False)
            or meta.get('datasetDataSources') not in ([DATASET], [DATASET + '/1'])):
        raise ValueError('Provider privacy/CPU/offline/input configuration differs')
    if (meta['ref'].removeprefix('/code/') != REF or meta['currentVersionNumber'] != 1
            or code_identity(json.loads(value['blob']['source'])) != code_identity(read(notebook_path()))):
        raise ValueError('Exact original source/ref/version differs')
    if submission and meta['id'] != submission['kernel_id']: raise ValueError('Original provider ID differs')
    return meta


def reconcile(api):
    check(); op = BASE / 'lifecycle'
    if not (op / 'SAVE_ATTEMPT.json').exists(): raise ValueError('No original save attempt')
    value = source(api); meta = verify_source(value)
    # Source identity is evidence for the existing exact ref, never a new save.
    observation = op / ('SOURCE_' + uuid.uuid4().hex + '.json')
    atomic(observation, value)
    state = lifecycle.read_state(op)
    if state['status'] == 'INTENT_CREATED':
        lifecycle.submit(op, kernel_id=meta['id'], version=1, ref=REF)
    submission = read(op / 'SUBMISSION.json'); verify_source(value, submission)
    return dict(status='EXACT_SOURCE_VERIFIED', submission=submission)


def collect(api):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
    check(); op = BASE / 'lifecycle'; submission = read(op / 'SUBMISSION.json')
    before = source(api); verify_source(before, submission)
    req = ApiGetKernelSessionStatusRequest(); req.user_name = 'lotus30'; req.kernel_slug = REF.split('/')[1]
    status = sdk_read(api, 'get_kernel_session_status', req).to_dict()
    after = source(api); verify_source(after, submission)
    attempt = BASE / 'observations' / uuid.uuid4().hex; attempt.mkdir(parents=True)
    atomic(attempt / 'OBSERVATION.json', dict(before=before, status=status, after=after))
    terminal = status['status']
    if terminal not in ('COMPLETE', 'ERROR', 'CANCELLED', 'CANCELED', 'CANCEL_ACKNOWLEDGED'):
        return dict(status=terminal, terminal=False, automatic_replay=False)
    normalized = 'CANCELLED' if terminal.startswith('CANCEL') else terminal
    lifecycle.terminal(op, kernel_id=submission['kernel_id'], version=1, status=normalized)
    files = attempt / 'files'; files.mkdir()
    token = ''; seen = set()
    for unused in range(4):
        names, following = api.kernels_output(REF, path=str(files),
            file_pattern=r'^act_exact_runtime_probe001/CPU_RUNTIME_READBACK[.]json$',
            quiet=True, force=False, page_token=token, page_size=100)
        if not following: break
        if following in seen: raise ValueError('Output cursor repeated')
        seen.add(following); token = following
    else: raise ValueError('Output paging exceeds fixed scope')
    verify_source(source(api), submission)
    result = dict(status='TERMINAL_READBACK_COLLECTED', provider_status=terminal,
        source_verified=True, scientific_admission=False, output=str(files / OUTPUT))
    receipt = files / OUTPUT
    if receipt.exists():
        value = read(receipt)
        result.update(output_sha256=sha(receipt), output_bytes=receipt.stat().st_size,
            runtime_status=value['status'], exact_python=value.get('identity', {}).get('python') == EXPECTED)
        if any(value.get(k) != 0 for k in ('model_calls','native_simulation_calls','gpu_calls','qualification_calls')):
            raise ValueError('Unexpected executed scope')
    else: result['status'] = 'TERMINAL_WITHOUT_RUNTIME_RECEIPT_NO_REPLAY'
    atomic(attempt / 'COLLECTION.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','check','upload','input-readback','submit','reconcile','collect'))
    action = parser.parse_args().action
    if action == 'prepare': result = prepare()
    elif action == 'check': result = check()
    else:
        check()
        if action == 'upload' and (BASE / 'upload').exists(): raise FileExistsError('Reconcile original upload')
        if action == 'submit' and (BASE / 'lifecycle').exists(): raise FileExistsError('Reconcile original save')
        from research.kaggle_adapter_20261024.account import authenticated_api
        api = authenticated_api()
        result = {'upload':upload,'input-readback':input_readback,'submit':submit,
                  'reconcile':reconcile,'collect':collect}[action](api)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try: main()
    except Exception as exc:
        print(json.dumps(dict(status='STOP_RECONCILE_NO_REPLAY',error_type=type(exc).__name__)))
        raise SystemExit(1)
