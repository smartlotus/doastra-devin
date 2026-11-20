"""Root-only ACT019 deployment glue. Import has no provider/credential effects.

Run provider commands with the Windows protected SDK environment. All targets
are single-use; an existing intent or ambiguous response permits reconciliation
only, never another create/save. No token is embedded in a source notebook.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
import traceback
import types
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/'.runtime/act_execution036'
SOURCE = ROOT/'reports/project_status_20261028/act_cloud026/build002'
ARCHIVE_SHA = 'c17e66918c10d7a773a92405ca4cc2c7831823db3b24fc3bbcbe2ad66f2627ee'
KERNEL = 'lotus30/act-source-imitation019-execution036'
INPUT = 'lotus30/act-source-imitation019-source036'
ACCESS = 'lotus30/act-source-imitation019-access036'
ENVIRONMENT = 'lotus30/doastra-original-cp313-environment-20261024-v2/1'
READBACK = BASE/'bootstrap/private/READBACK.json'


def read(path): return json.loads(Path(path).read_bytes())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def failure(error):
    return dict(status='UNKNOWN_RECONCILE_ONLY', error_type=type(error).__name__,
        traceback_locations=[dict(file=Path(f.filename).name, line=f.lineno, function=f.name)
                             for f in traceback.extract_tb(error.__traceback__)])


def save(path, value):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.flush(); os.fsync(f.fileno())


def boundary():
    if (ROOT/'STOP').exists() or (BASE/'STOP').exists():
        raise RuntimeError('STOP_REQUESTED')
    if sha(SOURCE/'source026.bin') != ARCHIVE_SHA:
        raise ValueError('CORRECTED_BUILD002_REQUIRED')


def bootstrap():
    """Isolated routing of original producer, retaining its private ACL checks."""
    path = ROOT/'research/act_time_kaggle_20261026/revision004/input_staging.py'
    spec = importlib.util.spec_from_file_location('act036_original_private_producer', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.STATE = BASE/'bootstrap'
    module.host = types.SimpleNamespace(ROOT=ROOT, BASE=BASE, check=lambda unused: boundary())
    module.TARGETS = {'private': (ACCESS, 'access.json')}
    module.admission = lambda: None
    return module


def render():
    from research.act_continuation_20261027.cloud026.build import emit_notebook
    boundary()
    receipt = read(READBACK)
    stage = BASE/'rendered'
    emit_notebook(SOURCE, stage, readback_receipt=READBACK,
        receipt_sha256=sha(READBACK), dataset_ref=ACCESS+'/1',
        mount='/kaggle/input/datasets/'+ACCESS+'/access.json',
        expires_at_epoch=receipt['expires_at_epoch'], source_sha256=ARCHIVE_SHA)
    upload = stage/'input'; upload.mkdir()
    for name in ('source026.bin', 'BINDING026.json'):
        shutil.copyfile(stage/name, upload/name)
    save(upload/'dataset-metadata.json', dict(id=INPUT, title=INPUT.split('/')[1],
         licenses=[dict(name='other')], isPrivate=True))
    inventory = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in upload.iterdir()}
    save(stage/'STAGING.json', dict(files=inventory, notebook_sha256=sha(stage/'act019_cloud026.ipynb')))
    return dict(status='RENDERED_NOT_PUBLISHED', ref=INPUT)


def check(*, require_live=False):
    boundary(); stage = BASE/'rendered'; record = read(stage/'STAGING.json')
    if set(p.name for p in (stage/'input').iterdir()) != set(record['files']):
        raise ValueError('SOURCE_MEMBERS_CHANGED')
    for name, item in record['files'].items():
        path = stage/'input'/name
        if path.is_symlink() or sha(path) != item['sha256'] or path.stat().st_size != item['bytes']:
            raise ValueError('SOURCE_CHANGED')
    if sha(stage/'act019_cloud026.ipynb') != record['notebook_sha256']:
        raise ValueError('NOTEBOOK_CHANGED')
    binding = read(stage/'input/BINDING026.json')
    if binding['archive_sha256'] != ARCHIVE_SHA or binding['short_bootstrap']['readback_receipt_sha256'] != sha(READBACK):
        raise ValueError('ORIGINAL_BINDING_CHANGED')
    if require_live and binding['short_bootstrap']['expires_at_epoch'] <= time.time()+960:
        raise TimeoutError('ORIGINAL_BOOTSTRAP_EXPIRED_NO_REPLAY')
    return record


def publish(api):
    from research.can_kaggle_20261026.dispatch032.provider_compat import absent
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    check(require_live=True); op = BASE/'source-publication'; op.mkdir(exist_ok=False)
    save(op/'INTENT.json', dict(ref=INPUT, private=True, version=1, automatic_replay=False,
         staging_sha256=sha(BASE/'rendered/STAGING.json')))
    # On Windows these are ACL-protected paths. Never route this through DrvFS.
    temp = bootstrap().protected_new(op/'temporary'); protect(temp, verify=True)
    original_retry, original_temp = api.with_retry, tempfile.tempdir
    original_attempts = api.MAX_UPLOAD_RESUME_ATTEMPTS
    def once(function, *args, **kwargs):
        kwargs['max_retries'] = 1
        return original_retry(function, *args, **kwargs)
    try:
        absent(api, 'dataset', INPUT); boundary()
        api.with_retry = once; api.MAX_UPLOAD_RESUME_ATTEMPTS = 1; tempfile.tempdir = str(temp)
        with bootstrap().quiet():
            api.dataset_create_new(str(BASE/'rendered/input'), public=False, quiet=True,
                                   convert_to_csv=False, dir_mode='skip')
        save(op/'RETURNED.json', dict(status='CREATE_RETURNED_READBACK_REQUIRED'))
    except BaseException as error:
        save(op/'UNKNOWN.json', failure(error))
        raise
    finally:
        api.with_retry = original_retry; api.MAX_UPLOAD_RESUME_ATTEMPTS = original_attempts
        tempfile.tempdir = original_temp
    return dict(status='CREATE_RETURNED_READBACK_REQUIRED')


def source_readback(api):
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata, indexed_files
    record = check(); op = BASE/'source-publication'
    if read(op/'INTENT.json') != dict(ref=INPUT, private=True, version=1, automatic_replay=False,
            staging_sha256=sha(BASE/'rendered/STAGING.json')):
        raise ValueError('ORIGINAL_SOURCE_INTENT_REQUIRED')
    files = {k:v for k,v in record['files'].items() if k != 'dataset-metadata.json'}
    if metadata(api, INPUT) != dict(private=True, version=1) or indexed_files(api, INPUT+'/1') != {k:v['bytes'] for k,v in files.items()}:
        raise ValueError('EXACT_PRIVATE_SOURCE_VERSION1_REQUIRED')
    dest = op/'readback'/uuid.uuid4().hex; dest.mkdir(parents=True, exist_ok=False)
    for name, item in files.items():
        with bootstrap().quiet():
            api.dataset_download_file(INPUT+'/1', name, path=str(dest), quiet=True, force=False, unzip=False)
        path = dest/name
        if not path.exists():
            with zipfile.ZipFile(dest/(name+'.zip')) as archive:
                if archive.namelist() != [name] or archive.getinfo(name).file_size != item['bytes']:
                    raise ValueError('SOURCE_DOWNLOAD_MEMBERS')
                with archive.open(name) as src, path.open('xb') as out: shutil.copyfileobj(src, out)
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError('FULL_SOURCE_READBACK_DIFFERS')
    if metadata(api, INPUT) != dict(private=True, version=1): raise ValueError('SOURCE_VERSION_CHANGED')
    result = dict(ref=INPUT+'/1', files=files, full_byte_readback_verified=True, private=True)
    if (op/'READBACK.json').exists():
        if read(op/'READBACK.json') != result: raise ValueError('ORIGINAL_READBACK_CHANGED')
    else: save(op/'READBACK.json', result)
    return result


def request_fields():
    check(require_live=True)
    return dict(slug=KERNEL, new_title='ACT source imitation019 fixed 384 forwards',
        text=(BASE/'rendered/act019_cloud026.ipynb').read_text(encoding='utf8'), language='python',
        kernel_type='notebook', is_private=True, enable_gpu=True, enable_tpu=False,
        enable_internet=True, dataset_data_sources=[INPUT+'/1', ACCESS+'/1', ENVIRONMENT],
        session_timeout_seconds=2400, machine_shape='NvidiaTeslaT4')


def submit(api):
    if (BASE/'submission').exists(): raise FileExistsError('Original save exists; reconcile only')
    from research.can_kaggle_20261026.dispatch032.provider_compat import absent, single_save_transport
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.kaggle_adapter_20261024.resource_policy import build_policy, validate_policy
    from research.b1_objective017_deployment.request import sdk_request
    record = check(require_live=True); files = {k:v for k,v in record['files'].items() if k != 'dataset-metadata.json'}
    if read(BASE/'source-publication/READBACK.json') != dict(ref=INPUT+'/1', files=files, full_byte_readback_verified=True, private=True):
        raise ValueError('ACTUAL_SOURCE_READBACK_REQUIRED')
    for ref in (INPUT, ACCESS, ENVIRONMENT[:-2]):
        if metadata(api, ref) != dict(private=True, version=1): raise ValueError('PRIVATE_INPUT_CHANGED')
    policy = build_policy(KERNEL.split('/')[1], purpose='Original ACT019 96 anchors x 4 models',
                          lease_seconds=2400, shutdown_reserve_seconds=600, max_total_wall_seconds=2400)
    if validate_policy(policy): raise ValueError('INVALID_FINITE_POLICY')
    with api.build_kaggle_client() as client:
        quota = client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
    available = [getattr(quota,k).total_seconds() for k in ('total_time_allowed','time_used','time_reserved')]
    if any(not math.isfinite(v) or v<0 for v in available) or available[0]-available[1]-available[2] < 2400:
        raise ValueError('INSUFFICIENT_EXISTING_QUOTA_NO_PURCHASE')
    absent(api, 'kernel', KERNEL); fields = request_fields(); op = BASE/'submission'; op.mkdir(exist_ok=False)
    save(op/'INTENT.json', dict(ref=KERNEL, version=1, notebook_sha256=record['notebook_sha256'],
         automatic_replay=False, authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
         cancellation='Finite CLI batch; exact URL manual cancellation fallback; no immediate API stop claim',
         manual_url='https://www.kaggle.com/code/'+KERNEL, policy=policy))
    save(op/'DISPATCH_CLOCK.json', dict(submitted_at_epoch=time.time(), total_seconds=2400))
    try:
        boundary()
        with api.build_kaggle_client() as client, single_save_transport(client), bootstrap().quiet():
            raw = client.kernels.kernels_api_client.save_kernel(sdk_request(fields)).to_dict()
        save(op/'ACTUAL_SAVE_RESPONSE.json', raw)
        if (raw['ref'].removeprefix('/code/'), raw['versionNumber']) != (KERNEL, 1) or not raw['kernelId']:
            raise ValueError('ACTUAL_FIRST_VERSION_IDENTITY_REQUIRED')
        return dict(status='SUBMITTED_NOT_ACCEPTED', ref=KERNEL, version=1)
    except BaseException as error:
        save(op/'UNKNOWN.json', failure(error))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['init', 'access-create', 'access-readback', 'render', 'source-create', 'source-readback', 'submit'])
    for name in ('access','staging','readback','temporary'): p.add_argument('--'+name)
    a = p.parse_args(); boundary()
    if a.command == 'render': return render()
    if os.name != 'nt': raise ValueError('WINDOWS_PROTECTED_UPLOADER_REQUIRED')
    module = bootstrap()
    if a.command == 'init':
        module.protected_new(BASE)
        return dict(status='PROTECTED_LOCAL_STAGING_CREATED_NO_PROVIDER_CALL')
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    protect(BASE, verify=True)
    if a.command == 'access-create':
        if not all((a.access,a.staging,a.readback,a.temporary)): raise ValueError('EXPLICIT_PROTECTED_PATHS_REQUIRED')
        module.payload('private', a.access)
    from research.kaggle_adapter_20261024.account import authenticated_api
    with module.quiet(): api = authenticated_api()
    if a.command == 'access-create': return module.create_once(api,'private',a.staging,a.readback,a.temporary,a.access)
    if a.command == 'access-readback': return module.readback(api,'private')
    return {'source-create':publish, 'source-readback':source_readback, 'submit':submit}[a.command](api)


if __name__ == '__main__':
    try: print(json.dumps(main()))
    except Exception as error:
        result=failure(error)
        if BASE.is_dir(): save(BASE/('ERROR_'+uuid.uuid4().hex+'.json'),result)
        print(json.dumps(result)); raise SystemExit(1) from None
