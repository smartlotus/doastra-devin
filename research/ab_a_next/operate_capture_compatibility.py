"""Freeze, stage and reconcile one original-observation cloud comparison."""
import argparse
import ast
import base64
import copy
import hashlib
import json
import lzma
from pathlib import Path, PurePosixPath
import sys
import time
import zlib

import operate_native_live as live
from capture_compatibility_cloud import validate
from operate_live_stop_rehearsal import drive_session

audit = live.audit
RUN = 'ab_a_next_capture_20261115_001'
PLAN = audit.TASK/'plans/20261112_ab_a_next/capture_compatibility_001'
REPORT = audit.TASK/'reports/ab_a_next/capture_compatibility_001'
audit.FOLDER = audit.PROJECT/'.runtime/ab_a_cloud'/RUN
DRAFT, VERSION = 16, 17
SOURCE_INPUT_RUN = 'ab_a_next_capture_20261115_001'
PREVIOUS_VERSION = 15
PREVIOUS_NOTEBOOK = audit.TASK/'plans/20261112_ab_a_next/native_live_004/notebook.ipynb'


def configure_revision(revision):
    global RUN, PLAN, REPORT, DRAFT, VERSION, PREVIOUS_VERSION, PREVIOUS_NOTEBOOK
    if revision == 1:
        return
    if revision != 2:
        raise ValueError('Unsupported capture preparation revision')
    RUN = 'ab_a_next_capture_20261115_002'
    PLAN = audit.TASK/'plans/20261112_ab_a_next/capture_compatibility_002'
    REPORT = audit.TASK/'reports/ab_a_next/capture_compatibility_002'
    audit.FOLDER = audit.PROJECT/'.runtime/ab_a_cloud'/RUN
    DRAFT, VERSION = 17, 18
    PREVIOUS_VERSION = 16
    PREVIOUS_NOTEBOOK = audit.TASK/'plans/20261112_ab_a_next/capture_compatibility_001/notebook.ipynb'


def binding():
    spec = audit.read(PLAN/'SPEC.json')
    prepared = audit.read(PLAN/'PREPARED.json')
    body = (PLAN/'notebook.ipynb').read_bytes()
    validate(spec)
    if prepared['binding'] != spec['binding'] or hashlib.sha256(body).hexdigest() != prepared['notebook_sha256']:
        raise ValueError('Exact capture comparison source differs')
    return spec, prepared, body


def prepare():
    audit.guard()
    accepted = audit.read(audit.TASK/'reports/ab_a_next/native_live_004/ACCEPTANCE.json')
    if accepted['status'] != 'NATIVE_LIVE_CONTROL_QUALIFICATION_ACCEPTED' or accepted['compute']['version'] != 15:
        raise ValueError('Reconcile the original terminal v15 first')
    original = audit.TASK/'plans/20261112_ab_a_next/native_live_004'
    old = audit.read(original/'SPEC.json')
    modules = None
    for code in live.cells((original/'notebook.ipynb').read_bytes()):
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'bundle' for t in node.targets):
                packed = base64.b64decode(ast.literal_eval(node.value.args[0]))
                if hashlib.sha256(packed).hexdigest() != old['source_bundle']['sha256']:
                    raise ValueError('Original frozen runtime bundle differs')
                modules = {name: base64.b64decode(value) for name, value in json.loads(lzma.decompress(packed)).items()}
    if modules is None or {name: hashlib.sha256(body).hexdigest() for name, body in modules.items()} != old['modules']:
        raise ValueError('Original runtime module identity differs')
    for name in ('capture_compatibility_worker.py', 'capture_compatibility_cloud.py'):
        modules[name] = Path(__file__).with_name(name).read_bytes()
    backend = (audit.PROJECT/'src/spatial/backend.py').read_bytes()
    if hashlib.sha256(backend).hexdigest() != 'a9d7d9ee586ec6cae47e9077cfa0e912eab4c6a5fd80699ac73e281a1de5206b':
        raise ValueError('Historical backend source differs')
    modules['historical_spatial_backend.py'] = backend
    identity_path = audit.FOLDER/'DRIVE_IDS.json'
    if not identity_path.exists():
        with drive_session().request('GET', live.FILES+'/generateIds',
                params={'count': 1, 'space': 'drive'}) as response:
            reserved_id, = response.json()['ids']
        audit.write(identity_path, dict(run_id=RUN, folder_id=live.FOLDER_ID, archive_id=reserved_id))
    identities = audit.read(identity_path)
    if identities['run_id'] != RUN or identities['folder_id'] != live.FOLDER_ID:
        raise ValueError('Reserved capture archive belongs to another scope')
    recovery = audit.read(audit.TASK/'reports/ab_a_next/image_exclusion_preparation_001/SOURCE_RECOVERY_002.json')
    cohorts = []
    for label, origin in [('G03', 'g03_peval_v2_92059f43fbd0'), ('G04', 'g04_fewstep_9efc1be07c05')]:
        source_folder = audit.PROJECT/'.runtime/ab_a_cloud'/SOURCE_INPUT_RUN
        uploaded = audit.read(source_folder/(label+'_SOURCE_UPLOAD_RECEIPT.json'))
        if uploaded['provider_readback'] != 'FULL_BYTE_SHA256_PASS':
            raise ValueError('Original observation source requires full byte verification')
        manifest_path = audit.PROJECT/'runs'/origin/'OBSERVATION_MANIFEST.json'
        manifest = manifest_path.read_bytes()
        expected = next(row for row in recovery['cohorts'] if row['run_id'] == origin)
        if (len(manifest) != expected['observation_manifest']['bytes']
                or hashlib.sha256(manifest).hexdigest() != expected['observation_manifest']['sha256']
                or uploaded['sha256'] != expected['observation_npz']['sha256']):
            raise ValueError('Original capture source pin differs')
        cohorts.append(dict(name=label, run_id=origin,
            npz=dict(name=label+'.npz', bytes=uploaded['bytes'], sha256=uploaded['sha256']),
            drive_source={key: uploaded[key] for key in ('name', 'file_id', 'bytes', 'sha256')},
            observation_manifest=dict(name=label+'_OBSERVATION_MANIFEST.json', bytes=len(manifest),
                sha256=hashlib.sha256(manifest).hexdigest(), data_base64=base64.b64encode(manifest).decode(),
                document=json.loads(manifest))))
    bundle = lzma.compress(json.dumps({name: base64.b64encode(body).decode() for name, body in
                         sorted(modules.items())}, separators=(',', ':')).encode(), preset=6)
    spec = dict(schema='ab-a-original-capture-compatibility-v1', run_id=RUN,
        folder_id=identities['folder_id'], archive_id=identities['archive_id'],
        runtime=copy.deepcopy(old['runtime']), cohorts=cohorts,
        historical_backend_sha256=hashlib.sha256(backend).hexdigest(),
        historical_environment_resources=list(recovery['matched_environment_resources'].values()),
        modules={name: hashlib.sha256(body).hexdigest() for name, body in modules.items()},
        source_bundle=dict(name=RUN+'_source.json.xz', bytes=len(bundle), sha256=hashlib.sha256(bundle).hexdigest()),
        active_seconds=600, finalization_seconds=120, min_free_bytes=12*1024**3, evidence_cap_bytes=64*1024**2,
        native_reset_cap=50, native_forward_cap=100, renders_cap=200, model_compilation_cap=1,
        physics_steps_cap=0, policy_queries_cap=0, optimizer_updates_cap=0, new_Y_labels=0,
        condition=dict(id='home', kind='home', delta=[0., 0.]),
        comparison='ALL_ORIGINAL_ARRAYS_EXACT_EQUALITY_AND_DESCRIPTIVE_DIFFERENCES_NO_FITTING',
        authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112',
        formal_A2_execution_enabled=False, automatic_replay=False)
    spec['binding'] = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    validate(spec)
    raw = json.dumps(spec, separators=(',', ':')).encode()
    code = f'''from pathlib import Path,PurePosixPath
import base64,hashlib,json,lzma,sys,zlib
assert Path.cwd().resolve()==Path('/kaggle/working')
sys.dont_write_bytecode=True
body=zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(raw,9)).decode()!r}))
assert hashlib.sha256(body).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}
spec=json.loads(body)
bundle=base64.b64decode({base64.b64encode(bundle).decode()!r})
assert len(bundle)==spec['source_bundle']['bytes'] and hashlib.sha256(bundle).hexdigest()==spec['source_bundle']['sha256']
working=Path('/kaggle/working')
with (working/spec['source_bundle']['name']).open('xb') as stream:stream.write(bundle)
source=working/(spec['run_id']+'_source');source.mkdir(exist_ok=False)
encoded=json.loads(lzma.decompress(bundle));assert encoded.keys()==spec['modules'].keys()
for name,value in encoded.items():
 relative=PurePosixPath(name);assert not relative.is_absolute() and '..' not in relative.parts and '\\\\' not in name
 body=base64.b64decode(value);assert hashlib.sha256(body).hexdigest()==spec['modules'][name]
 target=source.joinpath(*relative.parts);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(body)
sys.path.insert(0,str(source))
try:
 from kaggle_secrets import UserSecretsClient
 from capture_compatibility_cloud import cloud_job
 credential=json.loads(UserSecretsClient().get_secret({live.SECRET!r}))
 result=cloud_job(spec,source,credential)
 print('CAPTURE_COMPARISON_FINISHED',result['failure'] is None)
except Exception as error:
 from qualification_process import publish
 publish(working/'CAPTURE_FAILURE.json',dict(run_id=spec['run_id'],error_type=type(error).__name__,automatic_replay=False))
 print('CAPTURE_COMPARISON_INCOMPLETE',type(error).__name__)
'''
    compile(code, 'capture_compatibility_notebook', 'exec')
    body = (json.dumps(dict(nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')),
        cells=[dict(cell_type='code', id='capture-compatibility', metadata={}, execution_count=None,
                    outputs=[], source=code.splitlines(keepends=True))]), separators=(',', ':'))+'\n').encode()
    prior = audit.read(original/'PREPARED.json')
    prepared = dict(run_id=RUN, ref=live.REF, kernel_id=live.KERNEL, draft_version=DRAFT, editor_version=VERSION,
        notebook_sha256=hashlib.sha256(body).hexdigest(), binding=spec['binding'],
        dataset_sources=prior['dataset_sources'], kernel_sources=[], session_timeout_seconds=900,
        secret_name=live.SECRET, is_private=True, enable_gpu=True, enable_internet=True, automatic_replay=False)
    if len(body) > 512*1024:
        raise ValueError('Capture notebook exceeds bounded source size')
    PLAN.mkdir(exist_ok=True)
    path = PLAN/'notebook.ipynb'
    if path.exists() and path.read_bytes() != body:
        raise ValueError('Reconcile the existing frozen capture notebook')
    for name, record in [('SPEC.json', spec), ('PREPARED.json', prepared)]:
        record_path = PLAN/name
        if record_path.exists() and audit.read(record_path) != record:
            raise ValueError('Reconcile the existing frozen capture '+name)
        if not record_path.exists():
            audit.write(record_path, record)
    if not path.exists():
        with path.open('xb') as stream:
            stream.write(body)
    return dict(status='CAPTURE_COMPARISON_PREPARED_NOT_SUBMITTED', run_id=RUN, notebook_bytes=len(body))


def draft(api):
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from operate_native_qualification import quota
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiSaveKernelRequest, KernelExecutionType
    audit.guard()
    spec, prepared, body = binding()
    intent = audit.FOLDER/'DRAFT_SAVE_INTENT.json'
    if intent.exists():
        raise ValueError('Reconcile the same capture Quick Save')
    old = sdk_read(api, 'get_kernel', live.query(ApiGetKernelRequest))
    previous = PREVIOUS_NOTEBOOK
    if (old.metadata.id != live.KERNEL or old.metadata.current_version_number != PREVIOUS_VERSION
            or not old.metadata.is_private or live.cells(old.blob.source) != live.cells(previous.read_bytes())):
        raise ValueError('Reconcile the exact predecessor before capture staging')
    predecessor_state = sdk_read(api, 'get_kernel_session_status',
                                live.query(ApiGetKernelSessionStatusRequest, PREVIOUS_VERSION)).status.name
    if predecessor_state != 'COMPLETE':
        raise ValueError('Predecessor has active or unreconciled compute')
    for source in prepared['dataset_sources']:
        ref, version = source.rsplit('/', 1)
        if metadata(api, ref) != dict(private=True, version=int(version)):
            raise ValueError('Pinned cloud dataset changed')
    resource = quota(api)
    if resource['remaining_gpu_seconds'] < 900:
        return dict(status='RESOURCE_WAIT', resource=resource)
    audit.write(intent, dict(run_id=RUN, target_version=DRAFT, source_sha256=prepared['notebook_sha256'],
                            resource=resource, automatic_replay=False))
    request = ApiSaveKernelRequest()
    request.id, request.slug = live.KERNEL, live.REF
    request.new_title = live.REF.split('/')[1]
    request.text, request.language, request.kernel_type = body.decode(), 'python', 'notebook'
    request.is_private, request.enable_gpu, request.enable_tpu, request.enable_internet = True, True, False, True
    request.dataset_data_sources, request.kernel_data_sources = prepared['dataset_sources'], []
    request.session_timeout_seconds, request.kernel_execution_type = 900, KernelExecutionType.QUICK_SAVE
    audit.guard()
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    result = dict(ref=saved['ref'].removeprefix('/code/'), kernel_id=saved['kernelId'], version=saved['versionNumber'])
    audit.write(audit.FOLDER/'DRAFT_SAVE_RESPONSE.json', result)
    if result != dict(ref=live.REF, kernel_id=live.KERNEL, version=DRAFT):
        raise ValueError('Capture saved identity differs')
    return dict(result, status='PRIVATE_CAPTURE_QUICK_SAVE_ONLY')


def inspect(api):
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiGetKernelSessionStatusRequest
    _, prepared, body = binding()
    value = sdk_read(api, 'get_kernel', live.query(ApiGetKernelRequest))
    version = value.metadata.current_version_number
    if version not in {DRAFT, VERSION}:
        raise ValueError('Reconcile the exact capture version')
    exact = sdk_read(api, 'get_kernel', live.query(ApiGetKernelRequest, version))
    m = exact.metadata
    expected_sources = sorted(source.rsplit('/', 1)[0] for source in prepared['dataset_sources'])
    if (m.id != live.KERNEL or m.ref != live.REF or not m.is_private or not m.enable_gpu
            or m.enable_tpu or not m.enable_internet or m.current_version_number != version
            or sorted(m.dataset_data_sources) != expected_sources or m.kernel_data_sources
            or live.cells(exact.blob.source) != live.cells(body)):
        raise ValueError('Capture source, attachments, GPU or privacy differs')
    if version == DRAFT:
        return dict(status='AWAITING_EDITOR_SAVE', version=DRAFT)
    status = sdk_read(api, 'get_kernel_session_status', live.query(ApiGetKernelSessionStatusRequest, VERSION)).status.name
    return dict(status=status, version=VERSION)


def collect(api):
    import requests
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    from capture_compatibility_worker import CAMERAS, CAPS, JOINTS
    observed = inspect(api)
    if observed['status'] != 'COMPLETE':
        return observed
    spec, prepared, _ = binding()
    with api.build_kaggle_client() as client:
        files = client.kernels.kernels_api_client.list_kernel_session_output(
            live.query(ApiListKernelSessionOutputRequest, VERSION)).files
    compact = {}
    wanted = {'CAPTURE_RECEIPT.json', 'CAPTURE_FAILURE.json', 'NATIVE_LIVE_ARCHIVE_INTENT.json'}
    for item in files:
        if item.file_name not in wanted:
            continue
        if item.file_name in compact:
            raise ValueError('Duplicate compact capture output')
        with requests.get(item.url, stream=True, timeout=(15, 30)) as response:
            response.raise_for_status()
            body = response.raw.read(128*1024+1, decode_content=True)
        if len(body) > 128*1024:
            raise ValueError('Capture receipt exceeds compact bound')
        compact[item.file_name] = json.loads(body)
        audit.write(audit.FOLDER/item.file_name, compact[item.file_name])
    receipt = compact.get('CAPTURE_RECEIPT.json')
    if not receipt:
        return dict(observed, accepted=False, failure=compact.get('CAPTURE_FAILURE.json'),
                    same_run_archive_intent=compact.get('NATIVE_LIVE_ARCHIVE_INTENT.json') is not None)
    archive, uploaded = receipt['archive'], receipt['uploaded']
    if (receipt['run_id'] != RUN or receipt['binding'] != spec['binding']
            or receipt['status'] != uploaded['provider_readback'] or receipt['status'] != 'FULL_BYTE_SHA256_PASS'
            or uploaded['file_id'] != spec['archive_id']
            or any(uploaded[key] != archive[key] for key in ('name', 'bytes', 'sha256'))
            or not 0 < archive['bytes'] <= spec['evidence_cap_bytes']
            or archive['name'] != f"doastra_{RUN}_{archive['sha256'][:16]}.tar.gz"
            or compact.get('NATIVE_LIVE_ARCHIVE_INTENT.json') != dict(archive=archive, file_id=spec['archive_id'])):
        raise ValueError('Capture archive or run identity differs')
    manifest = {row['name']: row for row in archive['files']}
    if len(manifest) != len(archive['files']) or not 0 < len(manifest) <= 96:
        raise ValueError('Capture archive member inventory differs')
    with drive_session().request('GET', live.FILES+'/'+uploaded['file_id'], params={
            'fields': 'id,name,size,parents,shared,trashed,sha256Checksum'}) as response:
        metadata = response.json()
    if (metadata['id'] != spec['archive_id'] or metadata['name'] != uploaded['name']
            or int(metadata['size']) != uploaded['bytes'] or metadata['sha256Checksum'] != uploaded['sha256']
            or metadata['parents'] != [spec['folder_id']] or metadata['shared'] or metadata['trashed']):
        raise ValueError('Capture durable metadata differs')
    audit.write(audit.FOLDER/'DURABILITY.json', dict(run_id=RUN, binding=spec['binding'],
                status=receipt['status'], uploaded=uploaded, metadata=metadata, automatic_replay=False))
    if receipt['failure'] is not None:
        return dict(observed, accepted=False, failure=receipt['failure'], archive=uploaded)
    child = receipt['result']
    payload = child['payload']
    if (child['status'] != 'CHILD_RETURNED'
            or child['identity']['source_sha256'] != spec['modules']['capture_compatibility_worker.py']
            or payload['run_id'] != RUN or payload['binding'] != spec['binding']):
        raise ValueError('Capture worker identity differs')
    committed = payload['committed']
    if (payload['status'] != 'CAPTURE_COMPATIBILITY_COMPUTED' or payload['failure'] is not None
            or payload['completed_captures'] != 50 or payload['compared_images'] != 100
            or payload['compared_scalars'] != 250 or payload['pending']
            or payload['reserved'] != committed or not 0 < committed['name_lookups'] <= CAPS['name_lookups']
            or any(committed[key] != cap for key, cap in CAPS.items() if key != 'name_lookups')
            or any(payload[key] != 0 for key in ('new_Y_labels', 'physics_steps', 'policy_queries', 'optimizer_updates'))
            or payload['physical_exclusions_admitted'] is not False or payload['formal_A2_execution_enabled'] is not False):
        return dict(observed, accepted=False, worker_status=payload['status'],
                    worker_failure=payload['failure'], archive=uploaded)
    for cohort in spec['cohorts']:
        for key in ('npz', 'observation_manifest'):
            pin = cohort[key]
            member = 'observations/'+pin['name']
            if manifest.get(member) != dict(name=member, bytes=pin['bytes'], sha256=pin['sha256']):
                raise ValueError('Archived original observation source differs')
    metrics = payload.get('cohort_field_metrics')
    if metrics is not None:
        if (set(metrics) != {row['name'] for row in spec['cohorts']}
                or any(set(fields) != set(CAMERAS+JOINTS) for fields in metrics.values())
                or any(row['compared'] != 25 or not 0 <= row['exact_bytes'] <= 25
                       for fields in metrics.values() for row in fields.values())
                or sum(fields[key]['exact_bytes'] for fields in metrics.values() for key in CAMERAS) != payload['exact_image_matches']
                or sum(fields[key]['exact_bytes'] for fields in metrics.values() for key in JOINTS) != payload['exact_scalar_matches']):
            raise ValueError('Capture field result denominators or exact-match totals differ')
    elif DRAFT == 17:
        raise ValueError('Capture revision 2 field metrics are missing')
    worker_root = PurePosixPath(child['identity']['evidence'])
    for artifact in payload['artifacts']:
        relative = PurePosixPath(artifact['path']).relative_to(worker_root)
        member = (PurePosixPath('worker')/relative).as_posix()
        if manifest.get(member) != dict(name=member, bytes=artifact['bytes'], sha256=artifact['sha256']):
            raise ValueError('Archived capture worker artifact differs')
    accepted = dict(status='CAPTURE_COMPARISON_EXECUTION_AND_DURABILITY_ACCEPTED',
        compute=dict(ref=live.REF, kernel_id=live.KERNEL, version=VERSION, provider_status=observed['status'],
                     notebook_sha256=prepared['notebook_sha256']), receipt=receipt, metadata=metadata,
        formal_A2_execution_enabled=False, physical_exclusions_admitted=False,
        local_raw_archive=False, automatic_replay=False)
    audit.write(audit.FOLDER/'ACCEPTANCE.json', accepted)
    return dict(status=accepted['status'], exact_image_matches=payload['exact_image_matches'],
        exact_scalar_matches=payload['exact_scalar_matches'], archive=uploaded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('prepare', 'draft', 'inspect', 'collect', 'watch'))
    parser.add_argument('--revision', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    configure_revision(args.revision)
    sys.path.insert(0, str(audit.PROJECT))
    if args.operation == 'prepare':
        with audit.writer():
            result = prepare()
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api
        api = authenticated_api()
        if args.operation == 'watch':
            deadline, active, previous = time.monotonic()+7200, False, None
            while time.monotonic() < deadline:
                with audit.writer():
                    result = inspect(api)
                    if result['status'] == 'COMPLETE':
                        result = collect(api)
                        break
                if result['status'] != previous:
                    print(json.dumps(result), flush=True)
                    previous = result['status']
                if result['status'] in {'ERROR', 'CANCELLED', 'CANCEL_ACKNOWLEDGED'}:
                    break
                if result['status'] == 'RUNNING' and not active:
                    deadline, active = time.monotonic()+960, True
                time.sleep(min(6, max(0, deadline-time.monotonic())))
            else:
                result = dict(status='OBSERVATION_WINDOW_EXPIRED', last_provider_status=previous, automatic_replay=False)
        else:
            with audit.writer():
                result = globals()[args.operation](api)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
