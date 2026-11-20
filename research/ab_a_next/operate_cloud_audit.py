"""Single-writer, single-Save CPU audit dispatch and bounded result collection."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys


TASK = Path(__file__).resolve().parents[2]
PROJECT = TASK.parents[1]
PROPOSAL = TASK/'plans/20261112_ab_a_next/cloud_audit_002'
RUN = 'ab_a_next_a1_population_20261112_002'
FOLDER = PROJECT/'.runtime/ab_a_cloud'/RUN
AUTH = TASK/'plans/20261112_ab_a_next/AUTHORIZATION_001.json'


def configure(path):
    """Select one immutable task proposal, never infer a latest run."""
    global PROPOSAL,RUN,FOLDER
    path=Path(path).resolve()
    if not path.is_relative_to((TASK/'plans/20261112_ab_a_next').resolve()):
        raise ValueError('Proposal must be within the owned A-line plan namespace')
    value=read(path/'PROPOSAL.json')
    if not (re.fullmatch(r'ab_a_next_a[12]_[a-z_]+_20[0-9]{6}_[0-9]{3}',value['run_id'])
            or re.fullmatch(r'ab_a_next_a2_scoped_pilot_20261116_s0[1-8]',value['run_id'])):
        raise ValueError('Explicit immutable cloud run identity required')
    PROPOSAL,RUN,FOLDER=path,value['run_id'],PROJECT/'.runtime/ab_a_cloud'/value['run_id']


def sha(body):
    return hashlib.sha256(body).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    body = (json.dumps(value, indent=2, allow_nan=False)+'\n').encode()
    if path.exists():
        if path.read_bytes() != body:
            raise FileExistsError('Reconcile the existing immutable artifact')
        return
    pending = path.with_suffix(path.suffix+'.part')
    with pending.open('xb') as stream:
        stream.write(body)
    pending.replace(path)


@contextmanager
def writer():
    import msvcrt
    FOLDER.mkdir(parents=True, exist_ok=True)
    with (FOLDER/'.writer.lock').open('a+b') as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def guard():
    for path in (PROJECT/'STOP', FOLDER/'STOP', TASK/'reports/ab_a_next/STOP'):
        if path.exists():
            raise RuntimeError('A scoped STOP applies')
    authorization = read(AUTH)
    if authorization['status'] != 'USER_EXPLICITLY_AUTHORIZED' or not authorization['cpu_audit_and_drive_archive']:
        raise ValueError('Exact user authority is required')
    return authorization


def proposal():
    value = read(PROPOSAL/'PROPOSAL.json')
    dataset_sources(value)
    gpu = value['enable_gpu']
    if gpu:
        if value['schema'] == 'ab-a-next-scoped-pilot-gpu-proposal-v1':
            from scoped_pilot_cloud import FAMILY, REF_PREFIX, LEASE_SECONDS, validate
            match = re.fullmatch(re.escape(FAMILY)+r'_s(0[1-8])', value['run_id'])
            expected_ref = REF_PREFIX+match.group(1) if match else None
        else:
            from scoped_throughput_cloud import LEASE_SECONDS, RUN_REFS, validate
            expected_ref = RUN_REFS.get(value['run_id'])
        if (expected_ref != value['ref'] or value['execution_enabled'] is not False
                or value['machine_shape'] != 'NvidiaTeslaT4' or value['session_timeout_seconds'] != LEASE_SECONDS):
            raise ValueError('Exact bounded GPU proposal required')
        validate(read(PROPOSAL/'INPUTS.json'))
    if (value['run_id'] != RUN or value['enable_internet']
            or sha((PROPOSAL/'notebook.ipynb').read_bytes()) != value['notebook']['sha256']
            or sha((TASK/value['parser']['path']).read_bytes()) != value['parser']['sha256']
            or sha((PROPOSAL/'INPUTS.json').read_bytes()) != value['inputs']['pins_sha256']):
        raise ValueError('Prepared immutable input or source differs')
    for pin in value.get('code_pins',[]):
        body=(TASK/pin['path']).read_bytes()
        if len(body)!=pin['bytes'] or sha(body)!=pin['sha256']:
            raise ValueError('Additional frozen CPU code identity differs')
    return value


def dataset_sources(value):
    """CPU jobs may mount explicitly versioned existing cloud inputs."""
    sources=value.get('dataset_sources',[])
    if (not isinstance(sources,list) or len(sources)>8
            or any(not isinstance(s,str) or not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+/[1-9][0-9]*',s) for s in sources)
            or len(set(sources))!=len(sources)):
        raise ValueError('Explicit immutable dataset versions required')
    return sources


def query(kind, ref):
    request = kind()
    request.user_name, request.kernel_slug = ref.split('/')
    request.version_label = 'v1'
    return request


def launch(api):
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    authorization, frozen = guard(), proposal()
    if any(path.name != '.writer.lock' for path in FOLDER.iterdir()):
        raise FileExistsError('Existing run: observe/reconcile only, never Save again')
    absence = targeted_absence(api, frozen['ref'], {'ref':'lotus30/doastra-ab-a-pair-20261111-002'})
    gpu = frozen['enable_gpu']
    if gpu:
        from operate_native_qualification import quota as gpu_quota
        from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest
        for source in dataset_sources(frozen):
            ref, version = source.rsplit('/', 1)
            if metadata(api, ref) != dict(private=True, version=int(version)):
                raise ValueError('Pinned private engineering dataset differs')
        kernel_outputs = frozen.get('kernel_source_outputs')
        if kernel_outputs is not None:
            if kernel_outputs.keys() != set(frozen['kernel_sources']):
                raise ValueError('Explicit required engineering kernel outputs differ')
            for source, filename in kernel_outputs.items():
                ref, version = source.rsplit('/',1)
                check = query(ApiGetKernelSessionStatusRequest, ref)
                check.version_label = 'v'+version
                if sdk_read(api, 'get_kernel_session_status', check).status.name != 'COMPLETE':
                    raise ValueError('Exact engineering input version is not complete')
                output = query(ApiListKernelSessionOutputRequest, ref)
                output.version_label = 'v'+version
                with api.build_kaggle_client() as client:
                    files = client.kernels.kernels_api_client.list_kernel_session_output(output).files
                if sum(item.file_name == filename for item in files) != 1:
                    raise ValueError('Exact engineering input archive is missing or ambiguous')
        quota = gpu_quota(api)
        if quota['remaining_gpu_seconds'] < frozen['session_timeout_seconds']:
            return dict(status='RESOURCE_WAIT', run_id=RUN, quota=quota,
                        required_gpu_seconds=frozen['session_timeout_seconds'], save_attempted=False)
    else:
        quota = sdk_read(api, 'get_accelerator_quota_statistics').to_dict()
    binding = dict(run_id=RUN, ref=frozen['ref'], proposal_sha256=sha((PROPOSAL/'PROPOSAL.json').read_bytes()),
        notebook_sha256=frozen['notebook']['sha256'], parser_sha256=frozen['parser']['sha256'],
        pins_sha256=frozen['inputs']['pins_sha256'], authority=authorization,
        cpu_only=not gpu, automatic_replay=False, provider_quota_observed=quota,
        original_proposal_execution_flag=False, actual_launch_enabled_by_explicit_authorization=True)
    write(FOLDER/'FREEZE.json', binding)
    write(FOLDER/'SAVE_ATTEMPT.json', dict(binding=binding, absence=absence,
        attempted_utc=datetime.now(timezone.utc).isoformat(), single_http_send=True))
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = frozen['ref'], frozen['ref'].split('/')[1]
    request.text = (PROPOSAL/'notebook.ipynb').read_text(encoding='utf8')
    request.language, request.kernel_type, request.is_private = 'python', 'notebook', True
    request.enable_gpu, request.enable_tpu, request.enable_internet = gpu, False, False
    if gpu:
        request.machine_shape = frozen['machine_shape']
    request.kernel_data_sources = frozen['kernel_sources']
    request.dataset_data_sources = dataset_sources(frozen)
    request.session_timeout_seconds = frozen['session_timeout_seconds']
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    guard()
    with api.build_kaggle_client() as client, single_save_transport(client):
        result = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    write(FOLDER/'SAVE_RESPONSE.json', result)
    if (result.get('versionNumber') != 1 or result.get('ref','').removeprefix('/code/') != frozen['ref']
            or type(result.get('kernelId')) is not int):
        raise ValueError('Unexpected saved identity: reconcile without replay')
    return dict(status='SUBMITTED', run_id=RUN, kernel_id=result['kernelId'], version=1,
                ref=frozen['ref'], automatic_replay=False)


def observe(api):
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest
    import requests
    frozen, saved = proposal(), read(FOLDER/'SAVE_RESPONSE.json')
    actual = sdk_read(api, 'get_kernel', query(ApiGetKernelRequest, frozen['ref']))
    meta = actual.metadata
    cells = lambda notebook: [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type']=='code']
    if ((meta.id, meta.ref, meta.current_version_number) != (saved['kernelId'], frozen['ref'], 1)
            or not meta.is_private or meta.enable_gpu != frozen['enable_gpu'] or meta.enable_internet
            or (frozen['enable_gpu'] and meta.machine_shape != frozen['machine_shape'])
            or cells(json.loads(actual.blob.source)) != cells(read(PROPOSAL/'notebook.ipynb'))):
        raise ValueError('Saved source/version/privacy/accelerator identity differs')
    status = sdk_read(api, 'get_kernel_session_status', query(ApiGetKernelSessionStatusRequest, frozen['ref'])).status.name
    identity = dict(ref=frozen['ref'], kernel_id=meta.id, version=1, provider_status=status,
        run_id=RUN, source_sha256=sha(actual.blob.source.encode()), automatic_replay=False)
    if status not in ('COMPLETE','ERROR'):
        return dict(identity, observed_utc=datetime.now(timezone.utc).isoformat())
    # The project Windows native-TLS helper deliberately permits only its three
    # pinned metadata RPCs. Output listing uses the SDK's ordinary read client.
    with api.build_kaggle_client() as client:
        listing = client.kernels.kernels_api_client.list_kernel_session_output(query(ApiListKernelSessionOutputRequest, frozen['ref']))
    files = {item.file_name:item for item in listing.files}
    if len(files) != len(listing.files):
        raise ValueError('Duplicate output names')
    wanted = ['AUDIT_COMPUTE_RECEIPT.json', RUN+'/COMPUTE.json', RUN+'/MANIFEST.json']
    result_names=frozen.get('compact_result_names',[f'POPULATION_AUDIT_{index:03}.json' for index in range(1,6)])
    wanted += [name for name in result_names if name in files]
    bodies, total = {}, 0
    host_cap = min(1536*1024, frozen.get('host_download_bytes_cap', 1536*1024))
    for name in wanted:
        if name not in files:
            raise ValueError('Expected compact receipt missing; inspect same job logs')
        with requests.get(files[name].url, stream=True, timeout=(15,45)) as response:
            response.raise_for_status()
            body = bytearray()
            for part in response.iter_content(8192):
                body.extend(part)
                if len(body)>256*1024:
                    raise ValueError('Compact output exceeds bound')
                if total + len(body) > host_cap:
                    raise ValueError('Host compact total bound exceeded')
        total += len(body)
        target=FOLDER/Path(name).name
        if target.exists():
            if target.read_bytes()!=body:
                raise ValueError('Immutable provider output changed')
        else:
            with target.open('xb') as stream:
                stream.write(body)
        bodies[Path(name).name] = bytes(body)
    receipt = json.loads(bodies['AUDIT_COMPUTE_RECEIPT.json'])
    if receipt['run_id'] != RUN or receipt['source_sha256'] != frozen['parser']['sha256'] or receipt['pins_sha256'] != frozen['inputs']['pins_sha256']:
        raise ValueError('Compute receipt source or input identity differs')
    manifest = json.loads(bodies['MANIFEST.json'])['files']
    members = {row['name']:row for row in manifest}
    if len(members)!=len(manifest):
        raise ValueError('Duplicate archive manifest names')
    for name, body in bodies.items():
        if name in members and (len(body)!=members[name]['bytes'] or sha(body)!=members[name]['sha256']):
            raise ValueError('Collected compact member hash differs')
    archive = dict(receipt['archive'], files=manifest+[dict(name='MANIFEST.json',bytes=len(bodies['MANIFEST.json']),sha256=sha(bodies['MANIFEST.json']))])
    for member in archive['files']:
        if member['name']=='INPUTS.json' and member['sha256']!=frozen['inputs']['pins_sha256']:
            raise ValueError('Archived inputs differ')
        if member['name']==Path(frozen['parser']['path']).name and member['sha256']!=frozen['parser']['sha256']:
            raise ValueError('Archived parser differs')
        for pin in frozen.get('code_pins',[]):
            if member['name']==Path(pin['path']).name and (member['sha256']!=pin['sha256'] or member['bytes']!=pin['bytes']):
                raise ValueError('Archived additional CPU source differs')
    if archive['name'] not in files:
        raise ValueError('Compute archive missing')
    # Signed cloud URL remains local and must never enter Git or tool output.
    location=dict(identity=identity,archive=archive,url=files[archive['name']].url)
    if not (FOLDER/'ARCHIVE_LOCATION.private.json').exists():
        write(FOLDER/'ARCHIVE_LOCATION.private.json',location)
    else:
        prior=read(FOLDER/'ARCHIVE_LOCATION.private.json')
        if prior['identity']!=identity or prior['archive']!=archive:
            raise ValueError('Archive identity changed')
    summary=dict(compute=identity, archive=archive, compact_inventory=[dict(name=name,bytes=len(body),sha256=sha(body)) for name,body in bodies.items()],
                 audit_status=receipt['status'], completed_sources=receipt['completed_sources'], error=receipt['error'], host_download_bytes=total,
                 durable_accepted=False, automatic_replay=False)
    write(FOLDER/'READBACK.json',summary)
    return dict(status=receipt['status'], compute=identity, completed_sources=len(receipt['completed_sources']),
                error=receipt['error'], host_download_bytes=total, archive_bytes=archive['bytes'],durable_accepted=False)


if __name__ == '__main__':
    sys.path.insert(0,str(PROJECT))
    from research.kaggle_adapter_20261024.account import authenticated_api
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('launch','observe'))
    parser.add_argument('--proposal',type=Path)
    args=parser.parse_args()
    if args.proposal:configure(args.proposal)
    try:
        with writer():
            result=(launch if args.operation=='launch' else observe)(authenticated_api())
        print(json.dumps(result,allow_nan=False))
    except Exception as error:
        print(json.dumps(dict(status='RECONCILE_SAME_RUN',error_type=type(error).__name__,automatic_replay=False)))
        raise SystemExit(1) from None
