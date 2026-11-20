"""Single-Save native qualification operator;no replay or implicit live resume."""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from native_artifact_validate import indexed,validate_result,RESULT

TASK=Path(__file__).resolve().parents[2]
PROJECT=TASK.parents[1]
PROPOSAL=TASK/'plans/20261112_ab_a_next/native_qualification_003'
RUN='ab_a_next_a2_native_20261114_003'
FOLDER=PROJECT/'.runtime/ab_a_cloud'/RUN
AUTH=TASK/'plans/20261112_ab_a_next/AUTHORIZATION_001.json'
DESTINATION='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am'


def sha(body):return hashlib.sha256(body).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def now():return datetime.now(timezone.utc).isoformat()


def write(path,value):
    path=Path(path)
    if path.exists():
        if read(path)!=value:raise FileExistsError('Immutable evidence differs;reconcile same run')
        return
    if os.name=='nt':
        # Windows rename publishes atomically and refuses an existing target.
        # The cloud hard-link publisher need not be available in a host sandbox.
        temporary=path.with_suffix(path.suffix+'.pending')
        with temporary.open('xb') as stream:
            stream.write((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
            stream.flush();os.fsync(stream.fileno())
        os.rename(temporary,path)
    else:
        from qualification_process import publish
        publish(path,value)


@contextmanager
def writer():
    import msvcrt
    FOLDER.mkdir(parents=True,exist_ok=True)
    with (FOLDER/'.writer.lock').open('a+b') as stream:
        stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def guard(*,launch=False):
    for root in (PROJECT,FOLDER,TASK/'reports/ab_a_next'):
        for name in ('STOP','STOP.json'):
            path=root/name
            if path.exists() and (name=='STOP' or read(path).get('run_id') in (None,RUN)):
                raise RuntimeError('A scoped user STOP applies')
    authority=read(AUTH)
    if authority['status']!='USER_EXPLICITLY_AUTHORIZED' or authority['subsequent_a_line_stage_execution'] is not True or authority['repeat_phase_approval_required'] is not False:
        raise ValueError('Persistent explicit A-line authority required')
    if launch and (FOLDER/'SUBMISSIONS_PAUSED.json').exists():raise RuntimeError('New submission explicitly paused')
    return authority


def prepared():
    from native_qualification_cloud import validate_spec
    proposal=read(PROPOSAL/'PREPARED.json');spec=read(PROPOSAL/'SPEC.json')
    if proposal['run_id']!=RUN or proposal['binding']!=spec['binding'] or proposal['enable_internet'] or not proposal['enable_gpu']:
        raise ValueError('Prepared native identity differs')
    validate_spec(spec)
    for key in ('notebook','spec'):
        pin=proposal[key];body=(PROPOSAL/pin['name']).read_bytes()
        if len(body)!=pin['bytes'] or sha(body)!=pin['sha256']:raise ValueError('Immutable native package differs')
    for pin in proposal['code_pins']:
        body=(TASK/pin['path']).read_bytes()
        if len(body)!=pin['bytes'] or sha(body)!=pin['sha256']:raise ValueError('Frozen native source pin differs')
    cpu=read(TASK/'reports/ab_a_next/process_cloud_001/VERIFICATION.json')
    cpureceipt=read(TASK/'reports/ab_a_next/process_cloud_001/AB_A_DRIVE_RECEIPT.json')
    driver=next(p for p in proposal['code_pins'] if p['path'].endswith('/qualification_process.py'))
    cpucompute=read(TASK/'reports/ab_a_next/process_cloud_001/COMPUTE.json')
    if (cpu['status']!='CLOUD_OS_PROCESS_REHEARSAL_AND_DURABILITY_PASS' or cpu['native_qualified'] is not False
        or cpureceipt['status']!='FULL_BYTE_SHA256_PASS' or cpucompute['code_hashes']['qualification_process.py']!=driver['sha256']):
        raise ValueError('Exact process driver lacks accepted cloud rehearsal')
    return proposal,spec


def quota(api):
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.b1_remaining_kaggle_20261025 import windows_read_transport as transport
    original=transport.send;values=[]
    def capture(*a,**k):
        result=original(*a,**k);values.append(result.json());return result
    transport.send=capture
    try:
        response=sdk_read(api,'get_accelerator_quota_statistics')
        raw=values[-1] if values else response.to_dict()
    finally:transport.send=original
    def seconds(value):
        if not isinstance(value,str) or not __import__('re').fullmatch(r'[0-9]+(?:\.[0-9]+)?s',value):
            raise ValueError('Unambiguous raw provider quota duration required')
        return float(value[:-1])
    gpu=raw['gpuQuota'];remaining=seconds(gpu['totalTimeAllowed'])-seconds(gpu['timeUsed'])-seconds(gpu['timeReserved'])
    return dict(observed_utc=now(),raw_provider_quota=raw,remaining_gpu_seconds=remaining)


def operator_ready():
    path=TASK/'reports/ab_a_next/NATIVE_OPERATOR_READINESS_003.json'
    report=read(path)
    if report['status']!='OPERATOR_TESTED_GPU_EXECUTION_PENDING' or report['run_id']!=RUN or report['native_qualified'] is not False:
        raise ValueError('Exact native operator verification is required')
    for pin in report['code_pins']:
        body=(TASK/pin['path']).read_bytes()
        if len(body)!=pin['bytes'] or sha(body)!=pin['sha256']:raise ValueError('Verified native operator source differs')
    return dict(path=str(path.relative_to(TASK)),bytes=path.stat().st_size,sha256=sha(path.read_bytes()))


def drive_destination(*,absence=True):
    import os
    sys.path[:0]=[str(PROJECT/'.runtime/ab_a_native_env/research/ab_a'),str(PROJECT)]
    import operate_a02_ci_publish as publisher
    os.environ.setdefault('AB_A_DRIVE_PROXY','http://127.0.0.1:1088')
    drive=publisher.drive_session();base='https://www.googleapis.com/drive/v3/files'
    with drive.request('GET',base+'/'+DESTINATION,params={'fields':'id,trashed,capabilities(canAddChildren)'}) as response:meta=response.json()
    if meta['id']!=DESTINATION or meta['trashed'] or not meta['capabilities']['canAddChildren']:raise ValueError('Existing Drive destination unavailable')
    if absence:
        with drive.request('GET',base,params={'fields':'files(id),nextPageToken','q':
            f"'{DESTINATION}' in parents and trashed=false and appProperties has {{ key='run_id' and value='{RUN}' }}"}) as response:prior=response.json()
        if prior.get('files') or prior.get('nextPageToken'):raise FileExistsError('Reconcile existing same-run Drive object')
    return dict(folder_id=DESTINATION,status='DESTINATION_WRITABLE',same_run_absent=absence,observed_utc=now())


def launch(api):
    authority=guard(launch=True);proposal,spec=prepared()
    if any((FOLDER/name).exists() for name in ('SAVE_ATTEMPT.json','SAVE_RESPONSE.json','FREEZE.json')):
        raise FileExistsError('Existing native run:observe or reconcile;never Save again')
    resource=quota(api)
    observation=FOLDER/'resource_observations';observation.mkdir(exist_ok=True)
    write(observation/(str(time.time_ns())+'.json'),resource)
    if resource['remaining_gpu_seconds']<proposal['session_timeout_seconds']:
        return dict(status='RESOURCE_WAIT',run_id=RUN,required_seconds=proposal['session_timeout_seconds'],**resource,
            Save_attempted=False,automatic_replay=False)
    verified_operator=operator_ready()
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    for source in proposal['dataset_sources']:
        ref,version=source.rsplit('/',1)
        if metadata(api,ref)!={'private':True,'version':int(version)}:raise ValueError('Pinned private dataset version differs')
    destination=drive_destination();absence=targeted_absence(api,proposal['ref'],{'ref':'lotus30/doastra-ab-a-pair-20261111-002'})
    # Recheck free allocation immediately before freezing the only Save.
    fresh=quota(api)
    if fresh['remaining_gpu_seconds']<proposal['session_timeout_seconds']:raise RuntimeError('Concurrent free quota changed before Save')
    intent=dict(run_id=RUN,ref=proposal['ref'],proposal_sha256=sha((PROPOSAL/'PREPARED.json').read_bytes()),binding=spec['binding'],
        notebook_sha256=proposal['notebook']['sha256'],spec_sha256=proposal['spec']['sha256'],authority=authority['id'],
        quota=fresh,destination=destination,absence=absence,session_timeout_seconds=proposal['session_timeout_seconds'],
        finite_limits=spec['limits'],active_seconds_cap=spec['active_seconds'],resource_bound=True,
        observed_native_throughput=None,cap_is_completion_forecast=False,operator_verification=verified_operator,automatic_replay=False)
    guard(launch=True);write(FOLDER/'FREEZE.json',intent)
    request=ApiSaveKernelRequest();request.slug=proposal['ref'];request.new_title=proposal['ref'].split('/')[1]
    request.text=(PROPOSAL/'notebook.ipynb').read_text(encoding='utf-8');request.language='python';request.kernel_type='notebook'
    request.is_private=True;request.enable_gpu=True;request.enable_tpu=False;request.enable_internet=False
    request.dataset_data_sources=proposal['dataset_sources'];request.kernel_data_sources=proposal['kernel_sources']
    request.session_timeout_seconds=proposal['session_timeout_seconds'];request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    guard(launch=True);write(FOLDER/'SAVE_ATTEMPT.json',dict(freeze=intent,attempted_utc=now(),single_http_send=True,automatic_replay=False))
    with api.build_kaggle_client() as client,single_save_transport(client):
        answer=client.kernels.kernels_api_client.save_kernel(request).to_dict()
    write(FOLDER/'SAVE_RESPONSE.json',answer)
    if answer['versionNumber']!=1 or answer['ref'].removeprefix('/code/').lstrip('/')!=proposal['ref']:
        raise ValueError('Unexpected saved native version;reconcile same Save')
    return dict(status='SUBMITTED',run_id=RUN,kernel_id=answer['kernelId'],version=1,ref=proposal['ref'],automatic_replay=False)


def request(kind,ref):
    value=kind();value.user_name,value.kernel_slug=ref.split('/');value.version_label='v1';return value


def output_files(client, output_request):
    """Index every page of the exact saved version without fetching any file."""
    files = {}
    tokens = set()
    for _ in range(32):
        page = client.list_kernel_session_output(output_request)
        for row in page.files:
            if row.file_name in files:
                raise ValueError('Duplicate provider output')
            files[row.file_name] = row
        token = page.next_page_token
        if not token:
            return files
        if token in tokens:
            raise ValueError('Repeated provider output page token')
        tokens.add(token)
        output_request.page_token = token
    raise ValueError('Provider output pagination exceeded its bound')


def observe(api,*,collect=True):
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiGetKernelSessionStatusRequest,ApiListKernelSessionOutputRequest
    import requests
    proposal,spec=prepared();saved=read(FOLDER/'SAVE_RESPONSE.json')
    actual=sdk_read(api,'get_kernel',request(ApiGetKernelRequest,proposal['ref']));meta=actual.metadata
    cells=lambda nb:[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    if ((meta.id,meta.ref,meta.current_version_number)!=(saved['kernelId'],proposal['ref'],1) or not meta.is_private
        or not meta.enable_gpu or meta.enable_internet or cells(json.loads(actual.blob.source))!=cells(read(PROPOSAL/'notebook.ipynb'))):
        raise ValueError('Exact saved native source/version/privacy/GPU identity differs')
    status=sdk_read(api,'get_kernel_session_status',request(ApiGetKernelSessionStatusRequest,proposal['ref'])).status.name
    identity=dict(ref=proposal['ref'],kernel_id=meta.id,version=1,provider_status=status,run_id=RUN,
        source_sha256=sha(actual.blob.source.encode()),automatic_replay=False)
    if status not in ('COMPLETE','ERROR') or not collect:return dict(identity,observed_utc=now(),native_qualified=False)
    with api.build_kaggle_client() as client:
        files = output_files(client.kernels.kernels_api_client, request(ApiListKernelSessionOutputRequest, proposal['ref']))
    names=[RESULT,'NATIVE_QUALIFICATION_ARCHIVE_RECEIPT.json'];bodies={};total=0
    for name in names:
        if name not in files:raise RuntimeError('Expected native compact output absent;inspect same Save logs')
        with requests.get(files[name].url,stream=True,timeout=(15,45)) as response:
            response.raise_for_status();body=bytearray()
            for part in response.iter_content(8192):
                body.extend(part)
                if len(body)>256*1024:raise ValueError('Native compact output exceeds bound')
        bodies[name]=bytes(body);total+=len(body)
        target=FOLDER/name
        if target.exists():
            if target.read_bytes()!=body:raise ValueError('Native compact output changed')
        else:target.write_bytes(body)
    result=json.loads(bodies[RESULT]);receipt=json.loads(bodies[names[1]])
    validate_result(result,spec)
    if receipt['run_id']!=RUN or receipt['binding']!=spec['binding'] or receipt['result_status']!=result['status']:
        raise ValueError('Native archive receipt identity differs')
    manifest=indexed(receipt['archive'],RUN);pin=manifest[RESULT]
    if pin['bytes']!=len(bodies[RESULT]) or pin['sha256']!=sha(bodies[RESULT]):raise ValueError('Native compact archive hash differs')
    archive=receipt['archive']
    if archive['name'] not in files:raise ValueError('Original native cloud archive missing')
    private=FOLDER/'ARCHIVE_LOCATION.private.json'
    location=dict(identity=identity,archive=archive,url=files[archive['name']].url)
    if private.exists():
        previous=read(private)
        if previous['identity']!=identity or previous['archive']!=archive:raise ValueError('Native archive identity changed')
    else:write(private,location)
    write(FOLDER/'READBACK.json',dict(compute=identity,archive=archive,result_status=result['status'],native_qualified=False,
        compact_inventory=[dict(name=n,bytes=len(b),sha256=sha(b)) for n,b in bodies.items()],host_download_bytes=total,
        durable_accepted=False,automatic_replay=False))
    return dict(status='NATIVE_COMPUTED_ARCHIVE_PENDING',compute=identity,result_status=result['status'],
        host_download_bytes=total,native_qualified=False,automatic_replay=False)


def local_status():
    value=dict(run_id=RUN,phase='PREPARED_NOT_SUBMITTED',native_qualified=False,automatic_replay=False,
        submissions_paused=(FOLDER/'SUBMISSIONS_PAUSED.json').exists(),live_manual_cloud_STOP_qualified=False)
    for name,phase in [('SAVE_ATTEMPT.json','SAVE_UNCERTAIN_RECONCILE'),('SAVE_RESPONSE.json','SUBMITTED'),
        ('READBACK.json','COMPUTED_DURABILITY_PENDING'),('NATIVE_ACCEPTANCE.json','DURABLE_NATIVE_ACCEPTANCE_RECORDED')]:
        if (FOLDER/name).exists():value.update(phase=phase,receipt=str(FOLDER/name))
    if (FOLDER/'NATIVE_ACCEPTANCE.json').exists():value['native_qualified']=read(FOLDER/'NATIVE_ACCEPTANCE.json')['native_qualified']
    return value


def submissions(pause):
    path=FOLDER/'SUBMISSIONS_PAUSED.json'
    if pause:
        if not path.exists():write(path,dict(run_id=RUN,scope='NEW_SUBMISSIONS_ONLY',requested_utc=now(),
            live_cloud_worker_affected=False,automatic_replay=False))
    elif path.exists():path.rename(FOLDER/('SUBMISSIONS_RESUMED_'+str(time.time_ns())+'.json'))
    return local_status()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('operation',choices=('launch','observe','status','watch','pause-submissions','resume-submissions'))
    args=parser.parse_args();sys.path.insert(0,str(PROJECT))
    try:
        if args.operation=='status':print(json.dumps(local_status()));raise SystemExit(0)
        if args.operation=='watch':
            from research.kaggle_adapter_20261024.account import authenticated_api
            api=authenticated_api()
            while True:
                value=local_status()
                if (FOLDER/'SAVE_RESPONSE.json').exists():
                    try:value['provider']=observe(api,collect=False)
                    except Exception as error:value['provider_error_type']=type(error).__name__
                print(json.dumps(value),flush=True);time.sleep(30)
        with writer():
            if args.operation in ('pause-submissions','resume-submissions'):result=submissions(args.operation=='pause-submissions')
            else:
                from research.kaggle_adapter_20261024.account import authenticated_api
                result=(launch if args.operation=='launch' else observe)(authenticated_api())
        print(json.dumps(result))
    except KeyboardInterrupt:raise SystemExit(0)
    except Exception as error:
        print(json.dumps(dict(status='RECONCILE_SAME_NATIVE_RUN',error_type=type(error).__name__,automatic_replay=False)));raise SystemExit(1) from None
