"""Prepare/observe one native live-control run; one Quick Save, one editor run."""

import argparse
import ast
import base64
import copy
from datetime import datetime, timezone
import hashlib
import json
import lzma
from pathlib import Path
import sys
import time
import uuid
import zlib

import operate_cloud_audit as audit
from operate_live_stop_rehearsal import drive_session
from live_stop_rehearsal import FILES, FIELDS, mailbox, request_value
from native_live_cloud import validate
from native_live_worker import LIMITS, PROFILE, live_cut

RUN = 'ab_a_next_native_live_20261115_001'
REF = 'lotus30/doastra-ab-a-next-live-stop-20261115-001'
KERNEL = 145145744
DRAFT, VERSION = 8, 9
PREVIOUS_VERSION = 7
PREVIOUS_NOTEBOOK = audit.TASK/'plans/20261112_ab_a_next/live_stop_secret_revision_006/notebook.ipynb'
SECRET = 'DOASTRA_GDRIVE_OAUTH_JSON02FORALINE'
FOLDER_ID = '1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am'
PLAN = audit.TASK/'plans/20261112_ab_a_next/native_live_001'
REPORT = audit.TASK/'reports/ab_a_next/native_live_001'
audit.FOLDER = audit.PROJECT/'.runtime/ab_a_cloud'/RUN


def configure_revision(revision):
    global RUN, DRAFT, VERSION, PLAN, REPORT, PREVIOUS_VERSION, PREVIOUS_NOTEBOOK
    if revision == 1:
        return
    if revision not in (2, 3, 4):
        raise ValueError('Unsupported native live revision')
    RUN = f'ab_a_next_native_live_20261115_{revision:03d}'
    DRAFT, VERSION = 6+2*revision, 7+2*revision
    PREVIOUS_VERSION = VERSION-2
    plans = audit.TASK/'plans/20261112_ab_a_next'
    PREVIOUS_NOTEBOOK = plans/f'native_live_{revision-1:03d}'/'notebook.ipynb'
    PLAN = plans/f'native_live_{revision:03d}'
    REPORT = audit.TASK/'reports/ab_a_next'/PLAN.name
    audit.FOLDER = audit.PROJECT/'.runtime/ab_a_cloud'/RUN


def cells(body):
    return [''.join(row['source']) for row in json.loads(body)['cells'] if row['cell_type']=='code']


def binding():
    spec = audit.read(PLAN/'SPEC.json')
    prepared = audit.read(PLAN/'PREPARED.json')
    body = (PLAN/'notebook.ipynb').read_bytes()
    validate(spec)
    if (spec['run_id'] != RUN or prepared['notebook_sha256'] != hashlib.sha256(body).hexdigest()
            or prepared['binding'] != spec['binding']):
        raise ValueError('Frozen native live source differs')
    return spec, prepared, body


def prepare():
    audit.guard()
    if RUN.endswith('_002'):
        failed = audit.read(audit.TASK/'reports/ab_a_next/native_live_001/FAILURE_ACCEPTANCE.json')
        if (failed['status'] != 'INPUT_STAGE_FAILURE_DURABLY_PRESERVED'
                or failed['native_budget_ledger_created'] is not False
                or failed['native_controls'] != 0 or failed['compute']['version'] != 9):
            raise ValueError('Reconcile the original unstarted native attempt')
    if RUN.endswith('_003'):
        failed = audit.read(audit.TASK/'reports/ab_a_next/native_live_002/FAILURE_ACCEPTANCE.json')
        zero = {key: 0 for key in LIMITS if key != 'initial_controls'}
        if (failed['status'] != 'WORKER_FREE_SPACE_FAILURE_DURABLY_PRESERVED'
                or failed['compute']['version'] != PREVIOUS_VERSION
                or failed['archive']['provider_readback'] != 'FULL_BYTE_SHA256_PASS'
                or failed['budget_counts'] != zero or failed['pending_budget_operation'] is not None
                or failed['stop_sent'] or failed['resume_sent']):
            raise ValueError('Reconcile the closed storage-bound predecessor with zero native effects')
    next_head = RUN.endswith('_004')
    if next_head:
        closed = audit.read(audit.TASK/'reports/ab_a_next/native_live_003/FAILURE_ACCEPTANCE.json')
        if (closed['status']!='POST_QUERY_STOP_TIMEOUT_DURABLY_PRESERVED'
                or closed['compute']['version']!=PREVIOUS_VERSION
                or closed['archive']['provider_readback']!='FULL_BYTE_SHA256_PASS'
                or closed['checkpoint_receipt'] is not None or closed['pending_budget_operation'] is not None
                or closed['budget_counts']['controls']!=6 or closed['budget_counts']['active_queries']!=1
                or closed['stop_sent'] or closed['resume_sent']
                or closed['reference_prefix_comparison']['controls_exact_match'] is not True
                or closed['reference_prefix_comparison']['query_exact_match'] is not True):
            raise ValueError('Preserve the terminal v13 work and its original charges before preparing the second cut')
    prior = audit.read(audit.TASK/'reports/ab_a_next/live_stop_rehearsal_001/saved_v7/ACCEPTANCE.json')
    if prior['status'] != 'CLOUD_STOP_TRANSPORT_FIXTURE_ACCEPTED' or prior['compute']['version'] != 7:
        raise ValueError('Actual cloud transport qualification required')
    drive = drive_session()
    with drive.request('GET', f'{FILES}/{FOLDER_ID}', params={
            'fields':'id,shared,trashed,capabilities(canAddChildren)'}) as response:
        folder = response.json()
    if folder != dict(id=FOLDER_ID, shared=False, trashed=False, capabilities=dict(canAddChildren=True)):
        raise ValueError('Original private writable destination differs')
    ids_path = audit.FOLDER/'DRIVE_IDS.json'
    if ids_path.exists():
        identity = audit.read(ids_path)
    else:
        with drive.request('GET', FILES+'/generateIds', params={'count':3,'space':'drive'}) as response:
            ids = response.json()['ids']
        if len(set(ids)) != 3:
            raise ValueError('Three unique reserved object IDs required')
        identity = dict(run_id=RUN, trial=uuid.uuid4().hex, folder_id=FOLDER_ID,
                        request_id=ids[0], proof_id=ids[1], archive_id=ids[2])
        audit.write(ids_path, identity)
    for role in ('request','proof'):
        intent = audit.FOLDER/(role.upper()+'_CREATE_INTENT.json')
        if not intent.exists():
            audit.write(intent, dict(role=role, file_id=identity[role+'_id']))
            with drive.request('POST', FILES, params={'fields':FIELDS}, json=dict(
                    id=identity[role+'_id'], name=RUN+'_'+role, parents=[FOLDER_ID],
                    description=json.dumps(request_value(identity,'WAIT'),separators=(',',':')))):
                pass
        if mailbox(drive,identity,role) != request_value(identity,'WAIT'):
            raise ValueError('Reconcile the original native live mailbox')
    original = audit.TASK/'plans/20261112_ab_a_next/native_qualification_003'
    old = audit.read(original/'SPEC.json')
    modules = None
    for cell in cells((original/'notebook.ipynb').read_bytes()):
        for node in ast.walk(ast.parse(cell)):
            if (isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='bundle' for t in node.targets)
                    and isinstance(node.value,ast.Call)):
                packed = base64.b64decode(ast.literal_eval(node.value.args[0]))
                if hashlib.sha256(packed).hexdigest() != old['source_bundle']['sha256']:
                    raise ValueError('Original frozen native source bundle differs')
                modules = {name:base64.b64decode(value) for name,value in json.loads(lzma.decompress(packed)).items()}
    if modules is None or {name:hashlib.sha256(body).hexdigest() for name,body in modules.items()} != old['modules']:
        raise ValueError('Original byte-pinned native modules missing')
    for name in ('native_live_worker.py','native_live_cloud.py','live_stop_rehearsal.py'):
        modules[name] = Path(__file__).with_name(name).read_bytes()
    modules['drive_export.py'] = (audit.PROJECT/'research/act_cloud_first/drive_export.py').read_bytes()
    bundle = lzma.compress(json.dumps({name:base64.b64encode(body).decode() for name,body in
                    sorted(modules.items())},separators=(',',':')).encode(),preset=6)
    base = {key:copy.deepcopy(old[key]) for key in ('runtime','input_archive','heads_manifest',
        'processor_pins','head_pins','render_settings','device','render_vendor','source_hashes',
        'action_bounds_m','source_admission','source_archive_entry',
        'input_source_contexts','input_staging_qualification')}
    accepted = audit.read(audit.TASK/'reports/ab_a_next/native_gpu_003/ACCEPTANCE.json')['receipt']
    reference = copy.deepcopy(accepted['archive'])
    reference['file_id'] = accepted['uploaded']['file_id']
    if next_head:
        expected_reference = dict(name='cases/unit_015/A2_BRANCH_a04-train-02-t007_COMPLETE_NEW_PREFIX.jsonl.gz',
            bytes=6662,sha256='a15deed717ea8b025731716af6b1cc38b67efbba0492fcdd02bdb9bec8332387')
    else:
        expected_reference = dict(name='cases/unit_003/A2_BRANCH_a04-train-01-t007_COMPLETE_NEW_PREFIX.jsonl.gz',
            bytes=6721,sha256='0bbda26e445e0cb2147caf7221b9a6ee0525d096c5002bb6567752fec8fee845')
    wanted = expected_reference['name']
    reference['reference_member'] = next(row for row in reference['files'] if row['name']==wanted)
    if reference['reference_member'] != expected_reference:
        raise ValueError('Original accepted continuous reference differs')
    spec = dict(base,**identity,schema=PROFILE,mode='A2_NATIVE_QUALIFICATION',
        qualification_controls_per_branch=12,qualification_end_control=19,active_seconds=600,
        finalization_seconds=120,min_free_bytes=12*1024**3,evidence_cap_bytes=64*1024**2,
        limits=LIMITS,reference_archive=reference,live_control=dict(profile=PROFILE,trial=identity['trial'],wait_seconds=180),
        source_bundle=dict(name=RUN+'_source.json.xz',bytes=len(bundle),sha256=hashlib.sha256(bundle).hexdigest()),
        modules={name:hashlib.sha256(body).hexdigest() for name,body in modules.items()},
        constraints=dict(new_roots=0,new_Y_labels=0,optimizer_updates=0,teacher_queries=0,native_workers=2,
                         original_reference_recomputed=False,formal_A2_execution_enabled=False),
        authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112',automatic_replay=False)
    if next_head:
        spec['live_control']['head'] = 6102
    spec['binding'] = hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    validate(spec)
    raw = json.dumps(spec,separators=(',',':')).encode()
    code = f'''from pathlib import Path,PurePosixPath
import base64,hashlib,json,lzma,sys,zlib
assert Path.cwd().resolve()==Path('/kaggle/working')
sys.dont_write_bytecode=True
body=zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(raw,9)).decode()!r}))
assert hashlib.sha256(body).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}
spec=json.loads(body)
bundle=base64.b64decode({base64.b64encode(bundle).decode()!r})
assert len(bundle)==spec['source_bundle']['bytes'] and hashlib.sha256(bundle).hexdigest()==spec['source_bundle']['sha256']
working=Path('/kaggle/working');path=working/spec['source_bundle']['name']
with path.open('xb') as stream:stream.write(bundle)
source=working/(spec['run_id']+'_source');source.mkdir(exist_ok=False)
encoded=json.loads(lzma.decompress(bundle));assert encoded.keys()==spec['modules'].keys()
for name,value in encoded.items():
 relative=PurePosixPath(name);assert not relative.is_absolute() and '..' not in relative.parts and '\\\\' not in name
 body=base64.b64decode(value);assert hashlib.sha256(body).hexdigest()==spec['modules'][name]
 target=source.joinpath(*relative.parts);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(body)
sys.path.insert(0,str(source))
try:
 from kaggle_secrets import UserSecretsClient
 from native_live_cloud import cloud_job
 credential=json.loads(UserSecretsClient().get_secret({SECRET!r}))
 result=cloud_job(spec,source,credential)
 print('NATIVE_LIVE_FINISHED',result['failure'] is None)
except Exception as error:
 from qualification_process import publish
 publish(working/'NATIVE_LIVE_FAILURE.json',dict(run_id=spec['run_id'],error_type=type(error).__name__,automatic_replay=False))
 print('NATIVE_LIVE_INCOMPLETE',type(error).__name__)
'''
    compile(code,'native_live_notebook','exec')
    body = (json.dumps(dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',
        display_name='Python 3',language='python')),cells=[dict(cell_type='code',id='native-live',
        metadata={},execution_count=None,outputs=[],source=code.splitlines(keepends=True))]),separators=(',',':'))+'\n').encode()
    previous = audit.read(original/'PREPARED.json')
    prepared = dict(run_id=RUN,ref=REF,kernel_id=KERNEL,draft_version=DRAFT,editor_version=VERSION,
        binding=spec['binding'],notebook_sha256=hashlib.sha256(body).hexdigest(),secret_name=SECRET,
        dataset_sources=previous['dataset_sources'],kernel_sources=previous['kernel_sources'],session_timeout_seconds=900,
        active_seconds=600,finalization_seconds=120,startup_reserve_seconds=180,
        limits=LIMITS,enable_gpu=True,enable_internet=True,is_private=True,automatic_replay=False)
    if len(body)>512*1024:
        raise ValueError('Frozen notebook exceeds the compact code budget')
    PLAN.mkdir(exist_ok=True)
    audit.write(PLAN/'SPEC.json',spec);audit.write(PLAN/'PREPARED.json',prepared)
    path = PLAN/'notebook.ipynb'
    if path.exists() and path.read_bytes()!=body:
        raise ValueError('Reconcile the already frozen native live notebook')
    if not path.exists():
        with path.open('xb') as stream:stream.write(body)
    return dict(status='NATIVE_LIVE_PREPARED_NOT_SUBMITTED',run_id=RUN,notebook_bytes=len(body),binding=spec['binding'])


def query(kind,version=None):
    value=kind();value.user_name,value.kernel_slug=REF.split('/')
    if version is not None:value.version_label='v'+str(version)
    return value


def draft(api):
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiGetKernelSessionStatusRequest,ApiSaveKernelRequest,KernelExecutionType
    from operate_native_qualification import quota
    audit.guard();spec,prepared,body=binding()
    intent=audit.FOLDER/'DRAFT_SAVE_INTENT.json'
    if intent.exists():raise ValueError('Reconcile the original Quick Save')
    old=sdk_read(api,'get_kernel',query(ApiGetKernelRequest))
    original=PREVIOUS_NOTEBOOK.read_bytes()
    if (old.metadata.id!=KERNEL or old.metadata.current_version_number!=PREVIOUS_VERSION or not old.metadata.is_private
            or cells(old.blob.source)!=cells(original)
            or sdk_read(api,'get_kernel_session_status',query(ApiGetKernelSessionStatusRequest,PREVIOUS_VERSION)).status.name!='COMPLETE'):
        raise ValueError('Reconcile the original completed predecessor before source staging')
    for source in prepared['dataset_sources']:
        ref,version=source.rsplit('/',1)
        if metadata(api,ref)!=dict(private=True,version=int(version)):
            raise ValueError('Pinned dataset identity differs')
    resource=quota(api)
    if resource['remaining_gpu_seconds']<prepared['session_timeout_seconds']:
        return dict(status='RESOURCE_WAIT',resource=resource,Save_attempted=False)
    audit.write(intent,dict(run_id=RUN,ref=REF,target_version=DRAFT,mode='QUICK_SAVE',
        notebook_sha256=prepared['notebook_sha256'],resource=resource,automatic_replay=False))
    request=ApiSaveKernelRequest();request.id,request.slug=KERNEL,REF
    request.new_title=REF.split('/')[1];request.text=body.decode();request.language='python';request.kernel_type='notebook'
    request.is_private=True;request.enable_gpu=True;request.enable_tpu=False;request.enable_internet=True
    request.dataset_data_sources=prepared['dataset_sources'];request.kernel_data_sources=prepared['kernel_sources']
    request.session_timeout_seconds=prepared['session_timeout_seconds'];request.kernel_execution_type=KernelExecutionType.QUICK_SAVE
    audit.guard()
    with api.build_kaggle_client() as client,single_save_transport(client):
        result=client.kernels.kernels_api_client.save_kernel(request).to_dict()
    saved=dict(ref=result['ref'].removeprefix('/code/'),kernel_id=result['kernelId'],version=result['versionNumber'])
    audit.write(audit.FOLDER/'DRAFT_SAVE_RESPONSE.json',saved)
    if saved!=dict(ref=REF,kernel_id=KERNEL,version=DRAFT):raise ValueError('Quick Save identity differs')
    audit.write(audit.FOLDER/'EDITOR_SAVE_INTENT.json',dict(run_id=RUN,trial=spec['trial'],target_version=VERSION,
        source_sha256=prepared['notebook_sha256'],mode='Editor Save & Run All',automatic_replay=False))
    return dict(saved,status='PRIVATE_GPU_QUICK_SAVE_ONLY')


def inspect(api):
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiGetKernelSessionStatusRequest
    spec,prepared,body=binding();actual=sdk_read(api,'get_kernel',query(ApiGetKernelRequest));meta=actual.metadata
    if (meta.id!=KERNEL or meta.ref!=REF or not meta.is_private or not meta.enable_gpu or meta.enable_tpu
            or not meta.enable_internet or cells(actual.blob.source)!=cells(body)):
        raise ValueError('Exact native live source/privacy/GPU settings differ')
    if meta.current_version_number==DRAFT:return dict(status='AWAITING_EDITOR_SAVE',version=DRAFT)
    if meta.current_version_number!=VERSION:raise ValueError('Reconcile the exact native live saved version')
    exact=sdk_read(api,'get_kernel',query(ApiGetKernelRequest,VERSION))
    if cells(exact.blob.source)!=cells(body):raise ValueError('Exact saved native code differs')
    state=sdk_read(api,'get_kernel_session_status',query(ApiGetKernelSessionStatusRequest,VERSION)).status.name
    return dict(status=state,version=VERSION,proof=mailbox(drive_session(),spec,'proof'))


def advance(api):
    observed=inspect(api)
    if observed['status']!='RUNNING':return observed
    spec,_,_=binding();proof=observed['proof'];drive=drive_session()
    if proof==request_value(spec,'ARMED',committed=6):
        previous=request_value(spec,'WAIT');command=request_value(spec,'STOP')
    elif proof.get('command')=='PAUSED' and proof.get('committed')==6:
        digest=proof.get('checkpoint_sha256')
        if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Native checkpoint digest missing')
        previous=request_value(spec,'STOP');command=request_value(spec,'RESUME',checkpoint_sha256=digest)
    else:return observed
    intent=audit.FOLDER/(command['command']+'_INTENT.json');current=mailbox(drive,spec,'request')
    if intent.exists():
        if current!=command:raise ValueError('Reconcile original native command write')
    else:
        if current!=previous:raise ValueError('Native command sequence differs')
        try:
            audit.guard()
        except RuntimeError:
            # A user STOP still needs delivery to the waiting safe boundary.
            # It must never authorize the following RESUME.
            if command['command']!='STOP':
                return dict(observed,status='USER_PAUSED_AT_NATIVE_CHECKPOINT')
        audit.write(intent,dict(command=command,proof=proof,requested_utc=datetime.now(timezone.utc).isoformat()))
        mailbox(drive,spec,'request',command)
    return dict(observed,command_sent=command['command'])


def collect(api):
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    import requests
    observed=inspect(api)
    if observed['status']!='COMPLETE':return observed
    with api.build_kaggle_client() as client:
        files=client.kernels.kernels_api_client.list_kernel_session_output(query(ApiListKernelSessionOutputRequest,VERSION)).files
    compact={}
    for item in files:
        if item.file_name not in {'NATIVE_LIVE_RECEIPT.json','NATIVE_LIVE_FAILURE.json','NATIVE_LIVE_ARCHIVE_INTENT.json'}:continue
        if item.file_name in compact:raise ValueError('Duplicate compact native output')
        buffer=bytearray()
        with requests.get(item.url,stream=True,timeout=(15,30)) as response:
            response.raise_for_status()
            for block in response.iter_content(4096):
                buffer.extend(block)
                if len(buffer)>64*1024:raise ValueError('Native compact output exceeds bound')
        compact[item.file_name]=json.loads(buffer);audit.write(audit.FOLDER/item.file_name,compact[item.file_name])
    receipt=compact.get('NATIVE_LIVE_RECEIPT.json')
    if not receipt or receipt['failure'] is not None:
        return dict(observed,accepted=False,failure=compact.get('NATIVE_LIVE_FAILURE.json')
                    or (receipt['failure'] if receipt else 'COMPACT_RECEIPT_MISSING'))
    spec,_,_=binding();result=receipt['result'];upload=receipt['uploaded'];archive=receipt['archive']
    expected={k:v for k,v in LIMITS.items() if k!='initial_controls'}
    stop=audit.read(audit.FOLDER/'STOP_INTENT.json')['command'];resume=audit.read(audit.FOLDER/'RESUME_INTENT.json')['command']
    if (receipt['run_id']!=RUN or receipt['binding']!=spec['binding'] or receipt['trial']!=spec['trial']
        or receipt['status']!=upload['provider_readback'] or receipt['status']!='FULL_BYTE_SHA256_PASS'
        or receipt['automatic_replay'] is not False or receipt['formal_A2_execution_enabled'] is not False
        or result['status']!='NATIVE_LIVE_CONTROL_COMPUTED' or result['cumulative_counts']!=expected
        or result['historical_reference_recomputed'] is not False or result['new_Y_labels']!=0
        or result['optimizer_updates']!=0 or result['model_loads']!=2
        or result['comparison']['status']!='ENGINEERING_PREFIX_REPLAY_COMPARISON_PASS'
        or result['comparison']['compared_controls']!=12 or result['comparison']['continuation_query_controls']!=[13]
        or len(result['process_proofs'])!=2
        or stop!=request_value(spec,'STOP') or resume!=request_value(spec,'RESUME',checkpoint_sha256=result['checkpoint_sha256'])
        or upload['file_id']!=spec['archive_id'] or any(upload[k]!=archive[k] for k in ('name','bytes','sha256'))
        or compact.get('NATIVE_LIVE_ARCHIVE_INTENT.json')!=dict(archive=archive,file_id=spec['archive_id'])
        or observed['proof']!=request_value(spec,'COMPLETE',checkpoint_sha256=result['checkpoint_sha256'],archive_file_id=spec['archive_id'])):
        raise ValueError('Native control/budget/archive evidence differs')
    identities=[p['identity'] for p in result['process_proofs']]
    if (identities[0]['pid'],identities[0]['os_creation_identity'])==(identities[1]['pid'],identities[1]['os_creation_identity']):
        raise ValueError('Native process identity was reused')
    with drive_session().request('GET',f"{FILES}/{upload['file_id']}",params={
            'fields':'id,name,size,parents,shared,trashed,sha256Checksum'}) as response:metadata=response.json()
    if (metadata['id']!=upload['file_id'] or metadata['name']!=upload['name'] or metadata['size']!=str(upload['bytes'])
        or metadata['parents']!=[FOLDER_ID] or metadata['shared'] or metadata['trashed']
        or metadata.get('sha256Checksum',upload['sha256'])!=upload['sha256']):raise ValueError('Native archive metadata differs')
    cut = live_cut(spec)
    acceptance=dict(status='NATIVE_LIVE_CONTROL_QUALIFICATION_ACCEPTED',compute=dict(ref=REF,kernel_id=KERNEL,
        version=VERSION,provider_status=observed['status']),receipt=receipt,combined_native_live_STOP_qualified=True,
        scope=f"One historical head{cut['head']} NEW arm post-query boundary,12controls",formal_A2_execution_enabled=False,
        local_archive_download=False,automatic_replay=False)
    audit.write(audit.FOLDER/'ACCEPTANCE.json',acceptance)
    return dict(status=acceptance['status'],uploaded=upload,counts=expected)


def watch(api, *, wait_for_editor=False, clock=time.monotonic, sleep=time.sleep):
    # The provider session timeout does not cover queue time. Keep host
    # observation alive through a delayed start without changing compute caps.
    deadline = clock()+7200
    active = False
    previous = None
    while clock()<deadline:
        with audit.writer():
            result = advance(api)
            if result['status']=='COMPLETE':
                return collect(api)
        identity = (result['status'],result.get('proof',{}).get('command'),result.get('command_sent'))
        if identity!=previous:
            print(json.dumps(result),flush=True)
            previous = identity
        if result['status']=='AWAITING_EDITOR_SAVE' and not wait_for_editor:
            return result
        if result['status'] in {'ERROR','CANCELLED','CANCEL_ACKNOWLEDGED',
                                'USER_PAUSED_AT_NATIVE_CHECKPOINT'}:
            return result
        if result['status']=='RUNNING' and not active:
            deadline = clock()+960
            active = True
        sleep(min(6,max(0,deadline-clock())))
    return dict(status='OBSERVATION_WINDOW_EXPIRED',run_id=RUN,version=VERSION,
                last_provider_status=previous[0] if previous else None,automatic_replay=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('prepare','draft','inspect','advance','collect','watch'))
    parser.add_argument('--revision',type=int,choices=(1,2,3,4),default=1)
    parser.add_argument('--wait-for-editor',action='store_true',help='Observe the exact staged version before its editor submission')
    args=parser.parse_args();configure_revision(args.revision);sys.path.insert(0,str(audit.PROJECT))
    try:
        if args.operation=='prepare':
            with audit.writer():result=prepare()
        else:
            from research.kaggle_adapter_20261024.account import authenticated_api
            api=authenticated_api()
            if args.operation=='watch':
                result=watch(api,wait_for_editor=args.wait_for_editor)
            else:
                with audit.writer():result=globals()[args.operation](api)
        print(json.dumps(result,allow_nan=False))
    except Exception as error:
        print(json.dumps(dict(status='RECONCILE_SAME_NATIVE_RUN',error_type=type(error).__name__,automatic_replay=False)))
        return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
