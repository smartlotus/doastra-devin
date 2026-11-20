"""Root-only one-create/readback/save functions; no auth or provider calls on import.

Caller supplies the existing authenticated_api object and coordinates B1 capacity.
This file is not invoked by the notebook. No scheduler, polling or credential store.
"""
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest
from research.b1_remaining_kaggle_20261025 import provider_lifecycle as lifecycle
from research.b1_remaining_kaggle_20261025.dataset_transport import metadata,indexed_files
from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'.runtime/can_kaggle_20261026/runtime012_stage'
REPORT=ROOT/'reports/can_kaggle_20261026/runtime012_stage'
DATASET='lotus30/can-cpu-restore-assets012'
KERNEL='lotus30/can-cpu-restore012'

def check():
    value=read(REPORT/'STAGING.json');packet=BASE/'input'
    if value['dataset_ref']!=DATASET+'/1' or value['status']!='PROPOSED_NOT_PROVIDER_VERIFIED':raise ValueError('Frozen proposal changed')
    if set(p.name for p in packet.iterdir())!=set(value['files'])|{'dataset-metadata.json'}:raise ValueError('Unexpected upload files')
    for name,row in value['files'].items():
        p=packet/name
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('Staged bytes differ: '+name)
    if sha(packet/'dataset-metadata.json')!=value['metadata_sha256'] or sha(BASE/'notebook.ipynb')!=value['notebook_sha256']:raise ValueError('Metadata/notebook changed')
    if read(packet/'dataset-metadata.json')['isPrivate'] is not True:raise ValueError('Private metadata required')
    return value

def absent(api,kind,target):
    token=None;seen=set()
    for unused in range(12):
        response=(api.dataset_list_with_response if kind=='dataset' else api.kernels_list_with_response)(mine=True,page_token=token,page_size=100)
        if response is None:raise ValueError('Own provider inventory unavailable')
        rows=response.datasets if kind=='dataset' else response.kernels
        if any(row.ref.removeprefix('/code/')==target for row in rows or []):raise ValueError('Identity exists; reconcile, never create replacement')
        token=response.next_page_token
        if not token:return
        if token in seen:raise ValueError('Inventory cursor repeated')
        seen.add(token)
    raise ValueError('Own inventory exceeds bounded scope')

def create_once(api):
    value=check();op=BASE/'upload'
    if op.exists():raise FileExistsError('Original upload exists; reconcile only')
    absent(api,'dataset',DATASET);op.mkdir()
    atomic(op/'INTENT.json',dict(ref=DATASET,version=1,staging_sha256=sha(REPORT/'STAGING.json'),automatic_replay=False))
    original=api.with_retry;old_temp=tempfile.tempdir
    (op/'temporary').mkdir();tempfile.tempdir=str(op/'temporary')
    def once(func,*args,**kwargs):
        if getattr(func,'__name__','')=='create_dataset':return original(func,max_retries=1)
        return original(func,*args,**kwargs)
    api.with_retry=once
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result=api.dataset_create_new(str(BASE/'input'),public=False,quiet=True,convert_to_csv=False,dir_mode='skip').to_dict()
        atomic(op/'CREATE_RESPONSE.json',result)
        return dict(status='CREATE_RETURNED_REQUIRES_READBACK',ref=DATASET)
    except BaseException as exc:
        atomic(op/'ERROR.json',dict(status='UNKNOWN_RECONCILE_NO_RETRY',error_type=type(exc).__name__));raise
    finally:api.with_retry=original;tempfile.tempdir=old_temp

def input_readback(api):
    value=check();op=BASE/'upload'
    if read(op/'INTENT.json')['ref']!=DATASET:raise ValueError('Original create intent required')
    if metadata(api,DATASET)!=dict(private=True,version=1):raise ValueError('Private version1 required')
    expected={name:row['bytes'] for name,row in value['files'].items()}
    if indexed_files(api,DATASET+'/1')!=expected:raise ValueError('Exact flat provider index differs; no submit')
    dest=op/'readback'
    if dest.exists():raise FileExistsError('Existing readback retained; root reconciles, no automatic repeat')
    # Full independent readback plus largest possible ZIP envelope, preserving3GiB.
    required=sum(expected.values())+max(expected.values())+3*1024**3
    if shutil.disk_usage(BASE).free<required:raise OSError('Readback capacity/B1 coordination required')
    dest.mkdir();atomic(dest/'INTENT.json',dict(ref=DATASET+'/1',files=value['files'],free_bytes=shutil.disk_usage(BASE).free))
    for index,(name,row) in enumerate(value['files'].items()):
        attempt=dest/('%02d'%index);attempt.mkdir()
        if shutil.disk_usage(BASE).free<row['bytes']*2+3*1024**3:raise OSError('Realtime readback capacity')
        with contextlib.redirect_stdout(io.StringIO()):
            api.dataset_download_file(DATASET+'/1',name,path=str(attempt),quiet=True,force=False,unzip=False)
        candidate=attempt/name;envelope=candidate.with_suffix(candidate.suffix+'.zip')
        if not candidate.exists() and envelope.exists():
            with zipfile.ZipFile(envelope) as z:
                if z.namelist()!=[name]:raise ValueError('Unexpected provider envelope')
                with z.open(name) as inp,candidate.open('xb') as out:shutil.copyfileobj(inp,out)
        if not candidate.is_file() or candidate.stat().st_size!=row['bytes'] or sha(candidate)!=row['sha256']:raise ValueError('Full readback differs: '+name)
    if metadata(api,DATASET)!=dict(private=True,version=1):raise ValueError('Provider identity changed')
    receipt=dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED',ref=DATASET+'/1',files=value['files'],staging_sha256=sha(REPORT/'STAGING.json'))
    lifecycle.publish_exact(op/'READBACK.json',receipt);return receipt

def request():
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    check();req=ApiSaveKernelRequest();req.slug=KERNEL;req.new_title='can-cpu-restore012'
    req.text=(BASE/'notebook.ipynb').read_text();req.language='python';req.kernel_type='notebook'
    req.is_private=True;req.enable_gpu=False;req.enable_tpu=False;req.enable_internet=False
    req.dataset_data_sources=[DATASET+'/1','lotus30/act-exact-runtime-cpu001-input/1'];req.kernel_data_sources=[]
    req.session_timeout_seconds=2400;req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    return req

def submit_once(api,*,expected_mounts):
    value=check()
    # This is a pre-submit path binding, never evidence of a running VM mount.
    # The same notebook/worker checks actual paths and all bytes after startup.
    if expected_mounts!=value['expected_mounts']:raise ValueError('Expected mount paths differ from frozen config binding')
    receipt=read(BASE/'upload/READBACK.json')
    if receipt.get('status')!='PRIVATE_VERSION1_FULL_BYTES_VERIFIED' or receipt.get('files')!=value['files']:raise ValueError('Original input readback required')
    if receipt.get('staging_sha256')!=sha(REPORT/'STAGING.json'):raise ValueError('Readback staging identity differs')
    if metadata(api,DATASET)!=dict(private=True,version=1):raise ValueError('Dataset changed')
    absent(api,'kernel',KERNEL);op=BASE/'lifecycle'
    lifecycle.create(op,unit='CAN_CPU_RESTORE_ONLY_012',kernel_ref=KERNEL,
        notebook_sha256=value['notebook_sha256'],runtime_revision_sha256=sha(__file__),
        budget_seconds=2400,budget_snapshot_sha256=digest(value))
    req=request();atomic(op/'REQUEST.json',req.to_dict())
    def send():
        with api.build_kaggle_client() as client,single_save_transport(client):return client.kernels.kernels_api_client.save_kernel(req).to_dict()
    return lifecycle.save_once(op,send)

if __name__=='__main__':print(json.dumps(check(),indent=2))
