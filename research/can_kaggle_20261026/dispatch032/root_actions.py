"""Root-owned preparation and one-save interfaces. Import has no provider effects."""
import contextlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile
from .vm_runner import ARCHIVE, OWNER, sha, read, validate as validate_bundle
from .provider_compat import absent, single_save_transport
from research.b1_remaining_kaggle_20261025.dataset_transport import metadata, indexed_files
from research.can_kaggle_20261026.owner027.adapter import bind
from research.can_kaggle_20261026.resume_20261028.successor import validate
from research.can_kaggle_20261026.cloud026.bootstrap import validate_grant
ROOT=Path(__file__).resolve().parents[3]
OLD=ROOT/'reports/can_kaggle_20261026/cloud026/packet003'
DATA=['lotus30/can-cpu-restore-assets012/1','lotus30/act-exact-runtime-cpu001-input/1']

def save(path,value):
    import os
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())

def prepare(destination,*,kernel_ref,input_ref,contract_path,grant_path,restore_config_path,
            token_file,token_expires_at_epoch,exit_deadline_epoch,total_seconds):
    for ref in (kernel_ref,input_ref):
        if not re.fullmatch(r'lotus30/[a-z0-9][a-z0-9-]*',ref):raise ValueError('Explicit new private ref required')
    if type(total_seconds) is not int or total_seconds<=0:raise ValueError('Actual finite provider duration required')
    c=read(contract_path);validate(read(OLD/'packet/PARENT_REFERENCE.json'),c)
    validate_grant(read(grant_path),c,sha(grant_path))
    if c['source_files']!=read(OLD/'packet/CONTRACT_CANDIDATE.json')['source_files']:raise ValueError('Packet003 source identity required')
    times=[time.time(),c['restore_deadline_epoch'],c['stop_new_native_epoch'],exit_deadline_epoch,c['sync_deadline_epoch'],c['release_trigger_epoch'],c['hard_deadline_epoch']]
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in times+[token_expires_at_epoch]) or times!=sorted(set(times)):raise ValueError('Finite ordered boundaries required')
    if token_expires_at_epoch<=c['hard_deadline_epoch']+60 or c['hard_deadline_epoch']>time.time()+total_seconds:raise ValueError('Token or duration does not cover hard boundary')
    owner=ROOT/'research/can_kaggle_20261026/owner027/adapter.py'
    if sha(OLD/'source026.tar')!=ARCHIVE or sha(owner)!=OWNER:raise ValueError('Frozen source changed')
    if read(restore_config_path)!=read(ROOT/'reports/can_kaggle_20261026/cloud026/RESTORE_CONFIG.template.json'):raise ValueError('Original restore aliases required')
    d=Path(destination);d.mkdir(parents=True,exist_ok=False);b=d/'input';b.mkdir()
    sources={'source026.tar':OLD/'source026.tar','owner027_adapter.py':owner,'CONTRACT.json':Path(contract_path),'GRANT.json':Path(grant_path),'RESTORE_CONFIG.json':Path(restore_config_path),'short_token.json':Path(token_file),'owned_controller.py':OLD/'packet/source/research/can_kaggle_20261026/controller021/owned_controller.py','vm_runner.py':Path(__file__).with_name('vm_runner.py'),'supervisor.py':Path(__file__).with_name('supervisor.py')}
    for name,path in sources.items():shutil.copyfile(path,b/name)
    m=dict(files={n:dict(bytes=(b/n).stat().st_size,sha256=sha(b/n)) for n in sources},exit_deadline_epoch=exit_deadline_epoch,token_expires_at_epoch=token_expires_at_epoch,native_seconds_cap=605,total_seconds=total_seconds)
    save(b/'BUNDLE.json',m)
    validate_bundle(b,sha(b/'BUNDLE.json'))
    save(b/'dataset-metadata.json',dict(id=input_ref,title=input_ref.split('/')[1],licenses=[{'name':'other'}],isPrivate=True))
    mount='/kaggle/input/datasets/'+input_ref
    code="""import hashlib,json,subprocess,sys,time
from pathlib import Path
bundle=Path(MOUNT)
if hashlib.sha256((bundle/'BUNDLE.json').read_bytes()).hexdigest()!=DIGEST:raise ValueError('Mounted manifest differs')
m=json.loads((bundle/'BUNDLE.json').read_bytes())
for name in ('supervisor.py','CONTRACT.json'):
    if hashlib.sha256((bundle/name).read_bytes()).hexdigest()!=m['files'][name]['sha256']:raise ValueError('Mounted source differs')
c=json.loads((bundle/'CONTRACT.json').read_bytes())
if time.time()>=c['hard_deadline_epoch']-10:raise TimeoutError('Original clock exhausted')
with open('/kaggle/working/can_supervisor032.log','xb') as log:
    p=subprocess.Popen([sys.executable,'-I','-B',str(bundle/'supervisor.py'),str(bundle),DIGEST],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    rc=p.wait(timeout=max(.01,c['hard_deadline_epoch']-time.time()+1))
if rc:raise RuntimeError('Bounded wrapper failed; preserve same submission, no replay')
""".replace('MOUNT',repr(mount)).replace('DIGEST',repr(sha(b/'BUNDLE.json')))
    save(d/'notebook.ipynb',dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code)]))
    staged=dict(kernel_ref=kernel_ref,input_ref=input_ref,files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in b.iterdir() if p.name!='dataset-metadata.json'},metadata_sha256=sha(b/'dataset-metadata.json'),notebook_sha256=sha(d/'notebook.ipynb'),total_seconds=total_seconds,bundle_sha256=sha(b/'BUNDLE.json'),mount=mount)
    save(d/'STAGING.json',staged);return staged

def check(destination):
    d=Path(destination);s=read(d/'STAGING.json')
    if set(p.name for p in (d/'input').iterdir())!=set(s['files'])|{'dataset-metadata.json'}:raise ValueError('Input file set changed')
    meta=read(d/'input/dataset-metadata.json')
    if meta.get('isPrivate') is not True or meta.get('id')!=s['input_ref'] or sha(d/'input/dataset-metadata.json')!=s['metadata_sha256']:raise ValueError('Private input metadata changed')
    if sha(d/'notebook.ipynb')!=s['notebook_sha256']:raise ValueError('Notebook changed')
    for n,r in s['files'].items():
        if sha(d/'input'/n)!=r['sha256'] or (d/'input'/n).stat().st_size!=r['bytes']:raise ValueError('Input changed')
    return s

def readback(api,destination):
    d=Path(destination);s=check(d);ref=s['input_ref']
    if metadata(api,ref)!=dict(private=True,version=1):raise ValueError('Exact private input version1 required')
    if indexed_files(api,ref+'/1')!={k:v['bytes'] for k,v in s['files'].items()}:raise ValueError('Exact input index differs')
    out=d/'readback';out.mkdir(exist_ok=False);save(out/'INTENT.json',dict(ref=ref+'/1',automatic_replay=False))
    for i,(name,row) in enumerate(s['files'].items()):
        dest=out/str(i);dest.mkdir()
        if shutil.disk_usage(out).free<row['bytes']*2+1048576:raise OSError('Actual readback capacity insufficient')
        with contextlib.redirect_stdout(io.StringIO()):api.dataset_download_file(ref+'/1',name,path=str(dest),quiet=True,force=False,unzip=False)
        p=dest/name
        if not p.exists() and p.with_suffix(p.suffix+'.zip').exists():
            with zipfile.ZipFile(p.with_suffix(p.suffix+'.zip')) as z:
                if z.namelist()!=[name]:raise ValueError('Unexpected archive')
                with z.open(name) as src,p.open('xb') as target:shutil.copyfileobj(src,target)
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('Full readback differs')
    if metadata(api,ref)!=dict(private=True,version=1):raise ValueError('Input identity changed')
    result=dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED',ref=ref+'/1',files=s['files'],staging_sha256=sha(d/'STAGING.json'))
    save(d/'READBACK.json',result);return result

def request(destination):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    d=Path(destination);s=check(d);req=ApiSaveKernelRequest();req.slug=s['kernel_ref'];req.new_title=s['kernel_ref'].split('/')[1]
    req.text=(d/'notebook.ipynb').read_text();req.language='python';req.kernel_type='notebook'
    req.is_private=True;req.enable_gpu=False;req.enable_tpu=False;req.enable_internet=True
    req.dataset_data_sources=[s['input_ref']+'/1']+DATA;req.kernel_data_sources=[]
    req.session_timeout_seconds=s['total_seconds'];req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    return req

def submit_once(api,destination):
    d=Path(destination);s=check(d);r=read(d/'READBACK.json')
    if r!=dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED',ref=s['input_ref']+'/1',files=s['files'],staging_sha256=sha(d/'STAGING.json')):raise ValueError('Actual matching readback required')
    for ref in [s['input_ref']]+[x.rsplit('/',1)[0] for x in DATA]:
        if metadata(api,ref)!=dict(private=True,version=1):raise ValueError('Private input changed')
    c=read(d/'input/CONTRACT.json')
    if time.time()>=c['restore_deadline_epoch']:raise TimeoutError('Original setup window exhausted')
    absent(api,'kernel',s['kernel_ref']);req=request(d);op=d/'lifecycle'
    op.mkdir(exist_ok=False)
    save(op/'INTENT.json',dict(unit=c['job'],kernel_ref=s['kernel_ref'],notebook_sha256=s['notebook_sha256'],runtime_revision_sha256=sha(__file__),budget_seconds=s['total_seconds'],budget_snapshot_sha256=sha(d/'STAGING.json'),automatic_replay=False))
    save(op/'REQUEST.json',req.to_dict());clock=dict(submitted_at_epoch=time.time(),total_seconds=s['total_seconds'],native_seconds_cap=605);save(op/'DISPATCH_CLOCK.json',clock)
    def send():
        with api.build_kaggle_client() as client,single_save_transport(client):raw=client.kernels.kernels_api_client.save_kernel(req).to_dict()
        save(op/'ACTUAL_SAVE_RESPONSE.json',raw)
        bind(raw,clock,c,sha(d/'input/CONTRACT.json'))
        return raw
    save(op/'SAVE_ATTEMPT.json',dict(ref=s['kernel_ref'],automatic_replay=False))
    try:
        raw=send()
        result=bind(raw,clock,c,sha(d/'input/CONTRACT.json'))
        save(op/'SUBMISSION.json',result);return result
    except BaseException as exc:
        save(op/'SAVE_ERROR.json',dict(status='UNKNOWN_RECONCILE_NO_RETRY',error_type=type(exc).__name__));raise

def start_owner(destination,*,provider_python,provider_cwd,drive_source,namespace,token_file,output):
    if sys.platform!='linux':raise ValueError('Native Linux external owner required')
    d=Path(destination).resolve();check(d);c=read(d/'input/CONTRACT.json');op=d/'lifecycle'
    bind(read(op/'ACTUAL_SAVE_RESPONSE.json'),read(op/'DISPATCH_CLOCK.json'),c,sha(d/'input/CONTRACT.json'))
    if sha(drive_source)!=c['storage']['source_sha256'] or sha(namespace)!=c['storage']['namespace_sha256']:raise ValueError('Original transport/namespace required')
    output=Path(output).resolve()
    if output.exists() or not output.parent.is_dir():raise ValueError('Fresh owner output with existing parent required')
    argv=[str(Path(provider_python).resolve()),'-B',str(ROOT/'research/can_kaggle_20261026/owner027/adapter.py')]
    values={'submission':op/'ACTUAL_SAVE_RESPONSE.json','dispatch-clock':op/'DISPATCH_CLOCK.json','contract':d/'input/CONTRACT.json','contract-sha256':sha(d/'input/CONTRACT.json'),'drive-source':drive_source,'drive-source-sha256':sha(drive_source),'namespace':namespace,'namespace-sha256':sha(namespace),'token-file':token_file,'provider-python':provider_python,'provider-cwd':provider_cwd,'destination':output}
    for key,value in values.items():argv+=['--'+key,str(value)]
    save(op/'OWNER_START_INTENT.json',dict(destination=str(output),automatic_replay=False))
    with output.with_suffix('.stdout.log').open('xb') as out,output.with_suffix('.stderr.log').open('xb') as err:
        p=subprocess.Popen(argv,cwd=provider_cwd,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
    save(op/'OWNER_PROCESS.json',dict(pid=p.pid,launched_at_epoch=time.time(),status='STARTED_NOT_BINDING_OR_RELEASE_PROOF'));return p.pid
