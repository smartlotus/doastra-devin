"""Root-operated CPU probe packet, one-submit, bounded service and acceptance.

prepare is local and contains no credentials. Other commands are explicit root
actions; this module has no provider/auth/model side effects at import.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from research.act_time_20261021.formal_contract import digest, file_sha, read
from research.act_time_20261021.formal_ledger import durable_new
from research.act_time_20261021.formal_access import OWNER, PROTOCOL
from research.act_time_20261021.formal_access import credential
from research.act_time_kaggle_20261026.revision003.boundary_mailbox import DriveContents, ExistingWindowsProducer
from research.act_time_kaggle_20261026.revision005.probe import (
    ZERO, REF, ROUNDS, PARENT, PRIVATE_INPUT, load_transport, verify_namespace_owner,
    validate_config, host_service, accept,
)

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'reports/act_time_kaggle_20261026/revision005/packet001'
SOURCE_DATASET='lotus30/acttime-boundary-source005'
PRIVATE_DATASET='lotus30/acttime-boundary-private004'
SEALED=ROOT/'.runtime/kaggle_adapter_20261024/act_time_packet_bound024'
FILES=[
 'research/act_time_20261021/formal_access.py',
 'research/act_time_20261021/formal_contract.py',
 'research/act_time_20261021/formal_ledger.py',
 'research/act_time_kaggle_20261026/revision003/boundary_mailbox.py',
 'research/act_time_kaggle_20261026/revision005/probe.py',
 'research/act_time_kaggle_20261026/revision005/windows_store_bridge.py',
]


def prepare(base=BASE):
    base=Path(base).resolve();base.relative_to(ROOT/'reports/act_time_kaggle_20261026/revision005')
    base.mkdir(parents=True,exist_ok=False)
    contract=read(SEALED/'CONTRACT_METADATA_BOUND.json');nonce=uuid.uuid4().hex
    identity=dict(protocol=PROTOCOL,scope_id=contract['task'],owner_thread=OWNER,
        contract_sha256=file_sha(SEALED/'CONTRACT_METADATA_BOUND.json'),
        data_manifest_sha256=contract['bindings']['data_manifest']['sha256'],
        model_manifest_sha256=contract['bindings']['model_manifest']['sha256'],
        endpoint=REF+'/version/1',notebook_uuid=nonce,namespace_parent_id=PARENT)
    config=dict(schema='acttime.cpu-boundary-probe005.v1',kernel_ref=REF,launch_nonce=nonce,
        identity=identity,wall_seconds=600,rounds=list(ROUNDS),required_seconds=240,
        wait_seconds=180,private_input=PRIVATE_INPUT,retry=False,scientific_calls=ZERO,
        logical_base='/content/acttime-cpu005-'+nonce)
    validate_config(config);durable_new(base/'CONFIG.json',config)
    members={name:(ROOT/name).read_bytes().decode('utf8') for name in FILES}
    members['drive_transport.py']=(SEALED/'drive_transport.py').read_bytes().decode('utf8')
    members['NAMESPACE.json']=(SEALED/'NAMESPACE.json').read_bytes().decode('utf8')
    members['CONFIG.json']=(base/'CONFIG.json').read_bytes().decode('utf8')
    bundle=dict(files=members,sha256={name:hashlib.sha256(body.encode('utf8')).hexdigest() for name,body in members.items()})
    durable_new(base/'input/source_bundle.json',bundle)
    durable_new(base/'input/dataset-metadata.json',dict(id=SOURCE_DATASET,title='acttime-boundary-source005',licenses=[dict(name='other')]))
    source_sha=file_sha(base/'input/source_bundle.json')
    code=f'''import hashlib,json,os,pathlib,signal,sys
def _deadline(signum,frame): raise TimeoutError("CPU probe600s cap")
signal.signal(signal.SIGALRM,_deadline);signal.alarm(600)
os.umask(0o077)
p=pathlib.Path('/kaggle/input/datasets/lotus30/acttime-boundary-source005/source_bundle.json')
assert hashlib.sha256(p.read_bytes()).hexdigest()=={source_sha!r}, 'source bundle mismatch'
b=json.loads(p.read_text()); root=pathlib.Path('/tmp/acttime-code005-{nonce}')
root.mkdir(mode=0o700,exist_ok=False)
for name,body in b['files'].items():
 rel=pathlib.PurePosixPath(name)
 assert not rel.is_absolute() and '..' not in rel.parts
 raw=body.encode('utf8'); assert hashlib.sha256(raw).hexdigest()==b['sha256'][name]
 dest=root.joinpath(*rel.parts);dest.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
 with dest.open('xb') as f: f.write(raw)
 os.chmod(dest,0o600)
sys.path.insert(0,str(root))
from research.act_time_kaggle_20261026.revision005.probe import worker
raise SystemExit(worker(root/'CONFIG.json',root))
'''
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python3',language='python')),
        cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))])
    durable_new(base/'notebook.ipynb',notebook)
    prepared=dict(status='PREPARED_NO_CREDENTIALS_NO_PROVIDER',kernel_ref=REF,launch_nonce=nonce,
        host_sha256=file_sha(__file__),
        config_sha256=file_sha(base/'CONFIG.json'),source_sha256=source_sha,notebook_sha256=file_sha(base/'notebook.ipynb'),
        files={name:file_sha(ROOT/name) for name in FILES},source_dataset=SOURCE_DATASET+'/1',
        private_dataset=PRIVATE_DATASET+'/1',gpu=False,tpu=False,internet=True,wall_seconds=600,**ZERO)
    durable_new(base/'PREPARED.json',prepared);return prepared


def check(base):
    base=Path(base);value=read(base/'PREPARED.json');validate_config(read(base/'CONFIG.json'))
    if (file_sha(base/'CONFIG.json')!=value['config_sha256']
            or file_sha(__file__)!=value.get('host_sha256')
            or file_sha(base/'input/source_bundle.json')!=value['source_sha256']
            or file_sha(base/'notebook.ipynb')!=value['notebook_sha256']
            or any(file_sha(ROOT/name)!=sha for name,sha in value['files'].items())):
        raise ValueError('Prepared packet/source changed; no submission')
    return value


def submit(base, admission_path, api):
    """Exactly one explicit SaveKernel; inputs must already be privately staged.

    Admission is the root's original full-byte input readback receipt, containing
    only hashes/size/privacy, never credential bodies. Live metadata/index also
    rechecked here. This command never creates or edits a dataset.
    """
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata,indexed_files
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.b1_remaining_kaggle_20261025 import provider_lifecycle as lifecycle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    base=Path(base);prepared=check(base);admission=read(admission_path)
    if admission.get('schema')!='acttime.cpu005.private-input-readback.v1':
        raise ValueError('Actual root private input readback receipt required')
    for ref,name in ((SOURCE_DATASET,'source_bundle.json'),(PRIVATE_DATASET,'access.json')):
        row=admission['datasets'][ref]
        if (row.get('version')!=1 or row.get('private') is not True
                or row.get('full_byte_readback_verified') is not True
                or set(row.get('files',{}))!={name}):
            raise ValueError('Exact private version1/fullbyte input evidence required')
        item=row['files'][name]
        if len(item.get('sha256',''))!=64 or not 0<item.get('bytes',0):
            raise ValueError('Actual input bytes/hash required')
        if metadata(api,ref)!=dict(private=True,version=1) or indexed_files(api,ref+'/1')!={name:item['bytes']}:
            raise ValueError('Actual input namespace/version/index differs')
        if ref==SOURCE_DATASET and item['sha256']!=prepared['source_sha256']:
            raise ValueError('Source full-byte readback differs')
        if ref==PRIVATE_DATASET and row.get('expires_at_epoch',0)<=time.time()+600:
            raise ValueError('Bootstrap grant lifetime insufficient before submission')
    # Refuse pre-existing ref/version: never turn this probe into a replay.
    token=None
    for unused in range(12):
        response=api.kernels_list_with_response(mine=True,page_token=token,page_size=100)
        if any(row.ref.removeprefix('/code/')==REF for row in response.kernels or []):
            raise ValueError('Probe ref already exists; reconcile only')
        token=response.next_page_token
        if not token:break
    else:raise ValueError('Own kernel inventory not fully resolved')
    req=ApiSaveKernelRequest();req.slug=REF;req.new_title='acttime-boundary-cpu005'
    req.text=(base/'notebook.ipynb').read_text();req.language='python';req.kernel_type='notebook'
    req.is_private=True;req.enable_gpu=False;req.enable_tpu=False;req.enable_internet=True
    req.dataset_data_sources=[SOURCE_DATASET+'/1',PRIVATE_DATASET+'/1'];req.kernel_data_sources=[]
    req.session_timeout_seconds=600;req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    operation=base/'lifecycle'
    lifecycle.create(operation,unit='ACTTIME_CPU_BOUNDARY_ONLY',kernel_ref=REF,
        notebook_sha256=prepared['notebook_sha256'],runtime_revision_sha256=file_sha(__file__),
        budget_seconds=600,budget_snapshot_sha256=digest(prepared))
    durable_new(base/'INPUT_ADMISSION.json',admission)
    durable_new(operation/'REQUEST.json',req.to_dict())
    def send():
        with api.build_kaggle_client() as client,single_save_transport(client):
            return client.kernels.kernels_api_client.save_kernel(req).to_dict()
    return lifecycle.save_once(operation,send)


def process_identity():
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        kernel.GetProcessTimes.argtypes=[wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4
        values=[wintypes.FILETIME() for unused in range(4)]
        if not kernel.GetProcessTimes(kernel.GetCurrentProcess(),*[ctypes.byref(x) for x in values]):
            raise OSError('Cannot bind current process creation identity')
        created=(values[0].dwHighDateTime<<32)|values[0].dwLowDateTime
    else:
        created=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]
    return dict(pid=os.getpid(),creation_identity=str(created))


def claim_host(base,private,guard_access):
    base=Path(base).resolve();config=read(base/'CONFIG.json')
    claim=dict(launch_nonce=config['launch_nonce'],private=str(Path(private).resolve()),
               guard_access=str(Path(guard_access).resolve()),owner=process_identity(),
               status='CLAIMED_SINGLE_WRITER_NO_REENTRY',automatic_replay=False)
    # Nonce is also globally unique within this project; copying the packet to
    # another base cannot bypass the original claim. No dead-owner auto-takeover.
    global_claim=ROOT/'.runtime/act_time_kaggle_20261026/cpu005_host_claims'/(config['launch_nonce']+'.json')
    durable_new(global_claim,dict(claim,packet_base=str(base)))
    durable_new(base/'HOST_CLAIM.json',claim)
    return claim


def supervise(argv,private,seconds):
    """Bound one exact child handle, not a PID scan or another user's process."""
    if not 0<seconds<=600:raise ValueError('Remaining host deadline exhausted')
    private=Path(private)
    with (private/'child.stdout.log').open('xb') as stdout,(private/'child.stderr.log').open('xb') as stderr:
        child=subprocess.Popen(argv,stdout=stdout,stderr=stderr,stdin=subprocess.DEVNULL)
        durable_new(private/'CHILD_OWNER.json',dict(pid=child.pid,parent=process_identity(),
                    max_remaining_seconds=seconds,scope='ACTTIME_CPU005_HOST_ONLY'))
        try:
            code=child.wait(timeout=seconds)
            return dict(status='CHILD_EXITED',exit_code=code,pid=child.pid)
        except subprocess.TimeoutExpired:
            # Popen holds the exact process handle on Windows. Preserve all
            # OAuth/upload intents; local termination does not prove remote rollback.
            child.kill();child.wait(timeout=10)
            return dict(status='HOST_DEADLINE_UNKNOWN_NO_REPLAY',exit_code=child.returncode,pid=child.pid)


def serve(base,private,guard_access):
    """Native host supervisor: network/refresh only occurs in its600s child."""
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    started=time.monotonic()
    base=Path(base);check(base);config=read(base/'CONFIG.json')
    private=Path(private).resolve();private.relative_to(ROOT/'.runtime')
    guard_access=Path(guard_access).resolve();guard_access.relative_to(ROOT/'.runtime')
    claim_host(base,private,guard_access)
    if private.exists():raise FileExistsError('Existing service identity; inspect, no automatic re-entry')
    private.mkdir(parents=True,exist_ok=False);protect(private)
    argv=[sys.executable,'-B','-m','research.act_time_kaggle_20261026.revision005.host','serve-child',
          '--base',str(base.resolve()),'--private',str(private),'--guard-access',str(guard_access)]
    outcome=supervise(argv,private,600-(time.monotonic()-started))
    durable_new(base/'HOST_SUPERVISOR_RESULT.json',outcome)
    if outcome['status']!='CHILD_EXITED' or outcome['exit_code']!=0:
        return dict(status='HOST_FAILED_OR_UNKNOWN_NO_REPLAY',supervisor=outcome,**ZERO)
    result=read(private/'CHILD_RESULT.json')
    durable_new(base/'HOST_RESULT.json',result)
    return result


def serve_child(base,private,guard_access):
    """Internal child; an independently launched second service is refused."""
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    base=Path(base).resolve();private=Path(private).resolve();guard_access=Path(guard_access).resolve()
    check(base);config=read(base/'CONFIG.json');claim=read(base/'HOST_CLAIM.json')
    if (claim['owner']['pid']!=os.getppid() or claim['private']!=str(private)
            or claim['guard_access']!=str(guard_access) or claim['launch_nonce']!=config['launch_nonce']):
        raise ValueError('Only exact claimed parent may launch one host child')
    durable_new(private/'SERVICE_ENTERED.json',dict(owner=process_identity(),launch_nonce=config['launch_nonce']))
    # Guard is separately retained bootstrap, never mutable producer target.
    if guard_access==ExistingWindowsProducer(ROOT).target:
        raise ValueError('Independent bootstrap guard required')
    admission=read(base/'INPUT_ADMISSION.json')
    if file_sha(guard_access)!=admission['datasets'][PRIVATE_DATASET]['files']['access.json']['sha256']:
        raise ValueError('Guard differs from exact admitted private bootstrap')
    credential(guard_access,file_sha(guard_access),time.time()+420)
    mailbox=setup_host(config,private,guard_access)
    # Original protect expects a directory. Candidate files inherit protected parent.
    def protect_path(path):protect(path if Path(path).is_dir() else Path(path).parent)
    result=host_service(config,mailbox,private,guard_access,ExistingWindowsProducer(ROOT),protect_path)
    durable_new(private/'CHILD_RESULT.json',result);return result


def setup_host(config,private,guard_access):
    from .windows_store_bridge import windows_transport
    tr=windows_transport();auth=tr.ShortAuth(guard_access)
    api=tr.DriveAPI(auth);namespace=read(SEALED/'NAMESPACE.json')
    verify_namespace_owner(api,namespace)
    store=tr.Store(api,private=private/'store');store.bind_namespace(namespace,'act_time')
    mailbox=DriveContents(store,config['logical_base'],config['launch_nonce'],PARENT)
    return mailbox


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','submit','serve','serve-child','accept','log-interface'])
    parser.add_argument('--base',type=Path,default=BASE);parser.add_argument('--admission',type=Path)
    parser.add_argument('--private',type=Path);parser.add_argument('--guard-access',type=Path);parser.add_argument('--worker-result',type=Path)
    args=parser.parse_args()
    if args.command=='prepare':result=prepare(args.base)
    elif args.command=='submit':
        from .windows_store_bridge import dependency_check
        dependency_check()  # Native NumPy/Google stack, existing SDK appended locally.
        from research.kaggle_adapter_20261024.account import authenticated_api
        result=submit(args.base,args.admission,authenticated_api())
    elif args.command=='serve':result=serve(args.base,args.private,args.guard_access)
    elif args.command=='serve-child':result=serve_child(args.base,args.private,args.guard_access)
    elif args.command=='accept':
        check(args.base);worker_result=read(args.worker_result)
        if worker_result.get('config_sha256')!=file_sha(args.base/'CONFIG.json'):
            raise ValueError('Returned worker config differs from exact submitted bytes')
        result=accept(worker_result,read(args.base/'HOST_RESULT.json'),read(args.base/'CONFIG.json'))
        durable_new(args.base/'ACCEPTANCE.json',result)
    else:
        result=dict(method='GetKernelSessionLogsStream',required_field='kernel_session_id',
                    save_kernel_response_contains_session_id=False,
                    selected_fallback='Exact launch-nonce Drive REQUESTs; host3/6/12/15s bounded polling; no guessed session ID')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
