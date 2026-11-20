"""Own one newly granted C2 pure-math diagnostic VM, never an old retry."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
REPORT=ROOT/'reports/branch3_can_r2_20261020/jit_factorial_v2'
SESSION='doastra-can-c2-jit-factorial-v2-20261021'
REMOTE='/content/doastra_can_c2_jit_factorial_v2'
WSL='/mnt/c/Users/28389/Desktop/doastraforgpt'
CLI=['wsl.exe','-d','Ubuntu-24.04','--cd',WSL,'--exec','.runtime/colab_cli_20261020/venv/bin/python','-B','extensions/can_r2/jit_factorial_cli_v2.py','--jit-factorial-v2']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name,value):
    with (REPORT/name).open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.write('\n')


def call(*args):subprocess.run(CLI+list(args),cwd=ROOT,check=True,timeout=180)


def build_archive(contract,raw,archive):
    # Exact allowlist, never recursively package credential/runtime folders.
    with tarfile.open(archive,'x:gz') as t:
        for rel,h in contract['source_files'].items():
            p=(ROOT/rel).resolve();p.relative_to(ROOT.resolve())
            if p.suffix!='.py' or '.runtime' in p.parts or sha(p)!=h:raise ValueError('Exact public source only in package')
            t.add(p,arcname='source/'+rel)
        info=tarfile.TarInfo('NATIVE_CONTRACT.json');info.size=len(raw);t.addfile(info,io.BytesIO(raw))
        for name,item in contract['auxiliary_files'].items():
            if name not in ['DRIVE_NAMESPACE_CAN.json','PUBLIC_T0_ADMISSION.json']:raise ValueError('Only public namespace/admission package inputs')
            p=(ROOT/item['path']).resolve();p.relative_to(ROOT.resolve())
            if '.runtime' in p.parts or sha(p)!=item['sha256']:raise ValueError('Public admission artifact differs')
            t.add(p,arcname=name)


def freeze():
    grant=json.loads((REPORT/'RESOURCE_GRANT.json').read_text())
    if grant['status']!='PUBLIC_COORDINATOR_GRANTED_CAN_C2_JIT_FACTORIAL_V2' or grant['owner_chat']!='01a15680-b37d-7193-9190-f5410765f9a7':raise ValueError('New diagnostic resource grant required')
    candidate=REPORT/'CONTRACT_CANDIDATE.json'
    if not candidate.exists():raise ValueError('New public-transport candidate required; old mount draft cannot launch')
    if grant.get('candidate_sha256')!=sha(candidate):raise ValueError('Public ticket must bind this exact C2 candidate')
    c=json.loads(candidate.read_text())
    from extensions.can_r2.jit_factorial_binding_v2 import load_binding
    storage,auxiliary=load_binding(ROOT,REPORT)
    if grant.get('t0_status')!='T0_PASS' or grant.get('t0_receipt_sha256')!=storage['t0_sha256']:raise ValueError('New public ticket must bind actual T0 receipt')
    c['storage']=storage;c['auxiliary_files']=auxiliary
    c['source_files'][storage['source_file']]=storage['source_sha256']
    if [x['label'] for x in c['cells']]!=['O0_AS8','O1_AS8','O0_FREE','O1_FREE'] or c['controls']!=0:raise ValueError('Only fixed C2 factorial admitted')
    if any(grant[k]!=v for k,v in [('cpu_vms',1),('gpu_vms',0),('max_lease_seconds',900),('automatic_replacement',0)]):raise ValueError('Grant scope differs')
    for rel,h in c['source_files'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Candidate source differs')
    c.update(status='FROZEN_CAN_C2_JIT_FACTORIAL',owner_chat=c['owner'],candidate_sha256=sha(candidate),resource_grant_sha256=sha(REPORT/'RESOURCE_GRANT.json'))
    local=set(c['source_files'])|{'extensions/can_r2/jit_factorial_cli_v2.py','extensions/can_r2/jit_factorial_control_v2.py','extensions/can_r2/jit_factorial_deadline_v2.py','extensions/can_r2/jit_factorial_closeout_v2.py','extensions/can_r2/jit_factorial_binding_v2.py','extensions/can_r2/construction_binding.py','extensions/can_r2/publish_jit_factorial_access_v2.py','extensions/can_r2/cost_admission.py','extensions/can_r2/scripts/cli.py','extensions/can_r2/owned_transport.py'}
    c['local_sources']={p:sha(ROOT/p) for p in sorted(local)}
    existing=REPORT/'CPU_PREPARATION_CONTRACT.json'
    if existing.exists():
        if json.loads(existing.read_text())!=c:raise ValueError('Existing frozen contract differs; no overwrite')
        print('Existing exact frozen contract reused; allocation remains at most one');return
    write('CPU_PREPARATION_CONTRACT.json',c);print('Frozen new grant/source/conditions; no allocation')


def launch():
    c=json.loads((REPORT/'CPU_PREPARATION_CONTRACT.json').read_text())
    for rel,h in c['local_sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Frozen source drift')
    if (REPORT/'ALLOCATION_REQUEST.json').exists() or (REPORT/'CPU_BINDING.json').exists():raise ValueError('Existing allocation request; reconcile exact server, no duplicate')
    # Public T0 was already qualified. Use its export interface once before
    # paying for a VM; this task's whole900s lease fits one fresh access slot.
    export=['wsl.exe','-d','Ubuntu-24.04','--cd',WSL,'--exec','.runtime/colab_cli_20261020/venv/bin/python','-B',c['storage']['source_file'],'--max-seconds','120','export-token','--line','can','--min-valid-seconds','1500']
    exported=subprocess.run(export,cwd=ROOT,capture_output=True,text=True,timeout=125)
    if exported.returncode:raise RuntimeError('Public short-credential export failed before VM allocation; no login/browser fallback')
    value=json.loads(exported.stdout.strip().splitlines()[-1])
    if value.get('status')!='SHORT_CREDENTIAL_FILE_SAVED' or value.get('contains_refresh_token') is not False:raise ValueError('Public access-only handoff missing')
    private=ROOT/'.runtime/drive_transport_20261021/private/short/access-can.json'
    from extensions.can_r2.publish_jit_factorial_access import credential
    _,expiry=credential(private,time.time()+1200)
    write('ACCESS_EXPORT_METADATA.json',dict(status='ACCESS_ONLY_FULL_LEASE_CANDIDATE_EXPORTED',expires_at_epoch=expiry,contains_refresh_token=False,source='PublicqualifiedCLIexport-token; no master credentials uploaded'))
    error=None
    try:call('new','-s',SESSION)
    except BaseException as exc:error=exc
    if (REPORT/'CPU_BINDING.json').exists():
        source="import subprocess,sys\nf=open('.runtime/can_c2_jit_v2_deadline.log','xb')\np=subprocess.Popen([sys.executable,'-B','extensions/can_r2/jit_factorial_deadline_v2.py'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)\nprint(p.pid)\n"
        p=REPORT/'START_DEADLINE.py';p.open('x').write(source)
        subprocess.run(['wsl.exe','-d','Ubuntu-24.04','--cd',WSL,'--exec','.runtime/colab_cli_20261020/venv/bin/python',p.relative_to(ROOT).as_posix()],cwd=ROOT,check=True)
    if error is not None:
        if (REPORT/'CPU_BINDING.json').exists():write('RELEASE_READY.json',dict(status='ALLOCATION_RESPONSE_FAILED_BEFORE_DISPATCH',epoch=time.time(),no_native_dispatch=True))
        raise error
    with (ROOT/'.runtime/can_c2_jit_v2_pipeline.log').open('xb') as log:
        worker=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'wait-dispatch'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    write('LOCAL_OWNER.json',dict(pid=worker.pid,epoch=time.time(),transport='PublicAPIaccess-only;no perVMmount/login'))
    print('One granted CPU reserved; private access publication/providerprobe precedes restore/conditions')


def wait_dispatch():
    if (REPORT/'STOP_REQUESTED.json').exists():raise RuntimeError('User STOP')
    dispatch()


def dispatch():
    b=json.loads((REPORT/'CPU_BINDING.json').read_text());c=json.loads((REPORT/'CPU_PREPARATION_CONTRACT.json').read_text())
    if (REPORT/'DISPATCH_REQUESTED.json').exists() or (REPORT/'STOP_REQUESTED.json').exists():raise ValueError('No duplicate/STOP dispatch')
    for rel,h in c['local_sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Frozen source drift')
    start=b['allocation_epoch'];c.update(endpoint=b['endpoint'],allocation_epoch=start,restore_deadline_epoch=start+300,stop_new_native_epoch=start+600,sync_deadline_epoch=start+720,release_trigger_epoch=start+780,hard_deadline_epoch=start+900)
    if time.time()+300>c['stop_new_native_epoch']:raise TimeoutError('Cannot fit deployment and diagnostic reserves')
    raw=(json.dumps(c,indent=2)+'\n').encode();anchor=hashlib.sha256(raw).hexdigest();(REPORT/'NATIVE_CONTRACT.json').open('xb').write(raw)
    archive=ROOT/'.runtime/can_c2_jit_v2_source.tar.gz'
    build_archive(c,raw,archive)
    # Only create an empty private credential directory in the idle kernel.
    # No Drive mount, model or analysis command is inserted here.
    setup=REPORT/'PRIVATE_STAGE_SETUP.py';setup.open('x').write("from pathlib import Path\nimport os\np=Path('/content/.doastra_private/can_c2_jit_v2');p.mkdir(parents=True,exist_ok=True);os.chmod(p,0o700)\n")
    call('exec','-s',SESSION,'-f',setup.relative_to(ROOT).as_posix())
    publisher=['wsl.exe','-d','Ubuntu-24.04','--cd',WSL,'--exec','.runtime/colab_cli_20261020/venv/bin/python','-B','extensions/can_r2/publish_jit_factorial_access_v2.py','.runtime/drive_transport_20261021/private/short/access-can.json']
    p=subprocess.run(publisher,cwd=ROOT,capture_output=True,text=True,timeout=115)
    if p.returncode:raise RuntimeError('Private access-only publication/readback failed; no supervisor dispatch')
    publication=json.loads(p.stdout.strip().splitlines()[-1])
    if publication.get('endpoint')!=b['endpoint'] or publication.get('verified_readback') is not True or publication.get('atomic_publication') is not True:raise ValueError('Private publication receipt incomplete')
    write('ACCESS_PUBLICATION_RECEIPT.json',publication)
    code="""from pathlib import Path
import hashlib,json,os,subprocess,sys,tarfile,time
b=Path(REMOTE);b.mkdir();p=Path('/content/can_c2_jit_v2_source.tar.gz')
assert hashlib.sha256(p.read_bytes()).hexdigest()==BUNDLE_HASH
with tarfile.open(p) as t:t.extractall(b,filter='data')
c=json.loads((b/'NATIVE_CONTRACT.json').read_text())
(b/'SOURCE_PACKAGE.tar.gz').write_bytes(p.read_bytes())
access=Path('/content/.doastra_private/can_c2_jit_v2/access_only.json')
short=json.loads(access.read_text());assert set(short)=={'access_token','expires_at_epoch','scopes'} and short['expires_at_epoch']>c['hard_deadline_epoch']+120
with (b/'DISPATCH_RESERVED.json').open('x') as f:json.dump(dict(epoch=time.time(),contract_sha256=ANCHOR),f)
with (b/'supervisor.log').open('xb') as log:
 child=subprocess.Popen([sys.executable,'-B',str(b/'source/extensions/can_r2/jit_factorial_supervisor_v2.py'),str(b)],cwd=b,env=dict(os.environ,CAN_NATIVE_CONTRACT_SHA256=ANCHOR,PYTHONPATH=str(b/'source'),CAN_ACCESS_TOKEN_FILE=str(access)),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
ticks=int(Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(') ',1)[1].split()[19])
print(json.dumps(dict(status='CONSTRUCTION_SUPERVISOR_CREATED_NOT_COMPLETED',pid=child.pid,start_ticks=ticks)))
"""
    code=code.replace('REMOTE',repr(REMOTE)).replace('BUNDLE_HASH',repr(sha(archive))).replace('ANCHOR',repr(anchor));compile(code,'construction_dispatch','exec')
    cell=REPORT/'DISPATCH_CELL.py';cell.open('x').write(code)
    write('DISPATCH_REQUESTED.json',dict(epoch=time.time(),endpoint=b['endpoint'],contract_sha256=anchor,bundle_sha256=sha(archive),no_replay=True))
    call('upload','-s',SESSION,archive.relative_to(ROOT).as_posix(),'/content/can_c2_jit_v2_source.tar.gz')
    call('exec','-s',SESSION,'-f',cell.relative_to(ROOT).as_posix())
    write('DISPATCHED.json',dict(epoch=time.time(),endpoint=b['endpoint']))
    # The same pipeline continues through passive metadata/raw capture and
    # early release readiness; it does not stop at "supervisor created".
    subprocess.run(['wsl.exe','-d','Ubuntu-24.04','--cd',WSL,'--exec','.runtime/colab_cli_20261020/venv/bin/python','-B','extensions/can_r2/jit_factorial_closeout_v2.py'],cwd=ROOT,check=True)


def stop():
    write('STOP_REQUESTED.json',dict(epoch=time.time(),scope=SESSION))
    if (REPORT/'DISPATCH_REQUESTED.json').exists():
        p=REPORT/'STOP_CELL.py';p.open('x').write('from pathlib import Path\nPath('+repr(REMOTE+'/STOP')+").write_text('User STOP\\n')\n")
        call('exec','-s',SESSION,'-f',p.relative_to(ROOT).as_posix())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['freeze','launch','wait-dispatch','stop']);a=p.parse_args()
    try:dict(freeze=freeze,launch=launch,**{'wait-dispatch':wait_dispatch},stop=stop)[a.operation]()
    except BaseException as exc:
        if a.operation=='wait-dispatch':
            write('LOCAL_FAILURE.json',dict(epoch=time.time(),error=str(exc),no_replay=True,dispatch_attempted=(REPORT/'DISPATCH_REQUESTED.json').exists()))
            if not (REPORT/'DISPATCH_REQUESTED.json').exists() and not (REPORT/'RELEASE_READY.json').exists():write('RELEASE_READY.json',dict(status='LOCAL_FAILURE_BEFORE_ANY_NATIVE_DISPATCH',epoch=time.time(),no_native_dispatch=True))
        raise
