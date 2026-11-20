"""Use the existing owned CLI for one source-bound C1 prerequisite package."""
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

V2='--repair-v2' in sys.argv
if V2:sys.argv.remove('--repair-v2')
VERSION='v2' if V2 else 'v1'
CLI_FLAG='--c1-prerequisite-c-'+VERSION
ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/('reports/branch3_can_r2_20261020/c1_prerequisite_c_'+VERSION)
SESSION='doastra-can-c1-prerequisite-c-'+VERSION+'-20261021'
WSL_ROOT='/mnt/c/Users/28389/Desktop/doastraforgpt'
REMOTE='/content/doastra_can_c1_prerequisite_c_'+VERSION
CLI=['wsl.exe','-d','Ubuntu-24.04','--cd',WSL_ROOT,'--exec','.runtime/colab_cli_20261020/venv/bin/python','-B','extensions/can_r2/scripts/cli.py',CLI_FLAG]


def write(path,value):
    with path.open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.write('\n')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def preparation_path():
    from extensions.can_r2.cost_admission import preparation_contract_path
    return preparation_contract_path(REPORT) if V2 else REPORT/'CPU_PREPARATION_CONTRACT.json'


def call(*args):
    p=subprocess.run(CLI+list(args),cwd=ROOT)
    if p.returncode:raise RuntimeError('Owned CLI failed; inspect immutable invocation records before any replay')


def freeze():
    authority=json.loads((REPORT/'RESOURCE_AUTHORIZATION.json').read_text())
    required='USER_AUTHORIZED_C1_PREREQUISITE_EXTENSION_ONE_CPU_3500S_CUMULATIVE025CU' if V2 else 'USER_AUTHORIZED_C1_PREREQUISITE_ONE_CPU_3600S_025CU'
    if authority['status']!=required or authority['owner_chat']!='01a15680-b37d-7193-9190-f5410765f9a7':raise ValueError('Explicit finite native resource decision missing')
    c=json.loads((REPORT/'CONTRACT_CANDIDATE_R3.json').read_text())
    for rel,h in c['source_files'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Candidate source drift: '+rel)
    c.update(status='FROZEN_C1_PREREQUISITE_C',owner_chat=c['owner'],resource_authorization_sha256=sha(REPORT/'RESOURCE_AUTHORIZATION.json'))
    local=list(c['source_files'])+['extensions/can_r2/scripts/cli.py','extensions/can_r2/prerequisite_control.py','extensions/can_r2/prerequisite_deadline.py','extensions/can_r2/owned_transport.py']
    c['local_sources']={rel:sha(ROOT/rel) for rel in local}
    write(REPORT/'CPU_PREPARATION_CONTRACT.json',c)
    print('Frozen '+VERSION+' oneCPU/14controls/350physics contract; no allocation performed')


def launch():
    c=json.loads(preparation_path().read_text())
    for rel,h in c['local_sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Frozen source drift')
    if (REPORT/'CPU_BINDING.json').exists():raise ValueError('Already allocated; never allocate/replay through Launch')
    call('new','-s',SESSION)
    launcher=REPORT/'START_DEADLINE.py'
    deadline_args=['extensions/can_r2/prerequisite_deadline.py']+(['--repair-v2'] if V2 else [])
    code="import subprocess,sys\nf=open("+repr('.runtime/can_c1_prerequisite_'+VERSION+'_deadline.log')+",'xb')\np=subprocess.Popen([sys.executable,'-B']+"+repr(deadline_args)+",stdout=f,stderr=subprocess.STDOUT,start_new_session=True)\nprint(p.pid)\n"
    launcher.write_text(code,encoding='utf8')
    subprocess.run(['wsl.exe','-d','Ubuntu-24.04','--cd',WSL_ROOT,'--exec','.runtime/colab_cli_20261020/venv/bin/python',str(launcher.relative_to(ROOT)).replace('\\','/')],cwd=ROOT,check=True)
    command="$Host.UI.RawUI.WindowTitle='Can C1 prerequisite "+VERSION+" Drive authorization'; Set-Location -LiteralPath '"+str(ROOT).replace("'","''")+"'; & wsl.exe -d Ubuntu-24.04 --cd "+WSL_ROOT+" --exec .runtime/colab_cli_20261020/venv/bin/python -u -B extensions/can_r2/scripts/cli.py "+CLI_FLAG+" --drive-consent-live drivemount -s "+SESSION+"; if($LASTEXITCODE -eq 0){Write-Host '[Can C1 prerequisite] Drive command succeeded; continuation is automatic.'}"
    powershell=Path(os.environ['WINDIR'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
    auth=subprocess.Popen([str(powershell),'-NoExit','-Command',command],cwd=ROOT,creationflags=subprocess.CREATE_NEW_CONSOLE)
    write(REPORT/'AUTH_TERMINAL.json',dict(pid=auth.pid,epoch=time.time(),title='Can C1 prerequisite Drive authorization'))
    log_path='.runtime/can_c1_prerequisite_'+VERSION+'_pipeline.log'
    with (ROOT/log_path).open('xb') as log:
        pipeline=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve())]+(['--repair-v2'] if V2 else [])+['wait-dispatch'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    write(REPORT/'LOCAL_PIPELINE_OWNER.json',dict(pid=pipeline.pid,epoch=time.time(),log=log_path))
    print('Owned CPU/release control ready. Finish the named Drive CLI consent; a single local controller will verify write/readback and dispatch automatically.')


def bundle_and_dispatch():
    b=json.loads((REPORT/'CPU_BINDING.json').read_text());c=json.loads(preparation_path().read_text())
    if (REPORT/'STOP_REQUESTED.json').exists():raise ValueError('User STOP has priority; no dispatch')
    if (REPORT/'DISPATCH_REQUESTED.json').exists():raise ValueError('Prior dispatch exists; reconcile exact owner, no replay')
    resources=c['resources_proposal']
    if time.time()+c['native_wall_seconds']>b['allocation_epoch']+resources['stop_new_native_after_allocation']:raise ValueError('Cannot fit native work and closeout')
    for rel,h in c['local_sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Frozen source drift')
    c.update(allocation_epoch=b['allocation_epoch'],endpoint=b['endpoint'],restore_deadline_epoch=b['allocation_epoch']+1200,
             stop_new_native_epoch=b['allocation_epoch']+resources['stop_new_native_after_allocation'],sync_deadline_epoch=b['allocation_epoch']+resources['sync_end_after_allocation'],release_trigger_epoch=b['allocation_epoch']+resources['release_trigger_after_allocation'],hard_deadline_epoch=b['allocation_epoch']+resources['hard_release_after_allocation'])
    raw=(json.dumps(c,indent=2)+'\n').encode();anchor=hashlib.sha256(raw).hexdigest()
    (REPORT/'NATIVE_CONTRACT.json').open('xb').write(raw)
    archive=ROOT/('.runtime/can_c1_prerequisite_'+VERSION+'_source.tar.gz')
    with tarfile.open(archive,'x:gz') as t:
        for rel,h in c['source_files'].items():t.add(ROOT/rel,arcname='source/'+rel)
        for name,data in [('NATIVE_CONTRACT.json',raw)]:
            info=tarfile.TarInfo(name);info.size=len(data);t.addfile(info,io.BytesIO(data))
    code="""from pathlib import Path
import hashlib,json,os,subprocess,sys,tarfile,time
b=Path(REMOTE);b.mkdir()
p=Path('/content/can_c1_prerequisite_source.tar.gz')
assert hashlib.sha256(p.read_bytes()).hexdigest()==BUNDLE_HASH
with tarfile.open(p) as t:t.extractall(b,filter='data')
assert os.path.ismount('/content/drive') and Path('/content/drive/MyDrive').is_dir()
d=Path(DRIVE_ROOT);d.mkdir(parents=True,exist_ok=True)
probe=d/'MOUNT_PROBE.txt';data=b'Can native prerequisite C current-VM write/readback\\n'
with probe.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
assert probe.read_bytes()==data
with (b/'MOUNT_PROBE.json').open('x') as f:json.dump(dict(path=str(probe),sha256=hashlib.sha256(data).hexdigest(),epoch=time.time()),f)
with (b/'DISPATCH_RESERVED.json').open('x') as f:json.dump(dict(epoch=time.time(),contract_sha256=ANCHOR),f)
env=dict(os.environ,CAN_NATIVE_CONTRACT_SHA256=ANCHOR,PYTHONPATH=str(b/'source'))
with (b/'supervisor.log').open('xb') as log:
    child=subprocess.Popen([sys.executable,'-B',str(b/'source/extensions/can_r2/prerequisite_supervisor.py'),str(b)],env=env,cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
ticks=int(Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(') ',1)[1].split()[19])
print(json.dumps(dict(status='SUPERVISOR_CREATED_NOT_COMPLETED',pid=child.pid,start_ticks=ticks)))
"""
    code=code.replace('REMOTE',repr(REMOTE)).replace('BUNDLE_HASH',repr(sha(archive))).replace('DRIVE_ROOT',repr(c['drive_run_root'])).replace('ANCHOR',repr(anchor))
    cell=REPORT/'DISPATCH_CELL.py';cell.open('x',encoding='utf8').write(code)
    write(REPORT/'DISPATCH_REQUESTED.json',dict(epoch=time.time(),contract_sha256=anchor,bundle_sha256=sha(archive),endpoint=b['endpoint'],status='BEFORE_UPLOAD_AND_DISPATCH_NO_REPLAY'))
    call('upload','-s',SESSION,str(archive.relative_to(ROOT)).replace('\\','/'),'/content/can_c1_prerequisite_source.tar.gz')
    call('exec','-s',SESSION,'-f',str(cell.relative_to(ROOT)).replace('\\','/'))


def wait_and_dispatch():
    b=json.loads((REPORT/'CPU_BINDING.json').read_text());deadline=b['allocation_epoch']+660
    while time.time()<deadline:
        if (REPORT/'STOP_REQUESTED.json').exists():raise RuntimeError('User STOP before dispatch')
        for invocation in REPORT.glob('CLI_INVOCATION_*'):
            request=invocation/'REQUEST.json';exit_file=invocation/'EXIT.json'
            if not request.exists() or not exit_file.exists():continue
            try:
                args=json.loads(request.read_text())['args'];result=json.loads(exit_file.read_text())
            except (json.JSONDecodeError,KeyError):continue
            if args[:1]!=['drivemount']:continue
            if result['status']!='EXIT_NORMAL':raise RuntimeError('Actual Drive authorization/mount failed; preserve exact invocation, no native dispatch')
            bundle_and_dispatch()
            write(REPORT/'LOCAL_PIPELINE_DISPATCHED.json',dict(epoch=time.time(),endpoint=b['endpoint'],no_replay=True))
            return
        time.sleep(2)
    raise TimeoutError('Bounded Drive consent window ended; no native dispatch')


def main():
    p=argparse.ArgumentParser();p.add_argument('operation',choices=('freeze','launch','dispatch','wait-dispatch','status','stop'));a=p.parse_args()
    if a.operation=='freeze':freeze()
    elif a.operation=='launch':launch()
    elif a.operation=='dispatch':bundle_and_dispatch()
    elif a.operation=='wait-dispatch':wait_and_dispatch()
    elif a.operation=='status':
        from extensions.can_r2.prerequisite_status import snapshot
        print(json.dumps(snapshot(REPORT),indent=2))
    else:
        write(REPORT/'STOP_REQUESTED.json',dict(epoch=time.time(),scope=SESSION))
        cell=REPORT/'STOP_CELL.py';cell.write_text("from pathlib import Path\nPath("+repr(REMOTE+'/STOP')+").write_text('Human STOP request\\n')\n",encoding='utf8')
        call('exec','-s',SESSION,'-f',str(cell.relative_to(ROOT)).replace('\\','/'))


if __name__=='__main__':
    sys.path.insert(0,str(ROOT))
    try:main()
    except BaseException as exc:
        if sys.argv[1:2]==['wait-dispatch']:
            write(REPORT/'LOCAL_PIPELINE_FAILED.json',dict(epoch=time.time(),error_type=type(exc).__name__,error=str(exc),no_replay=True))
            if not (REPORT/'DISPATCH_REQUESTED.json').exists():
                if not (REPORT/'RELEASE_READY.json').exists():write(REPORT/'RELEASE_READY.json',dict(status='LOCAL_PRE_NATIVE_FAILURE_CLOSEOUT',epoch=time.time(),reason=str(exc),native_dispatch_unknown=False,synchronization='No native dispatch attempted'))
            else:
                write(REPORT/'LOCAL_RECONCILIATION_REQUIRED.json',dict(status='OBSERVATION_OR_DISPATCH_UNKNOWN_RECHECK_SAME_ENDPOINT',epoch=time.time(),reason=str(exc),no_replay=True,release='Retain the existing bounded controller; do not terminate a potentially live worker solely because local observation failed'))
        raise
