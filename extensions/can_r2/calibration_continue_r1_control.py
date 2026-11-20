"""Single same-VM continuation of proven unstarted control conditions only."""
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
PARENT=ROOT/'reports/branch3_can_r2_20261020/c1_prerequisite_c_v2'
REPORT=PARENT/'calibration_continuation_r1'
REMOTE='/content/doastra_can_c1_prerequisite_c_v2/calibration_continuation_r1'
SESSION='doastra-can-c1-prerequisite-c-v2-20261021'
WSL='/mnt/c/Users/28389/Desktop/doastraforgpt'
CLI=['wsl.exe','-d','Ubuntu-24.04','--cd',WSL,'--exec','.runtime/colab_cli_20261020/venv/bin/python','-B','extensions/can_r2/scripts/cli.py','--c1-prerequisite-c-v2']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name,value):
    with (REPORT/name).open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.write('\n')


def call(*args):
    subprocess.run(CLI+list(args),cwd=ROOT,check=True)


def admit():
    c=json.loads((REPORT/'CONTRACT.json').read_text());b=json.loads((PARENT/'CPU_BINDING.json').read_text())
    if b['endpoint']!=c['endpoint'] or b['session']!=SESSION:raise ValueError('Different endpoint')
    if (PARENT/'RELEASE_READY.json').exists() or (PARENT/'STOP_REQUESTED.json').exists():raise ValueError('Closeout/STOP has priority')
    if time.time()+c['native_wall_seconds']+60>c['stop_new_native_epoch']:raise ValueError('Remaining control unit and upload cannot fit original native window')
    for rel,h in c['source_files'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Continuation source drift')
    original=json.loads((PARENT/'CPU_PREPARATION_CONTRACT_COST_R1.json').read_text())
    for rel,h in original['local_sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Original VM control source drift')
    slot=ROOT/'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/observations/CLOUD_PUSH_20261021_RESOURCE_INDEX.json'
    owner=json.loads(slot.read_text())['resources']['heavy_render_slot']['current_or_immediate_owner']
    if 'Can' not in owner:raise ValueError('Public resource index does not currently reserve Can render slot')
    return c


def start():
    c=admit()
    write('REMOUNT_REQUESTED.json',dict(epoch=time.time(),endpoint=c['endpoint'],prior_worker_closed=True,no_new_vm=True))
    command="$Host.UI.RawUI.WindowTitle='Can same VM calibration Drive'; Set-Location -LiteralPath '"+str(ROOT).replace("'","''")+"'; & wsl.exe -d Ubuntu-24.04 --cd "+WSL+" --exec .runtime/colab_cli_20261020/venv/bin/python -u -B extensions/can_r2/scripts/cli.py --c1-prerequisite-c-v2 --drive-consent-live drivemount -s "+SESSION
    powershell=Path(os.environ['WINDIR'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
    auth=subprocess.Popen([str(powershell),'-NoExit','-Command',command],cwd=ROOT,creationflags=subprocess.CREATE_NEW_CONSOLE)
    with (ROOT/'.runtime/can_calibration_r1_pipeline.log').open('xb') as log:
        worker=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'wait-dispatch'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    write('LOCAL_OWNER.json',dict(pid=worker.pid,epoch=time.time(),auth_terminal_pid=auth.pid,scope='Wait for exact current remount; one dispatch; existing deadline owner unchanged'))
    print('SameVM remount/one continuation reserved; no new allocation')


def wait_dispatch():
    c=json.loads((REPORT/'CONTRACT.json').read_text());requested=json.loads((REPORT/'REMOUNT_REQUESTED.json').read_text())['epoch']
    end=min(requested+300,c['stop_new_native_epoch']-c['native_wall_seconds']-60)
    while time.time()<end:
        for folder in PARENT.glob('CLI_INVOCATION_*'):
            req=folder/'REQUEST.json';out=folder/'EXIT.json'
            if not req.exists() or not out.exists():continue
            q=json.loads(req.read_text())
            if q['epoch']<requested or q['args'][:1]!=['drivemount']:continue
            if json.loads(out.read_text())['status']!='EXIT_NORMAL':raise ValueError('This exact sameVM remount failed; no native dispatch')
            dispatch();return
        time.sleep(2)
    raise TimeoutError('SameVM remount window ended; cannot fit original native cap')


def dispatch():
    c=admit();raw=(REPORT/'CONTRACT.json').read_bytes();anchor=hashlib.sha256(raw).hexdigest()
    archive=ROOT/'.runtime/can_calibration_continuation_r1_source.tar.gz'
    with tarfile.open(archive,'x:gz') as t:
        for rel in c['source_files']:t.add(ROOT/rel,arcname='source/'+rel)
        info=tarfile.TarInfo('NATIVE_CONTRACT.json');info.size=len(raw);t.addfile(info,io.BytesIO(raw))
    write('DISPATCH_REQUESTED.json',dict(epoch=time.time(),endpoint=c['endpoint'],contract_sha256=anchor,bundle_sha256=sha(archive),no_replay=True))
    code="""from pathlib import Path
import hashlib,json,os,subprocess,sys,tarfile,time
b=Path(REMOTE);b.mkdir()
p=Path('/content/can_calibration_continuation_r1_source.tar.gz')
assert hashlib.sha256(p.read_bytes()).hexdigest()==BUNDLE_HASH
with tarfile.open(p) as t:t.extractall(b,filter='data')
c=json.loads((b/'NATIVE_CONTRACT.json').read_text());parent=Path(c['parent_run_root'])
assert json.loads((parent/'OWNER_EXIT.json').read_text())==c['parent_owner_exit_expected']
for name in ['runtime','environment','inputs']:(b/name).symlink_to(parent/name,target_is_directory=True)
assert os.path.ismount('/content/drive')
d=Path(c['drive_run_root']);d.mkdir(parents=True,exist_ok=False)
data=b'Can same-VM control-only continuation write/readback\\n';probe=d/'MOUNT_PROBE.txt'
with probe.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
assert probe.read_bytes()==data
with (b/'MOUNT_PROBE.json').open('x') as f:json.dump(dict(path=str(probe),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),epoch=time.time()),f)
source_dir=d/'source';source_dir.mkdir();target=source_dir/(BUNDLE_HASH+'.tar.gz')
with target.open('xb') as f:f.write(p.read_bytes());f.flush();os.fsync(f.fileno())
assert target.stat().st_size==p.stat().st_size and hashlib.sha256(target.read_bytes()).hexdigest()==BUNDLE_HASH
with (b/'SOURCE_DRIVE_RECEIPT.json').open('x') as f:json.dump(dict(status='DRIVE_MOUNT_READBACK',path=str(target),bytes=target.stat().st_size,sha256=BUNDLE_HASH),f)
with (b/'DISPATCH_RESERVED.json').open('x') as f:json.dump(dict(epoch=time.time(),contract_sha256=ANCHOR),f)
env=dict(os.environ,CAN_NATIVE_CONTRACT_SHA256=ANCHOR,PYTHONPATH=str(b/'source'))
with (b/'supervisor.log').open('xb') as log:
 child=subprocess.Popen([sys.executable,'-B',str(b/'source/extensions/can_r2/calibration_supervisor_r1.py'),str(b)],cwd=b,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
ticks=int(Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(') ',1)[1].split()[19])
print(json.dumps(dict(status='CONTROL_CONTINUATION_SUPERVISOR_CREATED',pid=child.pid,start_ticks=ticks)))
"""
    code=code.replace('REMOTE',repr(REMOTE)).replace('BUNDLE_HASH',repr(sha(archive))).replace('ANCHOR',repr(anchor))
    compile(code,'control_continuation_dispatch','exec')
    cell=REPORT/'DISPATCH_CELL.py';cell.open('x').write(code)
    call('upload','-s',SESSION,str(archive.relative_to(ROOT)).replace('\\','/'),'/content/can_calibration_continuation_r1_source.tar.gz')
    call('exec','-s',SESSION,'-f',str(cell.relative_to(ROOT)).replace('\\','/'))
    write('DISPATCHED.json',dict(epoch=time.time(),endpoint=c['endpoint'],no_replay=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['start','wait-dispatch']);args=p.parse_args()
    try:start() if args.operation=='start' else wait_dispatch()
    except BaseException as exc:
        write('LOCAL_FAILURE.json',dict(epoch=time.time(),type=type(exc).__name__,error=str(exc),dispatch_attempted=(REPORT/'DISPATCH_REQUESTED.json').exists(),no_replay=True))
        raise
