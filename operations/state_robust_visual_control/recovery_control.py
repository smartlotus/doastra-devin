"""Named, detached controls; observer remains read-only and independent."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.state_robust_visual_control_20261018 import recovery_runtime as rt

PYTHON=Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/python.exe')
PWSH=Path('C:/Users/28389/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/powershell/pwsh.exe')
MODULE='research.state_robust_visual_control_20261018.recovery_train'
CONTROL=ROOT/'.runtime/state_robust_p2_recovery_v3'


def owner_alive():
    import psutil
    path=rt.RUN/'owner.json'
    if not path.exists():return False
    o=rt.read(path)
    try:return abs(psutil.Process(o['pid']).create_time()-o['created'])<.01
    except psutil.NoSuchProcess:return False


def status():
    b=rt.read(rt.RUN/'BUDGET.json') if (rt.RUN/'BUDGET.json').exists() else {'status':'NOT_PREPARED'}
    h=rt.read(rt.RUN/'heartbeat.json') if (rt.RUN/'heartbeat.json').exists() else None
    print(json.dumps(dict(run=str(rt.RUN),live=owner_alive(),state=b,heartbeat=h),indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','launch','resume','pause','status','monitor','child']);p.add_argument('--request');a=p.parse_args()
    if a.action=='child':
        req=rt.read(a.request)
        with Path(req['log']).open('x',encoding='utf8') as f:
            result=subprocess.run(req['argv'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        rt.atomic(req['exit_receipt'],dict(exit_code=result.returncode,ended_unix=time.time()))
        raise SystemExit(result.returncode)
    if a.action=='prepare':
        c=rt.load_contract();b=rt.Budget(c)
        if b.path.exists():raise FileExistsError('Recovery lineage already prepared')
        if owner_alive():raise RuntimeError('Existing live owner')
        q=rt.read(rt.REPORT/'P2_RECOVERY_REAL_QUALIFICATION.json')
        if q['status']!='PASS_REAL_CUDA_RESTORE_AND_SERVING':raise ValueError('Real qualification required')
        b.storage();b.persist();print(json.dumps(dict(status='PREPARED',digest=c['digest'])));return
    if a.action=='status':status();return
    if a.action=='monitor':
        import msvcrt
        while True:
            status()
            for _ in range(100):
                if msvcrt.kbhit():
                    k=msvcrt.getwch()
                    if k in ('\x00','\xe0'):
                        if msvcrt.kbhit():msvcrt.getwch()
                    elif k.lower()=='q':return
                time.sleep(.1)
    if a.action=='pause':
        if not owner_alive():raise RuntimeError('No live worker to pause; do not mutate terminal run')
        if not (rt.RUN/'STOP').exists():rt.atomic(rt.RUN/'STOP',dict(requested_unix=time.time(),reason='Explicit task pause'))
        print('Pause requested; worker saves at a complete optimizer boundary.');return
    c=rt.load_contract();b=rt.Budget(c)
    expected='PREPARED' if a.action=='launch' else 'PAUSED'
    if b.s['status']!=expected or b.s['pending'] or b.s['session_open'] or owner_alive():
        raise ValueError('Exact clean prepared/paused state required; no duplicate or UNKNOWN replay')
    CONTROL.mkdir(exist_ok=True,parents=True)
    nonce=a.action+'_'+hashlib.sha256(b.path.read_bytes()).hexdigest()[:16]
    request=CONTROL/(nonce+'.json')
    if request.exists():raise FileExistsError('Already dispatched this budget identity; inspect, do not repeat')
    argv=[str(PWSH),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/run.ps1'),
          'fte-module',MODULE,'run' if a.action=='launch' else 'resume']
    req=dict(argv=argv,log=str(CONTROL/(nonce+'.log')),exit_receipt=str(CONTROL/(nonce+'_EXIT.json')))
    rt.atomic(request,req)
    child=[str(PYTHON),'-u','-B',str(Path(__file__).resolve()),'child','--request',str(request)]
    cim=CONTROL/(nonce+'_CIM.json');rt.atomic(cim,dict(command_line=subprocess.list2cmdline(child),project_root=str(ROOT)))
    result=subprocess.run([str(PWSH),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'tools/research_wait/detach.ps1'),'-Request',str(cim)],capture_output=True,text=True,check=True)
    pid=int(result.stdout.strip().splitlines()[-1]);import psutil
    record=dict(wrapper_pid=pid,created=psutil.Process(pid).create_time(),request=str(request),log=req['log'])
    rt.atomic(CONTROL/(nonce+'_DISPATCH.json'),record);print(json.dumps(record))


if __name__=='__main__':main()
