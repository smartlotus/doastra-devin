import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from .common import ROOT,PLAN,RUN,REPORT,read,write,load_contract,authorization

def status():
    state=dict(run=str(RUN),status='NOT_STARTED',native_result='NOT_MEASURED')
    for name in ['STATUS.json','BUDGET.json','RESULT.json']:
        if (RUN/name).is_file():state[name]=read(RUN/name)
    if (RUN/'DEADLINE.json').is_file():state['status']='DEADLINE_INCOMPLETE_NO_REPLAY'
    elif 'RESULT.json' in state:state['status']=state['RESULT.json']['status']
    elif 'STATUS.json' in state:state['status']=state['STATUS.json']['status']
    if (RUN/'owner.json').exists():
        import psutil
        o=read(RUN/'owner.json')
        try:state['owner_alive']=abs(psutil.Process(o['pid']).create_time()-o['created'])<.01
        except psutil.NoSuchProcess:state['owner_alive']=False
        state['owner']=o
    return state

def launch():
    c=load_contract();authorization(c)
    if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise RuntimeError('STOP present')
    if any((RUN/n).exists() for n in ['owner.json','BUDGET.json','Q1_RAW_MANIFEST.json','RESULT.json']):raise RuntimeError('Run already attempted/owned; no replay')
    request=ROOT/'.runtime/q1_sync_diagnostic_20261019_v1/REQUEST.json'
    # Exclusive request survives an uncertain WMI reply. Never resend it automatically.
    write(request,dict(module='research.q1_sync.cli',args=['supervise'],log=str(request.parent/'supervisor.log'),contract_digest=c['digest']))
    r=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,timeout=30)
    if r.returncode:raise RuntimeError('Dispatch failed or uncertain; retain request and inspect: '+r.stderr)
    write(request.parent/'DISPATCH.json',dict(status='DISPATCHED_NOT_COMPLETION',reply=r.stdout,contract_digest=c['digest']))
    return dict(status='DISPATCHED_NOT_COMPLETION',reply=r.stdout,run=str(RUN))

def supervise():
    c=load_contract();authorization(c)
    folder=ROOT/'.runtime/q1_sync_diagnostic_20261019_v1';folder.mkdir(parents=True,exist_ok=True)
    with (folder/'native.log').open('xb') as log:
        started=time.monotonic();child=subprocess.Popen([sys.executable,'-u','-B','-m','research.q1_sync.cli','worker'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        import psutil
        try:created=psutil.Process(child.pid).create_time()
        except psutil.NoSuchProcess:created=None  # Early exit is unqualified evidence, never a reason to respawn.
        expired=False
        try:code=child.wait(timeout=max(.001,180-(time.monotonic()-started)))
        except subprocess.TimeoutExpired:
            expired=True;child.kill();code=child.wait()  # Only the exact Popen child owned here.
    report=dict(status='NATIVE_EXIT' if not expired else 'INCOMPLETE_HARD_WALL_CAP',pid=child.pid,created=created,exit_code=code,
        expired=expired,contract_digest=c['digest'],wall_s=time.monotonic()-started,run=str(RUN),native_workers=1)
    write(folder/'SUPERVISION.json',report)
    return report

def close_incomplete():
    import psutil
    o=read(RUN/'owner.json')
    if o['run']!=str(RUN) or o['contract_digest']!=load_contract()['digest']:raise RuntimeError('Different owner scope')
    try:
        if abs(psutil.Process(o['pid']).create_time()-o['created'])<.01:raise RuntimeError('Owner still alive; no release')
    except psutil.NoSuchProcess:pass
    lock=ROOT/'.runtime/campaign.lock'
    if lock.exists() and read(lock)!=o:raise RuntimeError('Another lease owner; no mutation')
    write(RUN/'INCOMPLETE_OWNER_CLOSED.json',dict(status='CLOSED_INCOMPLETE_NO_REPLAY',owner=o,reason='Exact process creation identity confirmed ended'))
    if lock.exists():lock.unlink()
    (RUN/'owner.json').unlink()
    return dict(status='CLOSED_INCOMPLETE_NO_REPLAY')

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','launch','supervise','worker','status','monitor','stop','verify','close-incomplete']);p.add_argument('--once',action='store_true');args=p.parse_args()
    if args.action=='prepare':
        from .prepare import prepare
        c=prepare();result=dict(status=c['status'],digest=c['digest'],run_created=RUN.exists())
    elif args.action=='launch':result=launch()
    elif args.action=='supervise':result=supervise()
    elif args.action=='worker':
        from .worker import execute
        execute();result=dict(status='CAPTURE_COMPLETE_AWAITING_CPU_VERIFIER')
    elif args.action=='verify':
        from .verify import verify
        result=verify(RUN,load_contract())
    elif args.action=='stop':
        s=status()
        if s.get('owner_alive') is not True:raise RuntimeError('No verified live Q1 owner; no STOP written')
        write(RUN/'STOP',dict(scope='Q1_ONLY',request='stop_at_completed_checkpoint'))
        result=dict(status='STOP_REQUESTED_NOT_COMPLETION',resume='No replay/resume within one-constructor Q1 budget')
    elif args.action=='close-incomplete':result=close_incomplete()
    elif args.action=='monitor':
        while True:
            print(json.dumps(status(),ensure_ascii=False),flush=True)
            if args.once:break
            import msvcrt
            end=time.monotonic()+2
            while time.monotonic()<end:
                if msvcrt.kbhit():
                    key=msvcrt.getwch()
                    if key in ('\x00','\xe0'):msvcrt.getwch()
                    elif key in ('q','Q','\x1b'):return
                time.sleep(.05)
        return
    else:result=status()
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
