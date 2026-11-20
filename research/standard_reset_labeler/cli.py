"""Finite prospective science entry; inherits engineering cost without replay."""
import argparse
import json
import subprocess
import sys
import time
from .config import ROOT,PLAN,RUN,REPORT
from research.matched_labeler.budget import read
from research.bounded_evidence_io import write_json as write
from .config import prepare,load_contract


def status():
    result=dict(run=str(RUN),status='NOT_STARTED',scientific_prefixes=0)
    for name in ('BUDGET.json','ERROR.json','RAW_RESULT.json'):
        if (RUN/name).exists():result[name]=read(RUN/name)
    if (REPORT/'FINAL_AUDIT.json').exists():
        result['status']=read(REPORT/'FINAL_AUDIT.json')['status']
    elif 'ERROR.json' in result:result['status']='INCOMPLETE_NO_REPLAY'
    elif 'BUDGET.json' in result:result['status']=result['BUDGET.json']['status']
    return result


def launch():
    c=load_contract()
    from .worker import authority
    authority(c)
    if (ROOT/'STOP').exists() or RUN.exists():raise RuntimeError('STOP or existing run; no replay')
    folder=ROOT/'.runtime/standard_reset_labeler_20261020_v2a'
    request=folder/'REQUEST.json'
    write(request,dict(module='research.standard_reset_labeler.cli',args=['supervise'],log=str(folder/'supervisor.log'),contract_digest=c['digest']))
    answer=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,timeout=30)
    if answer.returncode:raise RuntimeError('Dispatch failed/uncertain; retain request and inspect without resending:'+answer.stderr)
    write(folder/'DISPATCH.json',dict(reply=answer.stdout,status='DISPATCHED_NOT_COMPLETION',contract_digest=c['digest']))
    return dict(status='DISPATCHED_NOT_COMPLETION',reply=answer.stdout)


def supervise():
    import psutil
    c=load_contract()
    from .worker import authority
    authority(c)
    folder=ROOT/'.runtime/standard_reset_labeler_20261020_v2a'
    started=time.monotonic()
    with (folder/'native.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-u','-B','-m','research.standard_reset_labeler.cli','worker'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        try:created=psutil.Process(child.pid).create_time()
        except psutil.NoSuchProcess:created=None
        expired=False
        try:exitcode=child.wait(timeout=max(.001,min(1855,2220-c['inherited_preparation_s']-(time.time()-c['v2_preparation_start_unix']))-(time.monotonic()-started)))
        except subprocess.TimeoutExpired:
            expired=True;child.kill();exitcode=child.wait()
    receipt=dict(status='NATIVE_EXIT' if not expired else 'INCOMPLETE_HARD_WALL_CAP',pid=child.pid,created=created,
                 expired=expired,exit_code=exitcode,wall_s=time.monotonic()-started,contract_digest=c['digest'])
    write(folder/'SUPERVISION.json',receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','launch','supervise','worker','status','monitor','stop','verify'])
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare':
        c=prepare();result=dict(status='PREPARED_NO_NATIVE',digest=c['digest'])
    elif args.action=='launch':result=launch()
    elif args.action=='supervise':result=supervise()
    elif args.action=='worker':
        from .worker import execute
        execute();result=dict(status='SCIENCE_CAPTURE_COMPLETE_PENDING_CPU_AUDIT')
    elif args.action=='verify':
        from .verify import verify
        result=verify()
    elif args.action=='stop':
        import psutil
        owner=read(RUN/'owner.json')
        if abs(psutil.Process(owner['pid']).create_time()-owner['created'])>.01:raise RuntimeError('No exact live owner')
        write(RUN/'STOP',dict(scope='MATCHED_LABELER_SCIENCE_ONLY',request='close_at_next_counted_call_without_replay'))
        result=dict(status='STOP_REQUESTED')
    elif args.action=='monitor':
        import msvcrt
        while True:
            print(json.dumps(status(),ensure_ascii=False),flush=True)
            if args.once:return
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
