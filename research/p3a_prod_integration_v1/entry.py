"""Only this public entry may dispatch the CPU integration fixture worker."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
import psutil
from .campaign import ROOT,OUT,load,run_case


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:json.dump(value,f);f.flush();os.fsync(f.fileno())


def launch(run,resume=False):
    run=Path(run).resolve();c=load(run);budget=run/'BUDGET.json'
    state=json.loads(budget.read_text()) if budget.exists() else None
    if (ROOT/'STOP').exists() or (state and not resume):raise RuntimeError('STOP/duplicate new run')
    if resume and (not state or state['status']!='PAUSED' or state['pending']):raise RuntimeError('Only exact clean PAUSED; UNKNOWN no replay')
    session=state['sessions']+1 if resume else 1;host=OUT/'host'/run.name/str(session)
    request=host/'REQUEST.json'
    save(request,dict(module='research.p3a_prod_integration_v1.entry',args=['supervise','--run',str(run)]+(['--resume'] if resume else []),log=str(host/'supervisor.log')))
    result=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],cwd=ROOT,capture_output=True,text=True,timeout=30)
    if result.returncode:raise RuntimeError('Dispatch UNKNOWN:'+result.stderr)
    save(host/'DISPATCH.json',dict(reply=result.stdout.strip(),contract_digest=c['digest'],real_native=0))
    return dict(status='DISPATCHED_NOT_COMPLETE',session=session)


def supervise(run,resume=False):
    run=Path(run).resolve();c=load(run);state=json.loads((run/'BUDGET.json').read_text()) if (run/'BUDGET.json').exists() else None
    session=state['sessions']+1 if resume else 1;host=OUT/'host'/run.name/str(session)
    with (host/'worker.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-u','-B','-m','research.p3a_prod_integration_v1.entry','worker','--run',str(run)]+(['--resume'] if resume else []),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        created=psutil.Process(child.pid).create_time();save(host/'CHILD.json',dict(pid=child.pid,created=created,run=str(run),contract_digest=c['digest'],real_native=0))
        started=time.monotonic()
        try:code=child.wait(timeout=360)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
    save(host/'SUPERVISION.json',dict(pid=child.pid,created=created,exit_code=code,elapsed_s=time.monotonic()-started,real_native=0));return code


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['start','resume','supervise','worker','status']);p.add_argument('--run',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.action in ('start','resume'):result=launch(a.run,a.action=='resume')
    elif a.action=='supervise':raise SystemExit(supervise(a.run,a.resume))
    elif a.action=='worker':result=dict(status=run_case(a.run,a.resume))
    else:
        load(a.run);path=Path(a.run)/'BUDGET.json';result=json.loads(path.read_text()) if path.exists() else dict(status='PREPARED')
    print(json.dumps(result))


if __name__=='__main__':main()
