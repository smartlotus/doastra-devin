"""Fixed single-verb ABI; no --run, help probe or variable run arguments."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import psutil

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/20261020_p3a_minimal_json_producer_v1'
MODULE='research.p3a_minimal_json_producer_v1.cli'


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())


def verbs():
    table={}
    for case,suffix in [('normal',''),('paused','_paused'),('unknown','_unknown'),('native','_native')]:
        for mode in ('launch','supervise','worker'):table[mode+suffix]=(mode,case,False)
    for case,suffix in [('normal',''),('paused','_paused'),('unknown','_unknown'),('native','_native')]:
        table['resume'+suffix]=('launch',case,True)
        table['supervise_resume'+suffix]=('supervise',case,True)
        table['worker_resume'+suffix]=('worker',case,True)
    return table


def admit(case,resume=False):
    from .runtime import load
    run,c=load(case);p=run/'BUDGET.json';s=json.loads(p.read_text(encoding='utf-8-sig')) if p.exists() else None
    if (ROOT/'STOP').exists():raise RuntimeError('User STOP')
    if resume:
        if not s or s['status']!='PAUSED' or s['pending']:raise RuntimeError('Only clean PAUSED; UNKNOWN never resumes')
    elif s is not None:raise RuntimeError('Duplicate/terminal run')
    return run,c,s


def launch(case,resume=False):
    run,c,s=admit(case,resume);session=s['sessions']+1 if resume else 1;host=OUT/'host'/case/str(session)
    verb=('supervise_resume' if resume else 'supervise')+('' if case=='normal' else '_'+case)
    write(host/'REQUEST.json',dict(module=MODULE,args=[verb],log=str(host/'supervisor.log'),contract_digest=c['digest']))
    result=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/fte_detach.ps1'),'-Request',str(host/'REQUEST.json')],cwd=ROOT,capture_output=True,text=True,timeout=30)
    write(host/'DISPATCH.json',dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,contract_digest=c['digest']))
    if result.returncode:raise RuntimeError('Dispatch rejected or UNKNOWN')
    return dict(status='DISPATCHED_NOT_ACCEPTED',case=case,session=session)


def supervise(case,resume=False):
    from .runtime import case_path,load
    run=case_path(case);budget=run/'BUDGET.json';s=json.loads(budget.read_text(encoding='utf-8-sig')) if budget.exists() else None
    session=s['sessions']+1 if resume and s else 1;host=OUT/'host'/case/str(session)
    # Required process identity is a file, not stdout/help/launcher code.
    write(host/'SUPERVISOR.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),case=case,resume=resume,entry_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest()))
    run,c=load(case);verb=('worker_resume' if resume else 'worker')+('' if case=='normal' else '_'+case)
    began=time.monotonic()
    with (host/'worker.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-u','-B','-m',MODULE,verb],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        identity=dict(pid=child.pid,created=psutil.Process(child.pid).create_time(),case=case,contract_digest=c['digest']);write(host/'CHILD.json',identity)
        try:code=child.wait(timeout=600)
        except subprocess.TimeoutExpired:child.kill();code=child.wait()
    write(host/'SUPERVISION.json',dict(**identity,exit_code=code,elapsed_s=time.monotonic()-began));return code


def main():
    if len(sys.argv)!=2:raise SystemExit('Exactly one predeclared verb; no named path options')
    verb=sys.argv[1]
    if verb in ('status','monitor'):
        import msvcrt
        while True:
            p=OUT/'FINAL_RESULT.json';s=OUT/'STATE.json'
            value=json.loads(p.read_text(encoding='utf-8-sig')) if p.exists() else json.loads(s.read_text(encoding='utf-8-sig')) if s.exists() else dict(status='PREPARED_NO_EXECUTION')
            if verb=='monitor':print('\x1b[2J\x1b[H',end='')
            print(json.dumps(dict(observed=time.time(),state=value),indent=2),flush=True)
            if verb=='status':return
            end=time.monotonic()+2
            while time.monotonic()<end:
                if msvcrt.kbhit():
                    key=msvcrt.getwch()
                    if key in ('\x00','\xe0'):msvcrt.getwch()
                    elif key in ('q','Q','\x1b'):return
                time.sleep(.1)
        return
    if verb in ('pause','pause_native'):
        from .runtime import case_path
        case='native' if verb=='pause_native' else 'normal'
        write(case_path(case)/'STOP',dict(scope=case,requested=True));return
    if verb not in verbs():raise SystemExit('Unknown verb')
    mode,case,resume=verbs()[verb]
    if mode=='launch':print(json.dumps(launch(case,resume)))
    elif mode=='supervise':raise SystemExit(supervise(case,resume))
    else:
        from .runtime import worker
        print(json.dumps(dict(status=worker(case,resume))))


if __name__=='__main__':main()
