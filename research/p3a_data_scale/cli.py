"""Manual controls and detached worker host; monitoring never controls runs."""
import argparse
import json
import subprocess
import sys
import time
from .config import ROOT,RUN,REPORT,prepare,load_contract
from research.matched_labeler.budget import read
from research.bounded_evidence_io import write_json as write

HOST=ROOT/'.runtime/p3a_data_scale_20261020_v2'


def status():
    result=dict(run=str(RUN),status='NOT_STARTED')
    if (RUN/'BUDGET.json').exists():
        b=read(RUN/'BUDGET.json');result.update(status=b['status'],phase=b['phase'],spent_s=b['spent_s'],cursor=b['cursor'],
            models_complete=len(b['completed_models']),evaluation_done=len(b['evaluation_completed']),
            collection_done=len(b.get('collection_rows',[])),error=b.get('error'),pending=b['pending'],sessions=b['sessions'])
    for name in ('owner.json','heartbeat.json','RESULT.json','ERROR.json','collection/STATUS.json'):
        if (RUN/name).exists():result[name]=read(RUN/name)
    observed=RUN/'BUDGET.json'
    if observed.exists():result['budget_age_s']=max(0,time.time()-observed.stat().st_mtime)
    import shutil
    import psutil
    result['disk_free_bytes']=shutil.disk_usage(ROOT).free
    result['available_RAM_bytes']=psutil.virtual_memory().available
    result['live_GPU_telemetry']='UNKNOWN; startup receipts are not realtime telemetry'
    return result


def launch(resume=False):
    import psutil
    c=load_contract()
    if (ROOT/'STOP').exists():raise RuntimeError('Project STOP active')
    if RUN.exists()!=resume:raise RuntimeError('Namednew/resume mismatch')
    session=1
    if resume:
        b=read(RUN/'BUDGET.json')
        if b['status']!='PAUSED' or b['pending']:raise RuntimeError('Only clean PAUSED may resume')
        session=b['sessions']+1
        owner=RUN/'owner.json'
        if owner.exists():
            token=read(owner)
            try:alive=abs(psutil.Process(token['pid']).create_time()-token['created'])<.01
            except psutil.NoSuchProcess:alive=False
            if alive:raise RuntimeError('Previous exact owner still alive')
            raise RuntimeError('Unclosed owner metadata needs explicit failure disposition; no silent removal')
    if session>c['max_worker_sessions']:raise RuntimeError('Four finiteworker sessions exhausted')
    folder=HOST/str(session);request=folder/'REQUEST.json'
    write(request,dict(module='research.p3a_data_scale.cli',args=['supervise']+(['--resume'] if resume else []),
        log=str(folder/'supervisor.log'),contract_digest=c['digest']))
    answer=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,timeout=30)
    if answer.returncode:raise RuntimeError('Dispatch failed/unknown; inspect original request without retry:'+answer.stderr)
    write(folder/'DISPATCH.json',dict(reply=answer.stdout,status='DISPATCHED_NOT_COMPLETION',contract_digest=c['digest']))
    return dict(status='DISPATCHED_NOT_COMPLETION',reply=answer.stdout)


def supervise(resume=False):
    import psutil
    c=load_contract();session=read(RUN/'BUDGET.json')['sessions']+1 if resume else 1
    folder=HOST/str(session);started=time.monotonic()
    with (folder/'native.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-u','-B','-m','research.p3a_data_scale.cli','worker']+(['--resume'] if resume else []),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        try:created=psutil.Process(child.pid).create_time()
        except psutil.NoSuchProcess:created=None
        token=dict(pid=child.pid,created=created,run=str(RUN),contract_digest=c['digest'])
        write(folder/'CHILD.json',token)
        previous=sum(read(RUN/'BUDGET.json')['spent_s'].values()) if resume else c['inherited_preparation_s']+time.time()-c['start_wall']
        expired=False
        try:code=child.wait(timeout=max(.001,c['total_s']-previous))
        except subprocess.TimeoutExpired:
            expired=True;child.kill();code=child.wait()
    result=dict(status='NATIVE_EXIT' if not expired else 'INCOMPLETE_HARD_TOTAL_CAP',owner=token,exit_code=code,expired=expired,wall_s=time.monotonic()-started,contract_digest=c['digest'])
    write(folder/'SUPERVISION.json',result);return result


def stop():
    import psutil
    token=read(RUN/'owner.json')
    if abs(psutil.Process(token['pid']).create_time()-token['created'])>.01:raise RuntimeError('No exact live owner')
    write(RUN/'STOP',dict(scope=str(RUN),request='pause_at_completed_attempt_or_optimizer_or_evaluation_boundary'))
    return dict(status='PAUSE_REQUESTED_NOT_YET_PAUSED')


def monitor(once=False):
    import msvcrt
    while True:
        print(json.dumps(status(),ensure_ascii=False),flush=True)
        if once:return
        end=time.monotonic()+2
        while time.monotonic()<end:
            if msvcrt.kbhit():
                key=msvcrt.getwch()
                if key in ('\x00','\xe0'):msvcrt.getwch()
                elif key in ('q','Q','\x1b'):return
            time.sleep(.05)


def verify():
    import hashlib
    import psutil
    c=load_contract();result=read(RUN/'RESULT.json');b=read(RUN/'BUDGET.json');cleanup=read(RUN/'FINAL_CLEANUP.json')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if (RUN/'owner.json').exists():raise RuntimeError('Worker owner not closed')
    if result['contract_digest']!=c['digest'] or result['budget_sha256']!=sha(RUN/'BUDGET.json') or result['cleanup_sha256']!=sha(RUN/'FINAL_CLEANUP.json'):raise ValueError('Final result/budget/cleanup binding differs')
    supervision=read(HOST/str(b['sessions'])/'SUPERVISION.json')
    token=supervision['owner']
    try:alive=abs(psutil.Process(token['pid']).create_time()-token['created'])<.01
    except psutil.NoSuchProcess:alive=False
    if alive or supervision['expired'] or supervision['exit_code']!=0 or cleanup['status']!='SUCCESS':raise ValueError('Actual process termination/cleanup not verified')
    if b['pending'] or any(value>c['stage_caps_s'][phase] for phase,value in b['spent_s'].items()) or sum(b['spent_s'].values())>c['total_s']:raise ValueError('Final budget/pending invalid')
    report=dict(status='PASS_FINAL_IDENTITY_AND_COST_BINDING',scientific_reading=result['scientific_reading'],contract_digest=c['digest'],result_sha256=sha(RUN/'RESULT.json'),
        source_files=len(c['source_sha256']),spent_s=b['spent_s'],supervision=supervision,long_term_goal_achieved=False)
    write(REPORT/'FINAL_EXECUTION_AUDIT.json',report);return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','resume','supervise','worker','status','stop','monitor','verify'])
    parser.add_argument('--resume',action='store_true');parser.add_argument('--once',action='store_true');a=parser.parse_args()
    if a.action=='prepare':result=dict(status='PREPARED_NOT_LAUNCHED',digest=prepare()['digest'])
    elif a.action in ('launch','resume'):result=launch(a.action=='resume')
    elif a.action=='supervise':result=supervise(a.resume)
    elif a.action=='worker':
        from .worker import execute
        execute(a.resume);result=status()
    elif a.action=='stop':result=stop()
    elif a.action=='verify':result=verify()
    elif a.action=='monitor':monitor(a.once);return
    else:result=status()
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
