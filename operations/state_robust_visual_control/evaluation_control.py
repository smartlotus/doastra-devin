"""Separate P2 evaluation controls. Refuse until all eight endpoints are sealed."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.state_robust_visual_control_20261018 import recovery_evaluation as ev
from research.state_robust_visual_control_20261018 import recovery_runtime as rt

PYTHON=Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/python.exe')
PWSH=Path('C:/Users/28389/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/powershell/pwsh.exe')
OUT=ROOT/'.runtime/state_robust_p2_evaluation_v3'
MODULE='research.state_robust_visual_control_20261018.recovery_evaluation'


def live():
    import psutil
    if not (rt.RUN/'owner.json').exists():return False
    owner=rt.read(rt.RUN/'owner.json')
    try:return abs(psutil.Process(owner['pid']).create_time()-owner['created'])<.01
    except psutil.NoSuchProcess:return False


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','recover-seal','launch','pause','resume','status','child']);p.add_argument('--request');a=p.parse_args()
    if a.action=='child':
        req=rt.read(a.request)
        with Path(req['log']).open('x',encoding='utf8') as f:
            result=subprocess.run(req['argv'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        rt.atomic(req['exit_receipt'],dict(exit_code=result.returncode,ended_unix=time.time()))
        if result.returncode==0:
            # subprocess.run has observed the real worker exit, including its
            # lock/GPU cleanup. Reuse this wrapper for one bounded CPU action.
            try:
                from research.state_robust_visual_control_20261018.evaluation_commit import completion
                from operations.artifact_lifecycle.closure_hook import after_evaluation
                after_evaluation(ROOT,rt.RUN,OUT,completion)
            except Exception as exc:
                # Maintenance must never change/replay the already-recorded
                # scientific exit. Its own hook records nonfatal failures.
                try:rt.atomic(OUT/'POST_CLOSURE_STORAGE.json',dict(status='DEFERRED_HOOK_IMPORT_OR_INVOCATION',error=repr(exc),research_exit_unchanged=True))
                except Exception:pass
        raise SystemExit(result.returncode)
    if a.action=='status':
        b=rt.read(rt.RUN/'BUDGET.json');acceptance='NOT_COMPLETE'
        if (rt.RUN/'RESULT.json').exists():
            from research.state_robust_visual_control_20261018.evaluation_commit import completion
            try:completion(rt.RUN);acceptance='VERIFIED_COMPLETE'
            except (OSError,ValueError,KeyError):acceptance='PARTIAL_OR_INVALID_COMPLETION'
        print(json.dumps(dict(live=live(),state=b,completion_acceptance=acceptance),indent=2));return
    if a.action=='recover-seal':
        if live():raise RuntimeError('Active owner; no seal recovery')
        print(ev.recover_seal(ROOT/'scripts/run.ps1',ev.PROTOCOL));return
    if a.action=='freeze':
        if live():raise RuntimeError('Active training owner; evaluation cannot be frozen or launched yet')
        print(json.dumps(ev.freeze(),indent=2));return
    if a.action=='pause':
        state=rt.read(rt.RUN/'BUDGET.json')
        if not live() or not state.get('evaluation_started'):raise RuntimeError('No live evaluation owner')
        if not (rt.RUN/'STOP').exists():rt.atomic(rt.RUN/'STOP',dict(reason='Evaluation pause',requested_unix=time.time()))
        print('Pause requested at completed evaluation-unit boundary');return
    proto,c=ev.protocol();state=rt.read(rt.RUN/'BUDGET.json')
    expected=('TRAINING_COMPLETE',) if a.action=='launch' else ('PAUSED','INCOMPLETE')
    if state['status'] not in expected or state['pending'] or state['session_open'] or live():
        raise RuntimeError('Exact clean completed-training/evaluation-pause required')
    if a.action=='resume' and not state.get('evaluation_started'):raise RuntimeError('Wrong paused phase')
    if (ROOT/'STOP').exists():raise RuntimeError('Global STOP remains active')
    OUT.mkdir(parents=True,exist_ok=True)
    name=a.action+'_'+hashlib.sha256((rt.RUN/'BUDGET.json').read_bytes()).hexdigest()[:16]
    request=OUT/(name+'.json')
    if request.exists():raise FileExistsError('Already dispatched this exact identity; inspect without resending')
    argv=[str(PWSH),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/run.ps1'),
          'fte-module',MODULE,'run' if a.action=='launch' else 'resume']
    req=dict(argv=argv,log=str(OUT/(name+'.log')),exit_receipt=str(OUT/(name+'_EXIT.json')),
             evaluation_digest=proto['digest'],training_digest=c['digest'])
    rt.atomic(request,req)
    child=[str(PYTHON),'-u','-B',str(Path(__file__).resolve()),'child','--request',str(request)]
    cim=OUT/(name+'_CIM.json');rt.atomic(cim,dict(command_line=subprocess.list2cmdline(child),project_root=str(ROOT)))
    result=subprocess.run([str(PWSH),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'tools/research_wait/detach.ps1'),'-Request',str(cim)],capture_output=True,text=True,check=True)
    pid=int(result.stdout.strip().splitlines()[-1]);import psutil
    record=dict(wrapper_pid=pid,created=psutil.Process(pid).create_time(),request=str(request),log=req['log'])
    rt.atomic(OUT/(name+'_DISPATCH.json'),record);print(json.dumps(record))
    # Research dispatch is already committed. Maintenance failure cannot
    # restart, stop or turn a successful dispatch into a replayable failure.
    try:
        from operations.artifact_lifecycle.control import queue_handover
        housekeeping=queue_handover(record)
        rt.atomic(OUT/(name+'_MAINTENANCE.json'),dict(status=housekeeping.get('status','DEFERRED'),details=housekeeping))
    except Exception as exc:
        rt.atomic(OUT/(name+'_MAINTENANCE.json'),dict(status='DEFERRED',error=repr(exc),research_dispatch_preserved=True))


if __name__=='__main__':main()
