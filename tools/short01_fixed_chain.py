"""One finite, accepted short01 chain; native exit wait, no model/scheduler."""
from pathlib import Path
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
RUNTIME=ROOT/'.runtime/short01_fixed_chain_20261017'
RUN=ROOT/'runs/short01_act_recovery_20261017'
PLAN=ROOT/'plans/20261017_short01_act_evaluation'


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(name,value):
    RUNTIME.mkdir(exist_ok=True,parents=True)
    p=RUNTIME/name;temp=p.with_suffix(p.suffix+'.tmp')
    with temp.open('w',encoding='utf8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temp,p)


def qualified_training(run=RUN):
    if (run/'owner.json').exists():raise ValueError('Training owner has not released')
    if (run/'INCOMPLETE.json').exists() or (run/'STOP').exists() or (ROOT/'STOP').exists():
        raise ValueError('Failure/STOP retained; chain does not recover or override it')
    budget=read(run/'BUDGET.json');seal=read(run/'ENDPOINTS_SEALED.json')
    if budget['status']!='TRAINING_COMPLETE_BOTH_ENDPOINTS_SEALED' or budget['pending'] or budget['session_open']:
        raise ValueError('Exact clean training-complete boundary required')
    if {r['seed'] for r in seal['endpoints']}!={7101,7102} or len(seal['endpoints'])!=2:
        raise ValueError('Both unique optimizer seeds required')
    if seal['contract_digest']!=budget['contract_digest']:raise ValueError('Endpoint/budget contract differs')
    for result in seal['endpoints']:
        if result['step']!=5000 or sha(run/str(result['seed'])/'final.pt')!=result['final_sha256']:
            raise ValueError('Fixed endpoint identity differs')
    return dict(contract_digest=seal['contract_digest'],endpoint_sha256={str(r['seed']):r['final_sha256'] for r in seal['endpoints']})


def native_wait(pid,created):
    import psutil
    try:process=psutil.Process(pid)
    except psutil.NoSuchProcess:return dict(status='ALREADY_EXITED_CHECK_ARTIFACTS')
    if abs(process.create_time()-created)>.01:raise ValueError('PID reused; do not attach')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD];kernel.WaitForSingleObject.restype=wintypes.DWORD
    kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];kernel.GetExitCodeProcess.restype=wintypes.BOOL
    kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle.restype=wintypes.BOOL
    handle=kernel.OpenProcess(0x00100000|0x1000,False,pid)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    try:
        # Check again after opening the stable native handle to close PID races.
        try:
            if abs(psutil.Process(pid).create_time()-created)>.01:raise ValueError('Process identity changed during attach')
        except psutil.NoSuchProcess:pass
        result=kernel.WaitForSingleObject(handle,0xFFFFFFFF)
        if result!=0:raise RuntimeError('Unexpected native wait result:'+str(result))
        code=wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)):raise ctypes.WinError(ctypes.get_last_error())
        return dict(status='NATIVE_PROCESS_EXIT',exit_code=code.value,pid=pid,created=created)
    finally:kernel.CloseHandle(handle)


def chain(pid,created):
    RUNTIME.mkdir(parents=True,exist_ok=True)
    if (RUNTIME/'STARTED.json').exists():raise FileExistsError('One task-scoped chain already dispatched; inspect before any retry')
    started=time.monotonic();owner=dict(pid=os.getpid(),training_pid=pid,training_created=created,started_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())
    with (RUNTIME/'STARTED.json').open('x',encoding='utf8') as stream:json.dump(owner,stream,indent=2)
    try:
        write('STATUS.json',dict(status='WAITING_ON_EXACT_TRAINING_PROCESS',**owner))
        event=native_wait(pid,created)
        if event.get('exit_code',0)!=0:raise ValueError('Original training process exited nonzero; retain evidence and do not dispatch')
        accepted=qualified_training()
        protocol=read(PLAN/'PROTOCOL.json');acceptance=read(PLAN/'LOCAL_ACCEPTANCE.json')
        if not acceptance['accepted'] or acceptance['protocol_digest']!=protocol['digest']:
            raise ValueError('Frozen evaluator acceptance missing')
        for p,digest in protocol['source_manifest'].items():
            if sha(p)!=digest:raise ValueError('Frozen evaluator source drift:'+p)
        write('TRAINING_ACCEPTED.json',dict(event=event,accepted=accepted))
        write('STATUS.json',dict(status='RUNNING_ACCEPTED_PROFILE_AND200EVALUATION',**owner))
        command=['powershell.exe','-WindowStyle','Hidden','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/run.ps1'),
                 'fte-module','research.short01_act_evaluation_20261017','run']
        with (RUNTIME/'EVALUATION.log').open('xb') as stream:
            evaluated=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if evaluated.returncode:raise RuntimeError('Evaluation process failed; no retry, inspect EVALUATION.log and original evidence')
        result=read(RUN/'ACT_EVALUATION_RESULT.json');budget=read(RUN/'BUDGET.json')
        if result['status']!='COMPLETE' or budget['status']!='ACT_PROFILE_EVALUATION_COMPLETE' or budget['pending'] or budget['session_open']:
            raise ValueError('Evaluation lacks a complete accepted terminal state')
        write('RESULT.json',dict(status='COMPLETE_FIXED_COMPUTE_ONLY',elapsed_chain_wall_s=time.monotonic()-started,
              training_event=event,evaluation_result_sha256=sha(RUN/'ACT_EVALUATION_RESULT.json'),
              next='Execution AI performs scientific interpretation, webpage paper review, V2 assembly/build/visual verification and delivery; no L1 until verified V2 delivery.',
              AI_wakeup_guaranteed=False,no_automatic_failure_recovery=True))
        write('STATUS.json',dict(status='COMPLETE_FIXED_COMPUTE_ONLY',**owner))
    except BaseException as error:
        write('FAILED.json',dict(status='STOPPED_NO_AUTOMATIC_RETRY',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc(),elapsed_chain_wall_s=time.monotonic()-started))
        write('STATUS.json',dict(status='STOPPED_NO_AUTOMATIC_RETRY',**owner))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pid',type=int,required=True);parser.add_argument('--created',type=float,required=True)
    args=parser.parse_args();chain(args.pid,args.created)
