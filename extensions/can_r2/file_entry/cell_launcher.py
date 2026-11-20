"""Cell-safe file ingress; externally anchored contract, no native operations."""
from pathlib import Path
import hashlib
import json
import os
import re
import selectors
import signal
import subprocess
import sys
import time
import traceback

BASE=Path('/content/doastra_can_r2/file_entry_v1')
MAX_BYTES=16*1024**2


def start_ticks(pid):
    return int(Path('/proc/'+str(pid)+'/stat').read_text().rsplit(') ',1)[1].split()[19])


def size(root):
    return sum(p.stat().st_size for p in root.rglob('*') if p.is_file())


def record(path,value,root):
    data=(json.dumps(value,indent=2)+'\n').encode()
    if len(data)>65536 or size(root)+len(data)>MAX_BYTES:
        raise RuntimeError('Receipt/output cap; no new work')
    with path.open('xb') as f:
        f.write(data);f.flush();os.fsync(f.fileno())


def reap_owned(child):
    """Popen owns this unreaped PID; its new session identifies its own group."""
    if child is None:return {'state':'NOT_CREATED'}
    if child.poll() is not None:return {'state':'ALREADY_REAPED','exit_code':child.returncode}
    action='KILL_EXACT_CHILD'
    try:
        # An unreaped child cannot have its PID reused. Never kill another group.
        if os.getpgid(child.pid)==child.pid:
            os.killpg(child.pid,signal.SIGKILL);action='KILL_OWN_NEW_SESSION_GROUP'
        else:child.kill()
    except ProcessLookupError:pass
    except OSError:child.kill()
    code=child.wait(timeout=5)
    return {'state':'REAPED','exit_code':code,'action':action}


def execute(args,run,name,global_deadline,per_child_seconds):
    child=None;creation=None;outcome=None;captured=0
    with (run/(name+'_stdout.txt')).open('xb') as out,(run/(name+'_stderr.txt')).open('xb') as err:
        try:
            child=subprocess.Popen(args,cwd=BASE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
            creation=start_ticks(child.pid)
            record(run/(name+'_PID.json'),dict(pid=child.pid,proc_start_ticks=creation),run)
            deadline=min(global_deadline,time.monotonic()+per_child_seconds)
            with selectors.DefaultSelector() as poller:
                poller.register(child.stdout,selectors.EVENT_READ,out)
                poller.register(child.stderr,selectors.EVENT_READ,err)
                while poller.get_map():
                    if time.monotonic()>=deadline:raise TimeoutError('Frozen child/phase deadline')
                    if size(run)>MAX_BYTES-65536:raise RuntimeError('Output cap reached; reserve failure receipt')
                    for key,_ in poller.select(timeout=min(.1,max(.001,deadline-time.monotonic()))):
                        block=os.read(key.fd,16384)
                        if not block:
                            poller.unregister(key.fileobj);continue
                        if size(run)+len(block)>MAX_BYTES-65536:
                            raise RuntimeError('Stream output cap; block not committed')
                        key.data.write(block);key.data.flush();captured+=len(block)
            outcome=child.wait(timeout=max(.001,min(5,global_deadline-time.monotonic())))
        finally:
            # Covers errors in /proc, PID receipt, streaming, timeout and wait.
            cleanup=reap_owned(child)
            for pipe in (() if child is None else (child.stdout,child.stderr)):
                if pipe is not None:pipe.close()
            record(run/(name+'_CLEANUP.json'),dict(child_pid=None if child is None else child.pid,
                   cleanup=cleanup,captured_stream_bytes=captured),run)
    return child.pid,creation,outcome


def main():
    # Official exec -f submits this source as a cell. No cell file lookup is used.
    started=time.monotonic();deadline=started+300;run=BASE/'attempt';results=[]
    try:
        run.mkdir(parents=True)
        record(run/'RESERVATION.json',dict(epoch=time.time(),pid=os.getpid(),proc_start_ticks=start_ticks(os.getpid()),
               owner_chat='01a15680-b37d-7193-9190-f5410765f9a7',log_paths=['CPU_A_stdout.txt','CPU_A_stderr.txt','CPU_B_stdout.txt','CPU_B_stderr.txt']),run)
    except BaseException as exc:
        # CLI preserves this error even if a duplicate/unwritable directory
        # prevents receipt creation. No process was dispatched.
        print(json.dumps(dict(status='INGRESS_REJECTED_BEFORE_DISPATCH',type=type(exc).__name__,error=str(exc))),file=sys.stderr,flush=True)
        raise
    try:
        expected=os.environ.get('CAN_C0_EXPECTED_CONTRACT_SHA256','')
        if not re.fullmatch('[0-9a-f]{64}',expected):raise RuntimeError('External local contract anchor required')
        raw=(BASE/'CONTRACT.json').read_bytes()
        if len(raw)>65536 or hashlib.sha256(raw).hexdigest()!=expected:raise RuntimeError('Frozen contract bytes differ')
        spec=json.loads(raw)
        if (spec['status']!='FROZEN_C0_FILE_ENTRY' or spec['native_continuation'] is not False
                or spec['owner_chat']!='01a15680-b37d-7193-9190-f5410765f9a7'):
            raise RuntimeError('Draft/wrong owner/native request cannot execute')
        if spec['attempt_id']!='can_r2_file_entry_v1' or spec['parent_failed_task_id']!='can_r2_c0_v1':
            raise RuntimeError('Attempt/closed parent identity differs')
        if spec['phase_wall_seconds']!=300 or spec['per_child_seconds']!=30 or spec['output_bytes']!=MAX_BYTES:
            raise RuntimeError('Budget differs from this fixed ingress')
        required={'worker.py','cell_launcher.py','CPU_A.json','CPU_B.json'}
        if set(spec['uploaded_inputs'])!=required:raise RuntimeError('Exact four uploaded inputs required')
        for rel,h in spec['uploaded_inputs'].items():
            p=(BASE/rel).resolve();p.relative_to(BASE)
            if p.stat().st_size>1024**2:raise RuntimeError('Fixed input size cap')
            if hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise RuntimeError('Uploaded source/input drift')
        record(run/'INPUTS_VERIFIED.json',dict(contract_sha256=expected,inputs=spec['uploaded_inputs']),run)
        cases=[('CPU_A','can_r2_file_status_v1','CPU_STATUS_ONLY_NATIVE_NOT_ADMITTED',0),
               ('CPU_B','can_r2_c0_v1','REJECT_CLOSED_IDENTITY',23)]
        for name,task,want_status,want_code in cases:
            req_raw=(BASE/(name+'.json')).read_bytes();req=json.loads(req_raw)
            if req!={'task_id':task,'task_state':'PREPARED_CPU_ONLY','operation':'Status'}:
                raise RuntimeError('Exact Status/closed-identity challenge request differs')
            args=[sys.executable,'-B',str(BASE/'worker.py'),'--request',str(BASE/(name+'.json')),'--output',str(run/name)]
            record(run/(name+'_REQUEST.json'),dict(args=args,cwd=str(BASE),request_sha256=hashlib.sha256(req_raw).hexdigest()),run)
            pid,ticks,code=execute(args,run,name,deadline,spec['per_child_seconds'])
            result=json.loads((run/name/'RESULT.json').read_text());read=json.loads((run/name/'REQUEST_READ.json').read_text())
            if (code!=want_code or result['exit_code']!=want_code or result['status']!=want_status
                    or result['identity']['pid']!=pid or result['identity']['proc_start_ticks']!=ticks
                    or read['sha256']!=hashlib.sha256(req_raw).hexdigest()):
                raise RuntimeError('Exact child status/request/identity/exit mismatch')
            if any(result[k]!=0 for k in ('native_imports','compiles','physics','renders','optimizer_updates')):
                raise RuntimeError('Forbidden work reported')
            results.append(dict(condition=name,result=result,request_read=read,
                 stdout_sha256=hashlib.sha256((run/(name+'_stdout.txt')).read_bytes()).hexdigest(),
                 stderr_sha256=hashlib.sha256((run/(name+'_stderr.txt')).read_bytes()).hexdigest()))
        if time.monotonic()>deadline:raise TimeoutError('Total CPU phase cap')
        record(run/'FINAL_RESULT.json',dict(status='PASS_C0_FILE_INGRESS_ONLY',conditions=results,
               elapsed_seconds=time.monotonic()-started,output_bytes_before_final=size(run),native_continuation=False),run)
    except BaseException as exc:
        record(run/'FINAL_FAILURE.json',dict(status='FAILED_NO_RETRY',type=type(exc).__name__,error=str(exc),
               traceback=traceback.format_exc(),conditions=results,elapsed_seconds=time.monotonic()-started),run)
        raise


if __name__=='__main__':main()
