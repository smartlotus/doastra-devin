"""Retained same-OS Windows guard; exact local process control, no cloud calls."""
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.colab_cli_20261020.allocation_intent import record,read
from scripts.colab_maintenance_20261021.runtime.lifecycle import identity,process_observation
from scripts.colab_maintenance_20261021.runtime.capture import protect


def _path(path):
    value=Path(path).resolve();value.relative_to(ROOT)
    return value


def retained_identity(child):
    """Read creation from our retained HANDLE even if an early child exited."""
    fn=ctypes.windll.kernel32.GetProcessTimes
    fn.argtypes=[wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4
    fn.restype=wintypes.BOOL
    values=[wintypes.FILETIME() for _ in range(4)]
    if not fn(int(child._handle),*[ctypes.byref(value) for value in values]):
        raise OSError('Retained process creation identity unavailable')
    first=values[0]
    return dict(pid=child.pid,creation_epoch=((first.dwHighDateTime<<32)+first.dwLowDateTime)/10000000-11644473600)


def terminate_retained(child,expected):
    """Only this retained live Popen with its exact creation identity; no tree scan."""
    if child.poll() is not None:return 'ALREADY_EXITED'
    if retained_identity(child)!=expected or process_observation(expected)['status']!='MATCH':
        return 'REFUSED_IDENTITY_MISMATCH_OR_UNAVAILABLE'
    child.terminate()  # Windows TerminateProcess on the retained handle.
    return 'TERMINATED_EXACT_RETAINED_LOCAL_CHILD'


def _argv(command):
    if not isinstance(command,list) or not command or not all(isinstance(x,str) and x for x in command):
        raise ValueError('Explicit argv list required; no shell string')
    return hashlib.sha256(json.dumps(command).encode()).hexdigest()


def _spawn(command,cwd,log):
    return subprocess.Popen(command,cwd=cwd,stdin=subprocess.DEVNULL,stdout=log,
        stderr=subprocess.STDOUT,close_fds=True,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW)


def _finite(value,name):
    if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
        raise ValueError('Finite positive operation bound required: '+name)


def _closeout(base,command,cwd,seconds):
    start=time.time();child=None;owner=None;error=None;timed_out=False;action=None;code=None
    command_hash=_argv(command)
    with (base/'closeout_stdout.log').open('xb') as log:
        try:
            child=_spawn(command,cwd,log);owner=retained_identity(child)
            record(base/'CLOSEOUT_STARTED.json',dict(child=owner,epoch=start,command_sha256=command_hash))
            try:code=child.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                timed_out=True;action=terminate_retained(child,owner)
                if action.startswith('TERMINATED'):code=child.wait(timeout=5)
        except Exception as exc:
            error=type(exc).__name__
            if child is not None and owner is not None and child.poll() is None:
                action=terminate_retained(child,owner)
                if action.startswith('TERMINATED'):code=child.wait(timeout=5)
        finally:log.flush();os.fsync(log.fileno())
    result=dict(child=owner,exit_code=code,error_type=error,timed_out=timed_out,
        local_control_action=action,stdout_closed=child is None or child.poll() is not None,
        stdout_sha256=hashlib.sha256((base/'closeout_stdout.log').read_bytes()).hexdigest(),
        started_epoch=start,finished_epoch=time.time(),cloud_release_verified=False)
    record(base/'CLOSEOUT_EXIT.json',result)
    return result


def supervise(run,controller_command,closeout_command,cwd,*,credential_path=None,stop_path=None,
              credential_expiry_field='expires_at_epoch',safety_reserve_seconds=300,
              stop_grace_seconds=10,closeout_timeout_seconds=120,poll_seconds=.25):
    if sys.platform!='win32':raise RuntimeError('Windows same-OS guard required')
    command_hash=_argv(controller_command)
    if closeout_command is not None:_argv(closeout_command)
    for name,value in [('stop_grace_seconds',stop_grace_seconds),('closeout_timeout_seconds',closeout_timeout_seconds),('poll_seconds',poll_seconds)]:
        _finite(value,name)
    if type(safety_reserve_seconds) not in (int,float) or not math.isfinite(safety_reserve_seconds) or safety_reserve_seconds<0:
        raise ValueError('Finite nonnegative credential reserve required')
    if credential_expiry_field not in ('expires_at_epoch','actual_drive_access_expiry_epoch'):
        raise ValueError('Explicit actual Drive credential expiry field required')
    run=_path(run);cwd=_path(cwd);base=run/'guard';base.mkdir(parents=True,exist_ok=True);protect(base)
    stop=_path(stop_path) if stop_path else run/'STOP'
    credential=_path(credential_path) if credential_path else None
    # Duplicate supervision fails before child launch or any closeout of another run.
    guard=identity(os.getpid())
    record(base/'OWNER.json',guard)
    child=None;owner=None;error=None;reason=None;action=None;code=None;unavailable=set()
    with (base/'controller_stdout.log').open('xb') as log:
        try:
            child=_spawn(controller_command,cwd,log);owner=retained_identity(child)
            record(base/'CONTROLLER_STARTED.json',dict(child=owner,guard=guard,epoch=time.time(),command_sha256=command_hash))
            while child.poll() is None:
                if stop.exists():reason='SCOPED_STOP_REQUEST'
                if credential is not None and credential.exists():
                    try:
                        expires=read(credential)[credential_expiry_field]
                        _finite(expires,'actual Drive expiry')
                        if time.time()+safety_reserve_seconds>=expires:reason='ACTUAL_DRIVE_CREDENTIAL_EXPIRY_SAFETY'
                    except Exception as exc:
                        kind=type(exc).__name__
                        if kind not in unavailable:
                            unavailable.add(kind)
                            record(base/('CREDENTIAL_OBSERVATION_UNAVAILABLE_'+str(len(unavailable))+'.json'),
                                dict(error_type=kind,epoch=time.time(),control_action='NONE'))
                if reason:
                    record(base/'GUARD_STOP_REQUEST.json',dict(reason=reason,epoch=time.time(),child=owner,
                        requested_action='ORIGINAL_CONTROLLER_SAFE_CLOSEOUT',grace_seconds=stop_grace_seconds))
                    try:child.wait(timeout=stop_grace_seconds)
                    except subprocess.TimeoutExpired:
                        action=terminate_retained(child,owner)
                        if action.startswith('TERMINATED'):child.wait(timeout=5)
                    break
                time.sleep(poll_seconds)
            code=child.poll()
        except Exception as exc:
            error=type(exc).__name__
            if child is not None and owner is not None and child.poll() is None:
                action=terminate_retained(child,owner)
                if action.startswith('TERMINATED'):code=child.wait(timeout=5)
        finally:log.flush();os.fsync(log.fileno())
    result=dict(child=owner,exit_code=code,error_type=error,reason=reason,local_control_action=action,
        stdout_closed=child is None or child.poll() is not None,stdout_sha256=hashlib.sha256((base/'controller_stdout.log').read_bytes()).hexdigest(),
        finished_epoch=time.time(),remote_worker_failure_inferred=False)
    record(base/'CONTROLLER_EXIT.json',result)  # Closed actual child evidence precedes closeout.
    if child is not None and child.poll() is None:
        # Cannot safely race another release/controller when identity is unconfirmed.
        final=dict(controller=result,closeout=None,status='LOCAL_CHILD_EXIT_UNCONFIRMED_NO_CLOSEOUT',cloud_release_verified=False)
    else:
        cleanup=_closeout(base,closeout_command,cwd,closeout_timeout_seconds) if closeout_command else None
        final=dict(controller=result,closeout=cleanup,status='LOCAL_CONTROLLER_AND_CLOSEOUT_RECORDED',
            cloud_release_verified=False,Windows_shutdown_survival_verified=False,descendant_tree_cleanup_verified=False)
    record(base/'FINAL.json',final)
    return final


def launch(spec_path):
    """Return while a detached retained guard owns the original controller lifecycle."""
    if sys.platform!='win32':raise RuntimeError('Windows launcher required')
    spec_path=_path(spec_path);spec=read(spec_path);base=_path(spec['run'])/'guard'
    base.mkdir(parents=True,exist_ok=True);protect(base)
    record(base/'LAUNCH_RESERVED.json',dict(epoch=time.time(),spec_sha256=hashlib.sha256(spec_path.read_bytes()).hexdigest()))
    with (base/'guard_stdout.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--spec',str(spec_path)],
            cwd=_path(spec['cwd']),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,close_fds=True,
            creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP)
        owner=retained_identity(child)
        record(base/'GUARD_DISPATCH.json',dict(guard=owner,epoch=time.time(),spec_sha256=hashlib.sha256(spec_path.read_bytes()).hexdigest()))
    return owner


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--spec',required=True);args=parser.parse_args()
    spec=read(_path(args.spec))
    result=supervise(**spec)
    if result['controller']['exit_code']!=0 or (result['closeout'] and result['closeout']['exit_code']!=0):sys.exit(2)
