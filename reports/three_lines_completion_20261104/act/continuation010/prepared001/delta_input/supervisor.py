"""Linux subreaper for this one dispatch, including children that call setsid."""
import json
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import time
from research.act_time_mix_20261021.formal_v1.cloud_entry import close_child,linux_identity

def snapshot():
    rows={}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            fields=(p/'stat').read_text().rsplit(')',1)[1].split()
            rows[int(p.name)]=(int(fields[1]),int(fields[19]))
        except (FileNotFoundError,ProcessLookupError):pass
    return rows

def descendants():
    rows=snapshot();owned={os.getpid()}
    while True:
        found={pid for pid,(parent,_) in rows.items() if parent in owned}
        if found<=owned:break
        owned.update(found)
    return {pid:rows[pid][1] for pid in owned if pid!=os.getpid()}

def exact_signal(pid,ticks,sig):
    try:
        fd=os.pidfd_open(pid)
        try:
            if linux_identity(pid)['start_ticks']!=ticks:raise RuntimeError('Owned identity changed')
            signal.pidfd_send_signal(fd,sig)
        finally:os.close(fd)
    except ProcessLookupError:pass
    except FileNotFoundError:pass

def close_owned(child,owner,stop):
    stop.touch(exist_ok=True)
    # Stop every observed descendant before killing. New sessions remain descendants;
    # exited parents reparent to this subreaper, never disappear from ownership.
    end=time.monotonic()+10
    while time.monotonic()<end:
        rows=descendants()
        for pid,ticks in rows.items():exact_signal(pid,ticks,signal.SIGSTOP)
        again=descendants()
        if set(again)<=set(rows):
            for pid,ticks in again.items():exact_signal(pid,ticks,signal.SIGKILL)
        child.poll()
        while True:
            try:
                pid,_=os.waitpid(-1,os.WNOHANG)
                if not pid:break
            except ChildProcessError:break
        if not descendants():
            close_child(child,owner,stop,0,linux_identity)
            return
        time.sleep(.02)
    raise RuntimeError('Owned descendants unresolved; UNKNOWN, not release')

def reap_exited():
    values=[]
    while True:
        try:
            pid,status=os.waitpid(-1,os.WNOHANG)
            if not pid:break
            values.append(dict(pid=pid,wait_status=status))
        except ChildProcessError:break
    return values

def diagnostic():
    result=[]
    for pid,ticks in descendants().items():
        try:
            fields=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
            result.append(dict(pid=pid,start_ticks=ticks,state=fields[0],parent=int(fields[1])))
        except (FileNotFoundError,ProcessLookupError):pass
    return result

def supervise(argv,stop,seconds,grace=300,lifecycle=None,**kwargs):
    if os.name!='posix' or not Path('/proc').exists():raise RuntimeError('Linux required')
    if ctypes.CDLL(None,use_errno=True).prctl(36,1,0,0,0)!=0:raise OSError('Subreaper unavailable')
    if descendants():raise RuntimeError('Dedicated supervisor must start without children')
    started=time.monotonic();child=None;owner=None;reason=None;stop_at=None
    try:
        child=subprocess.Popen(argv,start_new_session=True,**kwargs);owner=linux_identity(child.pid)
        while child.poll() is None:
            now=time.monotonic()
            if stop_at is None and (stop.exists() or now-started>=max(0,seconds-grace)):
                reason='STOP' if stop.exists() else 'DEADLINE';stop.touch(exist_ok=True);stop_at=now
            if stop_at is not None and (now-stop_at>=grace or now-started>=seconds):break
            time.sleep(.05)
        if reason is None and child.returncode!=0:reason='CHILD_FAILURE'
        before=diagnostic()
        reaped=reap_exited() if child.returncode is not None else []
        after=diagnostic()
        if lifecycle is not None:
            with Path(lifecycle).open('x') as stream:
                json.dump(dict(main_returncode=child.returncode,before_reap=before,reaped=reaped,after_reap=after),stream)
        if reason is None and descendants():reason='LEFTOVER_DESCENDANTS'
    finally:
        if child is not None and (child.poll() is None or descendants()):close_owned(child,owner,stop)
    if reason:raise RuntimeError(reason+'; UNKNOWN_NO_REPLAY_NOT_PROVIDER_RELEASE')
    return child.returncode
