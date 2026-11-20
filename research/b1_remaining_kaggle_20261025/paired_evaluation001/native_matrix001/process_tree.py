"""Dedicated Linux subreaper; bounded cleanup includes setsid descendants.

Uses the kernel-identity/subreaper approach reviewed in Can continuation014,
adapted here for explicit cwd/env, frozen shutdown reserve and B1 evidence.
This process must own no independent children and have one Python thread.
"""
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from .execution import immutable
from research.b1_formal30_20261024.training_sequence import identity


def proc(pid):
    try:
        row=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=int(pid),ppid=int(row[1]),start_ticks=int(row[19]),state=row[0],group=int(row[2]))
    except (FileNotFoundError,ProcessLookupError):return None


def descendants():
    rows={}
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            value=proc(path.name)
            if value:rows[value['pid']]=value
    owned={os.getpid()}
    while True:
        expanded=owned|{pid for pid,row in rows.items() if row['ppid'] in owned}
        if expanded==owned:break
        owned=expanded
    return {pid:rows[pid] for pid in owned if pid!=os.getpid() and pid in rows}


def signal_owned(known,signum):
    for pid,row in known.items():
        current=proc(pid)
        if current and current['start_ticks']==row['start_ticks']:
            try:os.kill(pid,signum)
            except ProcessLookupError:pass


def reap(known,child):
    child.poll()
    for pid in known:
        if pid==child.pid:continue
        try:os.waitpid(pid,os.WNOHANG)
        except ChildProcessError:pass


def supervise(command,base,seconds,*,cwd,environment,stop_files,grace_seconds):
    if sys.platform!='linux':raise ValueError('Production child supervision requires Linux')
    if not 0<grace_seconds<seconds:raise ValueError('Finite shutdown reserve must fit child bound')
    if threading.active_count()!=1 or descendants():
        raise RuntimeError('Dedicated single-thread supervisor must start without independent children')
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(36,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),'Cannot establish child subreaper')
    folder=Path(base)/'supervised';folder.mkdir(exist_ok=False)
    if any(Path(p).exists() for p in stop_files):raise RuntimeError('STOP before child')
    immutable(folder/'INTENT.json',dict(argv=command,reserved_seconds=seconds,grace_seconds=grace_seconds))
    began=time.monotonic();exit_deadline=began+seconds;work_deadline=exit_deadline-grace_seconds
    known={};child=None;owner=None;reason=None;error=None;term_at=None;closed=False
    with (folder/'stdout.log').open('xb') as log:
        try:
            child=subprocess.Popen(command,cwd=cwd,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            owner=identity(child.pid)
            immutable(folder/'OWNER.json',dict(owner,process_group=child.pid))
            while True:
                known.update(descendants());now=time.monotonic()
                stopping=any(Path(p).exists() for p in stop_files)
                rc=child.poll()
                living={pid:r for pid,r in descendants().items() if r['state'] not in ('Z','X')}
                if rc is not None and not living:
                    reap(known,child);closed=not descendants();break
                if reason is None and (stopping or now>=work_deadline or rc is not None):
                    reason='STOP' if stopping else ('LEADER_EXITED_WITH_DESCENDANTS' if rc is not None else 'DEADLINE')
                    term_at=now;immutable(folder/'TERMINATION.json',dict(reason=reason,child=owner))
                if reason:
                    signal_owned(known,signal.SIGTERM if now<term_at+grace_seconds/2 else signal.SIGKILL)
                reap(known,child)
                if now>=exit_deadline:raise TimeoutError('Owned tree exit unconfirmed at frozen deadline')
                time.sleep(min(.05,max(.001,exit_deadline-now)))
        except BaseException as exc:
            error=dict(type=type(exc).__name__,message=str(exc))
        finally:
            # Any exception, including log/procfs failures, must not abandon a
            # provably owned child. All signals recheck its original start ticks.
            if child is not None and not closed:
                while True:
                    current=descendants();known.update(current)
                    signal_owned(current,signal.SIGKILL);reap(known,child)
                    if not descendants():closed=True;break
                    if time.monotonic()>=exit_deadline:break
                    time.sleep(.02)
            log.flush();os.fsync(log.fileno())
    immutable(folder/'OBSERVED_DESCENDANTS.json',dict(processes=list(known.values()),
              owner_boot_id=owner.get('boot_id') if owner else None))
    if error:immutable(folder/'SUPERVISION_ERROR.json',error)
    if child is None or not closed:
        immutable(folder/'UNRESOLVED_CHILD.json',dict(child=owner,error=error,release_eligible=False,automatic_replay=False))
        raise RuntimeError('Owned child closure unresolved; preserve mutable outputs')
    immutable(folder/'EXIT.json',dict(child=owner,exit_code=child.returncode,stdout_closed=True,
              process_group_empty=True,owned_descendants_empty=True,termination=reason,error=error,
              elapsed_seconds=time.monotonic()-began))
    return child.returncode if reason is None and error is None else (child.returncode or 2)
