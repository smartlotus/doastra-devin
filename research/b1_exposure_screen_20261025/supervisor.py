"""One owned child, finite wall budget, no replay; archive after child exit."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tarfile
import time
from .worker import write_new


def supervise(argv, root, *, cwd, env, seconds, grace=30):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    write_new(root/'SUPERVISOR_INTENT.json',{'argv':list(map(str,argv)),
        'seconds':seconds,'shutdown_grace':grace,'automatic_replay':False})
    started=time.monotonic();timed_out=False;forced=False
    with (root/'CHILD.log').open('xb') as log:
        child=subprocess.Popen(list(map(str,argv)),cwd=cwd,env=env,stdout=log,
            stderr=subprocess.STDOUT,start_new_session=(os.name!='nt'))
        write_new(root/'CHILD_STARTED.json',{'pid':child.pid,'started_monotonic':started})
        try:child.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            timed_out=True
            # Only this supervisor's still-live child/session is controlled.
            if child.poll() is None:
                if os.name=='nt':child.terminate()
                else:os.killpg(child.pid,signal.SIGINT)
            try:child.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                forced=True
                if child.poll() is None:
                    if os.name=='nt':child.kill()
                    else:os.killpg(child.pid,signal.SIGKILL)
                child.wait()
    result={'returncode':child.returncode,'timed_out':timed_out,'forced_kill':forced,
            'elapsed_seconds':time.monotonic()-started,'automatic_replay':False,
            'status':'CHILD_EXITED' if not timed_out else 'CLOSED_TIMEOUT_NO_REPLAY'}
    write_new(root/'CHILD_EXIT.json',result)
    return result


def archive_closed(root, destination):
    root=Path(root);destination=Path(destination)
    if not (root/'CHILD_EXIT.json').is_file():raise ValueError('Child exit required before archive')
    if destination.resolve().is_relative_to(root.resolve()):raise ValueError('Archive outside output tree required')
    files={}
    for p in sorted(root.rglob('*')):
        if p.is_symlink():raise ValueError('Output symlink rejected')
        if p.is_file():
            with p.open('rb') as f:files[p.relative_to(root).as_posix()]=hashlib.file_digest(f,'sha256').hexdigest()
    with tarfile.open(destination,'x') as t:
        for name in files:t.add(root/name,arcname=name,recursive=False)
    with tarfile.open(destination) as t:
        actual={m.name:hashlib.sha256(t.extractfile(m).read()).hexdigest() for m in t if m.isfile()}
    if actual!=files:raise ValueError('Result archive changed')
    with destination.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    return {'sha256':digest,'bytes':destination.stat().st_size,'members':files,
            'provider_persistence_verified':False}
