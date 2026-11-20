"""Exact Can011 bounded subprocess function; no scheduler or provider calls."""
import os,signal,subprocess,shutil,time,json
from types import SimpleNamespace
restore=SimpleNamespace(THRESHOLD=2*1024**3)
def save(path,value):
    with path.open("x") as stream: json.dump(value,stream,indent=2)

def run(argv,env,deadline,log):
    if (log.parent.parent/'STOP').exists():raise RuntimeError('Cloud CPU STOP')
    if shutil.disk_usage(log.parent).free<restore.THRESHOLD:raise OSError('Original peak+3GiB guard')
    remaining=deadline-time.monotonic()
    if remaining<=0:raise TimeoutError('CPU stage deadline')
    child=subprocess.Popen(list(map(str,argv)),env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
    try:out,err=child.communicate(timeout=remaining)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid,signal.SIGTERM)
        try:out,err=child.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGKILL);out,err=child.communicate()
        save(log,dict(argv=list(map(str,argv)),returncode=child.returncode,stdout=out,stderr=err,timeout=True))
        raise TimeoutError('CPU stage timeout')
    finally:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
    save(log,dict(argv=list(map(str,argv)),returncode=child.returncode,stdout=out,stderr=err))
    if child.returncode:raise RuntimeError('Command failed: '+str(argv[0]))
    return out,err
