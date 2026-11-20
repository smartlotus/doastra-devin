"""Known native-lab owner exclusion; desktop and independent CPU processes may coexist."""
from pathlib import Path
import time
from research.skill_recovery import common
from research.p1_closeout.runtime import progress,Paused

ROOT=common.ROOT


def lab_busy():
    import psutil
    path=ROOT/'extensions/manipulation_lab/.runtime/worker.lock'
    if not path.exists():return False
    try:token=common.read_json(path)
    except (OSError,ValueError):return True
    try:return abs(psutil.Process(token['pid']).create_time()-float(token['created']))<.01
    except psutil.NoSuchProcess:return False


def wait_for_lab(run,timeout=600):
    run=Path(run);deadline=time.monotonic()+timeout
    while lab_busy():
        progress(run,'WAITING_GPU',reason='known native-lab exclusive compute/render owner; desktop activity is not a conflict')
        scopes=[run,*[p for p in run.parents if p.is_relative_to(ROOT)]]
        if any((p/'STOP').exists() for p in scopes):
            common.write_json(run/'PAUSE_REQUEST.json',{'boundary':'resource admission','reason':'parent or run STOP'})
            raise Paused('paused before GPU admission')
        if time.monotonic()>deadline:raise ValueError('bounded wait for native-lab owner expired; its process retained')
        time.sleep(2)
