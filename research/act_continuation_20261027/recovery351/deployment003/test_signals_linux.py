"""Small real Linux CPU checks: direct TERM/INT does not orphan setsid children."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def child(base):
    from .cold_boot import stop_on_signal
    from research.act_eval_suffix_kaggle_20261026.prospective_mainline001.owned import supervise,descendants
    code="import os,time;from pathlib import Path;Path('child.pid').write_text(str(os.getpid()));time.sleep(60)"
    try:
        with stop_on_signal(base/'STOP'):
            supervise([sys.executable,'-c',code],base/'STOP',10,grace=.2,cwd=base)
    except RuntimeError as exc:
        (base/'RESULT.json').write_text(json.dumps(dict(error=str(exc),descendants=descendants())))


def main(base):
    base.mkdir(parents=True,exist_ok=False)
    rows=[]
    for sig in (signal.SIGTERM,signal.SIGINT):
        folder=base/sig.name;folder.mkdir()
        p=subprocess.Popen([sys.executable,'-m',__package__+'.test_signals_linux','--child',str(folder)])
        deadline=time.monotonic()+5
        while not (folder/'child.pid').exists() and p.poll() is None and time.monotonic()<deadline:
            time.sleep(.02)
        if not (folder/'child.pid').exists():
            p.terminate();p.wait(timeout=5);raise AssertionError('CPU child did not start')
        child_pid=int((folder/'child.pid').read_text())
        p.send_signal(sig);p.wait(timeout=5)
        result=json.loads((folder/'RESULT.json').read_text())
        assert result['descendants']=={} and not Path('/proc/'+str(child_pid)).exists()
        assert (folder/'STOP').exists()
        rows.append(dict(signal=sig.name,supervisor_returncode=p.returncode,child_gone=True,**result))
    (base/'RESULT.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows))


if __name__=='__main__':
    if sys.argv[1]=='--child':child(Path(sys.argv[2]))
    else:main(Path(sys.argv[1]))
