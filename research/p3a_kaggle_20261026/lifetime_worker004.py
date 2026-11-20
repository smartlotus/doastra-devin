"""Fixed eight-second CPU-only fixture. No scientific/native/provider imports."""
import json,os,sys,time
from datetime import datetime,timezone
from pathlib import Path
from win_identity004 import identity
OUT=Path(__file__).resolve().parents[2]/'reports/p3a_kaggle_20261026/wmi004'

def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:
        json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())

if __name__=='__main__':
    began=time.monotonic()
    me=identity(os.getpid())
    save('WORKER_STARTED.json',{'identity':me,'parent_pid':os.getppid(),'argv':sys.argv,'cwd':os.getcwd(),'run':str(OUT),'observed_utc':datetime.now(timezone.utc).isoformat(),'max_duration_s':8})
    with (OUT/'WORKER_HEARTBEAT.jsonl').open('x',encoding='utf8') as f:
        for i in range(8):
            row={'index':i,'pid':os.getpid(),'creation_filetime_100ns':me['creation_filetime_100ns'],'elapsed_s':time.monotonic()-began,'utc':datetime.now(timezone.utc).isoformat()}
            f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
            print(json.dumps(row),flush=True)
            time.sleep(1)
    save('WORKER_FINISHED.json',{'identity':me,'status':'FINITE_CPU_FIXTURE_COMPLETED','elapsed_s':time.monotonic()-began,'ticks':8})
