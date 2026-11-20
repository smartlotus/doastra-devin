"""Owned subprocess hard180s wall bound; Linux worker has hard120s RLIMIT_CPU."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from .replay import OUT

def main():
 p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
 dest=a.destination.resolve();dest.relative_to(OUT.resolve())
 if dest.exists():raise FileExistsError('Refuse existing output/run; no automatic replay')
 started=time.monotonic()
 proc=subprocess.Popen([sys.executable,'-B','-m','research.act_continuation_20261027.contact052.replay','--destination',str(dest)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 try:code=proc.wait(timeout=180)
 except subprocess.TimeoutExpired:
  proc.kill();proc.wait();code=-1
 elapsed=time.monotonic()-started
 dest.mkdir(exist_ok=True)
 receipt=dict(status='WORKER_EXITED' if code!=-1 else 'OWNED_WORKER_WALL_LIMIT_KILLED',exit_code=code,wall_seconds=elapsed,worker_pid=proc.pid,worker_result_exists=(dest/'RESULT.json').exists(),replay_completed=False)
 if (dest/'RESULT.json').exists():receipt['replay_completed']=json.loads((dest/'RESULT.json').read_bytes())['status']=='EXACT_REPLAY_COMPLETE'
 with (dest/'SUPERVISOR.json').open('x') as f:json.dump(receipt,f,indent=2)
 print(json.dumps(receipt));return 0 if receipt['replay_completed'] else 2
if __name__=='__main__':sys.exit(main())
