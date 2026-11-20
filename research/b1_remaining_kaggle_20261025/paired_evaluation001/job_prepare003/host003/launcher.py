"""Bound complete assigned process tree using the already-tested subreaper."""
import argparse,os,sys,time,signal
from pathlib import Path

def supervise_outer(command,base,seconds,*,cwd,environment,grace_seconds=30,soft_stop_seconds=900):
 """Translate parent signals into bounded scoped STOP; never abandon its child.

 First TERM/INT permits existing closeout; another signal or the soft timer
 requests the original supervisor's identity-checked termination. No extension
 of its absolute deadline. Shorter soft periods are used by CPU-only tests.
 """
 from research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.process_tree import supervise
 base=Path(base);outer=base/'outer';outer.mkdir(exist_ok=False)
 if signal.getitimer(signal.ITIMER_REAL)!=(0.0,0.0):raise RuntimeError('Dedicated outer supervisor must not inherit an alarm')
 previous={number:signal.getsignal(number) for number in (signal.SIGTERM,signal.SIGINT,signal.SIGALRM)}
 requested=False
 def force(number,frame):(base/'FORCE_STOP').touch(exist_ok=True)
 def request(number,frame):
  nonlocal requested
  (base/'STOP').touch(exist_ok=True)
  if requested:force(number,frame)
  else:
   requested=True
   signal.setitimer(signal.ITIMER_REAL,max(.001,min(soft_stop_seconds,seconds-grace_seconds)))
 signal.signal(signal.SIGTERM,request);signal.signal(signal.SIGINT,request);signal.signal(signal.SIGALRM,force)
 try:
  return supervise(command,outer,seconds,cwd=cwd,environment=environment,stop_files=[base/'FORCE_STOP'],grace_seconds=grace_seconds)
 finally:
  signal.setitimer(signal.ITIMER_REAL,0)
  for number,handler in previous.items():signal.signal(number,handler)
def run(base,config_sha):
 from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,atomic
 base=Path(base).resolve();config=read(base/'JOB_CONFIG.json')
 if sha(base/'JOB_CONFIG.json')!=config_sha:raise ValueError('Exact host config required')
 if config['task_id']!='B1-PAIRED-EVAL-20261027':raise ValueError('Wrong scientific task')
 with (base/'LAUNCHER.claim').open('x') as f:f.write(str(os.getpid()))
 remaining=config['provider_lease_deadline_epoch']-time.time()
 if remaining<=300:raise TimeoutError('No setup/job/closeout interval remains')
 argv=[sys.executable,'-B','-m',__package__+'.cold','--base',str(base)]
 env=dict(os.environ,PYTHONPATH=str(base/'source'),B1_EXCHANGE_BASE=str(base),PYTHONDONTWRITEBYTECODE='1')
 atomic(base/'JOB_INTENT.json',dict(argv=argv,deadline_epoch=config['provider_lease_deadline_epoch']))
 # STOP is cooperative at the existing closed-operation boundary so the entry
 # retains its900s closeout. Killing its whole process tree immediately would
 # defeat that archive. The outer hard deadline still forcibly bounds the tree.
 code=supervise_outer(argv,base,remaining,cwd=base/'source',environment=env)
 owner=read(base/'outer/supervised/OWNER.json');ended=read(base/'outer/supervised/EXIT.json')
 atomic(base/'JOB_STARTED.json',owner);atomic(base/'JOB_EXIT.json',ended)
 result=base/'evaluation/run/closeout/delivery/PROVIDER.json';proof=read(result) if result.is_file() else None;failure=None
 if proof is None:
  # Only closed descendants may be snapshotted. A late/failed provider write
  # remains UNKNOWN; no deadline extension or fabricated receipt.
  try:
   from research.b1_formal30_20261024.runtime import connect
   from research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.production_hooks import ProductionHooks
   from research.pusht_formal_act_20261024.portable_unit.provider_persistence import archive_files
   from research.pusht_formal_act_20261024.portable_unit.access_boundary import complete_unit
   os.environ['B1_EXCHANGE_BASE']=str(base)
   _,boundary=connect(base/'source',config['provider_binding'],closeout=True)
   from io_common import bounded
   remaining=config['provider_lease_deadline_epoch']-time.time()
   if remaining<=600:raise TimeoutError('No actual failure-publication reserve remains')
   summary=dict(task_id=config['task_id'],owner_thread=config['owner_thread'],endpoint=config['endpoint'],
    packet_index_sha256=config['packet_index_sha256'],child_owner=owner,child_exit=ended,status='CLOSED_FAILURE_NO_REPLAY')
   atomic(base/'CLOSED_FAILURE.json',summary)
   files={p.name:p for p in base.glob('*.json') if p.name not in ('JOB_CONFIG.json','RUNTIME.json')}
   for folder in ('outer','cold_children'):
    for p in (base/folder).rglob('*'):
     if p.is_file() and not p.is_symlink():files[p.relative_to(base).as_posix()]=p
   run=base/'evaluation/run'
   files.update({'evaluation/'+p.name:p for p in run.glob('*.json')})
   for folder in ('diagnostics','cases'):
    for item in (run/folder).glob('*'):
     if item.is_dir():files.update({'evaluation/'+folder+'/'+item.name+'/'+n:p for n,p in ProductionHooks.output_files(None,item).items()})
   with bounded(min(300,remaining-300)):
    archive=archive_files(base/'CLOSED_FAILURE.tar',files)
    with complete_unit(boundary,closeout=True):proof=boundary.controlled.objects.put(archive,'b1eval_failure_'+config['notebook_uuid'],config['runtime_limits']['max_result_archive_bytes'],closeout=True)
   atomic(base/'FAILURE_PROVIDER.json',proof);failure=True
  except Exception as exc:atomic(base/'FAILURE_PUBLICATION_UNKNOWN.json',dict(error_type=type(exc).__name__,automatic_replay=False))
 final=dict({k:config[k] for k in ('task_id','owner_thread','endpoint','notebook_uuid','source_packet_sha256')},
  status=('B1_EVALUATION_CLOSED_PROVIDER_FAILURE' if failure else 'B1_EVALUATION_CLOSED_PROVIDER_RESULT') if proof else 'B1_EVALUATION_CLOSED_OUTPUT_UNRESOLVED',
  child_exit=ended,child_owner=owner,provider=proof,
  entry_exit_code=code,release_eligible=False,automatic_replay=False)
 atomic(base/'FINAL.json',final)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--config-sha',required=True);a=p.parse_args();run(a.base,a.config_sha)
