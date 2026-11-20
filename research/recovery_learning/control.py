import sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from .runtime import wait_resource,Paused
from . import config,features,training,evaluation

def dispatch(run,note):
 import psutil
 run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True);p=spawn_detached([sys.executable,'-u','-B','-m','research.recovery_learning.control','run','--run',str(run),'--user-note',note],config.ROOT,log);t={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)};common.write_json(run/'DISPATCH.json',t)
 deadline=time.monotonic()+30
 while time.monotonic()<deadline:
  if common.owner_alive(run):print({'status':'WORKER_ACKNOWLEDGED',**t});return
  if p.poll() is not None:raise ValueError('N33 worker exited; inspect '+str(log))
  time.sleep(.2)
 print({'status':'PROCESS_ALIVE_PENDING_ADMISSION',**t})
def worker(c,run,note):
 run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
 def save(s,**kw):state.update(status=s,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
 try:
  with common.worker_session(run,stage='N33 supervisor'):
   config.validate(c)
   stages=[('features',run/'features',lambda p:features.execute(c,p))]+[(m,run/'training'/m,lambda p,m=m:training.train(c,p,int(m.split('_')[1]),m.split('_')[0])) for m in c['models']]+[('evaluation',run/'evaluation',lambda p:evaluation.execute(c,p))]
   for name,path,fn in stages:
    if name in state['stages']:
     if common.sha256_file(path/'RESULT.json')!=state['stages'][name]['sha256']:raise ValueError('committed N33 stage drift')
     continue
    save('WAITING_RESOURCE',current_stage=name,current_run=str(path));wait_resource(run);save('RUNNING')
    with common.worker_session(path,stage='N33 '+name,device='cuda'):fn(path)
    state['stages'][name]={'status':'COMPLETE','run':str(path),'sha256':common.sha256_file(path/'RESULT.json')};save('RUNNING')
   common.write_json(run/'RESULT.json',common.read_json(run/'evaluation/RESULT.json'));save('COMPLETE',result_sha256=common.sha256_file(run/'RESULT.json'),completed_utc=common.now_utc())
 except Paused:save('PAUSED')
 except BaseException as e:
  if isinstance(e,SystemExit) and str(e).startswith('STOP present:'):save('PAUSED',pause_reason=str(e))
  else:save('FAILED',last_error=f'{type(e).__name__}: {e}');raise

def check_resume(manual=False):
 state=shared.status(config.RUN)
 if state['status']=='COMPLETE':raise ValueError('completed N33 cannot resume')
 if any(state[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('N33 owner alive')
 if (common.ROOT/'STOP').exists():raise ValueError('global STOP retained')
 paths=[config.RUN,config.RUN/'features',config.RUN/'evaluation',*[config.RUN/'training'/m for m in ('control_6101','candidate_6101','candidate_6102','control_6102')]]
 for path in paths:
  if (path/'BUDGET_EXHAUSTED.json').exists():raise ValueError('scientific refusal retained')
  if ((path/'STOP').exists() or (path/'PAUSE_REQUEST.json').exists()) and not manual:raise ValueError('manual pause retained')
 for path in paths[1:]:
  if (path/'STOP').exists() or (path/'PAUSE_REQUEST.json').exists():cycle_control.resume(path,note='explicit N33 Resume BAT')
def main(argv=None):
 args=list(sys.argv[1:] if argv is None else argv);manual='--manual-resume' in args;args=[a for a in args if a!='--manual-resume']
 if args and args[0]=='resume':check_resume(manual)
 if args and args[0]=='audit':
  from . import audit;return audit.main()
 if args and args[0]=='monitor':
  from . import monitor;return monitor.main(['--run',str(config.RUN)]+(['--once'] if '--once' in args else []))
 shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker;shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s);return shared.main(args)
if __name__=='__main__':raise SystemExit(main())
