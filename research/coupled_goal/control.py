import sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.angular_supervision.runtime import wait_resource,Paused
from . import config,runner

def check_resume(manual=False):
 s=shared.status(config.RUN)
 if s['status']=='COMPLETE':raise ValueError('completed N29 cannot resume')
 if any(s[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('N29 owner alive')
 if (common.ROOT/'STOP').exists():raise ValueError('global STOP retained')
 child=config.RUN/'evaluation'
 if (child/'STOP').exists() or (child/'PAUSE_REQUEST.json').exists():
  if not manual:raise ValueError('manual pause retained')
  cycle_control.resume(child,note='explicit N29 Resume BAT')

def dispatch(run,note):
 import psutil
 run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
 p=spawn_detached([sys.executable,'-u','-B','-m','research.coupled_goal.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
 t={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)};common.write_json(run/'DISPATCH.json',t)
 deadline=time.monotonic()+30
 while time.monotonic()<deadline:
  if common.owner_alive(run):print({'status':'WORKER_ACKNOWLEDGED',**t});return
  if p.poll() is not None:raise ValueError('N29 worker exited; inspect '+str(log))
  time.sleep(.2)
 print({'status':'PROCESS_ALIVE_PENDING_ADMISSION',**t})

def worker(cfg,run,note):
 run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json');child=run/'evaluation'
 def save(status,**kw):state.update(status=status,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
 try:
  with common.worker_session(run,stage='N29 supervisor'):
   config.validate(cfg);save('WAITING_RESOURCE',current_stage='bank',current_run=str(run/'bank'),last_error=None);wait_resource(run);save('RUNNING')
   if 'bank' not in state['stages']:
    with common.worker_session(run/'bank',stage='N29 genuine coupled cut bank',device='cuda'):runner.bank(cfg,run/'bank')
    state['stages']['bank']={'status':'COMPLETE','run':str(run/'bank'),'sha256':common.sha256_file(run/'bank/RESULT.json')};save('RUNNING')
   save('WAITING_RESOURCE',current_stage='evaluation',current_run=str(child),last_error=None);wait_resource(run);save('RUNNING')
   if 'evaluation' not in state['stages']:
    with common.worker_session(child,stage='N29 DDPM100 coupled reference',device='cuda'):runner.evaluate(cfg,child)
    state['stages']['evaluation']={'status':'COMPLETE','run':str(child),'sha256':common.sha256_file(child/'RESULT.json')}
   common.write_json(run/'RESULT.json',common.read_json(child/'RESULT.json'));save('COMPLETE',result_sha256=common.sha256_file(run/'RESULT.json'),completed_utc=common.now_utc())
 except Paused:save('PAUSED',pause_reason='manual STOP; elapsed time advisory')
 except BaseException as exc:
  if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):save('PAUSED',pause_reason=str(exc))
  else:save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise

def main(argv=None):
 args=list(sys.argv[1:] if argv is None else argv);manual='--manual-resume' in args;args=[a for a in args if a!='--manual-resume']
 if args and args[0]=='resume':check_resume(manual)
 if args and args[0]=='monitor':
  from . import monitor;return monitor.main(['--run',str(config.RUN)]+(['--once'] if '--once' in args else []))
 shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker;shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s)
 return shared.main(args)
if __name__=='__main__':raise SystemExit(main())
