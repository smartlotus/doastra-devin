import json,sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.followup_suite.resources import wait_for_lab
from research.p1_closeout.runtime import Paused
from . import config,features,training,evaluation

def dispatch(run,note):
 import psutil
 run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True);p=spawn_detached([sys.executable,'-u','-B','-m','research.masked_terminal_v2.control','run','--run',str(run),'--user-note',note],config.ROOT,log);common.write_json(run/'DISPATCH.json',{'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)})
def worker(cfg,run,note):
 run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
 def save(s,**kw):state.update(status=s,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
 try:
  with common.worker_session(run,stage='N20 repair supervisor'):
   config.validate(cfg);steps=[('features',run/'features',lambda p:features.execute(cfg,p))]+[(m,run/'training'/m,lambda p,m=m:training.train(cfg,p,int(m.split('_')[1]),m.split('_')[0])) for m in cfg['models']]+[('evaluation',run/'evaluation',lambda p:evaluation.evaluate(cfg,p))]
   for name,path,fn in steps:
    if name in state.get('stages',{}):continue
    save('WAITING_RESOURCE',current_stage=name,current_run=str(path));wait_for_lab(run);save('RUNNING')
    with common.worker_session(path,stage='N20 '+name,device='cpu' if name=='features' else 'cuda'):fn(path)
    state['stages'][name]={'status':'COMPLETE','run':str(path),'sha256':common.sha256_file(path/'RESULT.json')};save('RUNNING')
   result=common.read_json(run/'evaluation/RESULT.json');common.write_json(run/'RESULT.json',result);save('COMPLETE',result_sha256=common.sha256_file(run/'RESULT.json'),completed_utc=common.now_utc())
 except Paused:save('PAUSED')
 except BaseException as exc:save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise
def main(argv=None):
 args=list(sys.argv[1:] if argv is None else argv);shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker;shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s);return shared.main(args)
if __name__=='__main__':raise SystemExit(main())


