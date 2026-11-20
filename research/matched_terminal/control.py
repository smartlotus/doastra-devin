import sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.followup_suite.resources import wait_for_lab
from research.p1_closeout.runtime import Paused
from . import config,qualification,training,evaluation

def dispatch(run,note):
    import psutil
    run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.matched_terminal.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    d={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)};common.write_json(run/'DISPATCH.json',d);print(d)

def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json');active=None
    def save(s,**kw):state.update(status=s,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        with common.worker_session(run,stage='N23 supervisor'):
            config.validate(cfg)
            stages=[('qualification',run/'features',lambda path:qualification.execute(cfg,path))]
            stages += [(f'candidate_{seed}',run/'training'/f'candidate_{seed}',lambda path,seed=seed:training.train(cfg,path,seed)) for seed in cfg['seeds']]
            stages += [('evaluation',run/'evaluation',lambda path:evaluation.execute(cfg,path))]
            for name,path,fn in stages:
                active=path
                if name in state['stages']:
                    if common.sha256_file(path/'RESULT.json')!=state['stages'][name]['sha256']:raise ValueError('completed stage drift')
                    continue
                save('WAITING_RESOURCE',current_stage=name,current_run=str(path),last_error=None)
                if name!='qualification':wait_for_lab(run)
                save('RUNNING')
                with common.worker_session(path,stage='N23 '+name,device='cpu' if name=='qualification' else 'cuda'):fn(path)
                state['stages'][name]={'status':'COMPLETE','run':str(path),'sha256':common.sha256_file(path/'RESULT.json')};save('RUNNING')
            common.write_json(run/'RESULT.json',common.read_json(run/'evaluation/RESULT.json'))
            save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused:save('BUDGET_EXHAUSTED' if active and (active/'BUDGET_EXHAUSTED.json').exists() else 'PAUSED')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):save('PAUSED')
        else:save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='resume':
        if common.owner_alive(config.RUN) or shared.dispatch_alive(config.RUN):raise ValueError('N23 owner alive')
        for child in [config.RUN/'features',config.RUN/'evaluation',*[config.RUN/'training'/f'candidate_{s}' for s in (6101,6102)]]:
            if (child/'BUDGET_EXHAUSTED.json').exists():raise ValueError('N23 original budget exhausted')
            if (child/'STOP').exists() or (child/'PAUSE_REQUEST.json').exists():cycle_control.resume(child,note='explicit N23 operator resume')
    if args and args[0]=='monitor':
        from research.p1_closeout import monitor
        snapshot=monitor.snapshot;monitor.snapshot=lambda path:snapshot(path).replace('P1 research and paper closeout','N23 matched terminal supervision')
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker;shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s)
    return shared.main(args)

if __name__=='__main__':raise SystemExit(main())
