import sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.followup_suite.resources import wait_for_lab
from research.p1_closeout.runtime import Paused
from . import config,runner

def dispatch(run,note):
    import psutil
    run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.terminal_development.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    d={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)};common.write_json(run/'DISPATCH.json',d);print(d)

def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json');active=None
    def save(s,**kw):state.update(status=s,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        with common.worker_session(run,stage='N24 supervisor'):
            config.validate(cfg)
            for name,fn in (('pool',runner.materialize),('evaluation',runner.evaluate)):
                active=run/name
                if name in state['stages']:
                    if common.sha256_file(active/'RESULT.json')!=state['stages'][name]['sha256']:raise ValueError('completed stage drift')
                    continue
                save('WAITING_RESOURCE',current_stage=name,current_run=str(active),last_error=None);wait_for_lab(run);save('RUNNING')
                with common.worker_session(active,stage='N24 '+name,device='cuda'):fn(cfg,active)
                state['stages'][name]={'status':'COMPLETE','run':str(active),'sha256':common.sha256_file(active/'RESULT.json')};save('RUNNING')
            common.write_json(run/'RESULT.json',common.read_json(run/'evaluation/RESULT.json'))
            save('COMPLETE',result_sha256=common.sha256_file(run/'RESULT.json'),completed_utc=common.now_utc())
    except Paused:save('BUDGET_EXHAUSTED' if active and (active/'BUDGET_EXHAUSTED.json').exists() else 'PAUSED')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):save('PAUSED')
        else:save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='resume':
        if common.owner_alive(config.RUN) or shared.dispatch_alive(config.RUN):raise ValueError('N24 owner alive')
        for name in ('pool','evaluation'):
            child=config.RUN/name
            if (child/'BUDGET_EXHAUSTED.json').exists():raise ValueError('original N24 cap exhausted')
            if (child/'STOP').exists() or (child/'PAUSE_REQUEST.json').exists():cycle_control.resume(child,note='explicit N24 operator resume')
    if args and args[0]=='monitor':
        from research.p1_closeout import monitor
        snapshot=monitor.snapshot;monitor.snapshot=lambda path:snapshot(path).replace('P1 research and paper closeout','N24 unseen-state development evaluation')
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker;shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s)
    return shared.main(args)

if __name__=='__main__':raise SystemExit(main())
