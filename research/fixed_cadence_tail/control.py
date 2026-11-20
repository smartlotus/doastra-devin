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
    process=spawn_detached([sys.executable,'-u','-B','-m','research.fixed_cadence_tail.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    token={'pid':process.pid,'created':psutil.Process(process.pid).create_time(),'log':str(log)}
    common.write_json(run/'DISPATCH.json',token);print({'status':'DISPATCHED',**token})

def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json');stage=run/'evaluation'
    def save(status,**fields):
        state.update(status=status,**fields);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        with common.worker_session(run,stage='N22 supervisor'):
            config.validate(cfg)
            save('WAITING_RESOURCE',current_stage='evaluation',current_run=str(stage));wait_for_lab(run)
            save('RUNNING',last_error=None)
            if 'evaluation' not in state['stages']:
                with common.worker_session(stage,stage='N22 eight paired episodes',device='cuda'):runner.execute(cfg,stage)
                state['stages']['evaluation']={'status':'COMPLETE','run':str(stage),'sha256':common.sha256_file(stage/'RESULT.json')}
            result=common.read_json(stage/'RESULT.json');common.write_json(run/'RESULT.json',result)
            save('COMPLETE',result_sha256=common.sha256_file(run/'RESULT.json'),completed_utc=common.now_utc())
    except Paused:
        save('BUDGET_EXHAUSTED' if (stage/'BUDGET_EXHAUSTED.json').exists() else 'PAUSED')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):save('PAUSED')
        else:save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='resume':
        if common.owner_alive(config.RUN) or shared.dispatch_alive(config.RUN):raise ValueError('live N22 owner; do not resume')
        if (config.RUN/'evaluation/BUDGET_EXHAUSTED.json').exists():raise ValueError('original child cap exhausted; exact run retained')
        # This command is explicit manual resume. Observation never invokes it.
        child=config.RUN/'evaluation'
        if (child/'STOP').exists() or (child/'PAUSE_REQUEST.json').exists():
            cycle_control.resume(child,note='explicit N22 operator resume')
    if args and args[0]=='monitor':
        from research.p1_closeout import monitor
        snapshot=monitor.snapshot
        monitor.snapshot=lambda path:snapshot(path).replace('P1 research and paper closeout','N22 fixed-cadence tail')
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker
    shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s)
    return shared.main(args)

if __name__=='__main__':raise SystemExit(main())
