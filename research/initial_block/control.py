import sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.angular_supervision.runtime import wait_resource,Paused
from . import config,runner


def check_resume(manual=False):
    state=shared.status(config.RUN)
    if state['status']=='COMPLETE':raise ValueError('completed N28 cannot resume')
    if any(state[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('N28 owner alive')
    if (common.ROOT/'STOP').exists():raise ValueError('global STOP retained')
    for path in (config.RUN,config.RUN/'evaluation'):
        if (path/'BUDGET_EXHAUSTED.json').exists():raise ValueError('scientific refusal retained')
        if ((path/'STOP').exists() or (path/'PAUSE_REQUEST.json').exists()) and not manual:raise ValueError('manual pause retained')
    child=config.RUN/'evaluation'
    if (child/'STOP').exists() or (child/'PAUSE_REQUEST.json').exists():cycle_control.resume(child,note='explicit N28 Resume BAT')


def dispatch(run,note):
    import psutil
    run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.initial_block.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    token={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)};common.write_json(run/'DISPATCH.json',token)
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        if common.owner_alive(run):print({'status':'WORKER_ACKNOWLEDGED',**token});return
        if p.poll() is not None:raise ValueError('N28 worker exited; inspect '+str(log))
        time.sleep(.2)
    print({'status':'PROCESS_ALIVE_PENDING_ADMISSION',**token})


def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json');child=run/'evaluation'
    def save(status,**kw):state.update(status=status,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        with common.worker_session(run,stage='N28 supervisor'):
            config.validate(cfg);save('WAITING_RESOURCE',current_stage='evaluation',current_run=str(child),last_error=None)
            wait_resource(run);save('RUNNING')
            if 'evaluation' in state['stages']:
                if common.sha256_file(child/'RESULT.json')!=state['stages']['evaluation']['sha256']:raise ValueError('committed stage drift')
            else:
                with common.worker_session(child,stage='N28 initial-block diagnostic',device='cuda'):runner.execute(cfg,child)
                state['stages']['evaluation']={'status':'COMPLETE','run':str(child),'sha256':common.sha256_file(child/'RESULT.json')}
            common.write_json(run/'RESULT.json',common.read_json(child/'RESULT.json'))
            save('COMPLETE',result_sha256=common.sha256_file(run/'RESULT.json'),completed_utc=common.now_utc())
    except Paused:save('PAUSED',pause_reason='manual STOP; elapsed time advisory')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):save('PAUSED',pause_reason=str(exc))
        else:save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise


def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv);manual='--manual-resume' in args;args=[a for a in args if a!='--manual-resume']
    if args and args[0]=='monitor':
        from . import monitor
        return monitor.main(['--run',str(config.RUN)]+(['--once'] if '--once' in args else []))
    if args and args[0]=='resume':check_resume(manual)
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker;shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s)
    return shared.main(args)


if __name__=='__main__':raise SystemExit(main())
