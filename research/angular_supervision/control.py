import sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from . import config,features,training,evaluation,runtime


def children():
    return [config.RUN/'features',*[config.RUN/'training'/m for m in ('control_6101','candidate_6101','candidate_6102','control_6102')],config.RUN/'evaluation']


def check_resume(manual=False):
    state=shared.status(config.RUN)
    if state['status']=='COMPLETE':raise ValueError('completed N27 cannot be resumed')
    if state['owner_alive'] or state['dispatch_alive'] or state['launcher_alive']:raise ValueError('N27 owner/dispatcher/launcher alive')
    if (common.ROOT/'STOP').exists():raise ValueError('global project STOP retained')
    for child in [config.RUN,*children()]:
        if (child/'BUDGET_EXHAUSTED.json').exists():raise ValueError('scientific work budget refusal retained')
        if (child/'STOP').exists() or (child/'PAUSE_REQUEST.json').exists():
            if not manual:raise ValueError('manual pause retained; use explicit Resume BAT')
    for child in children():
        if (child/'STOP').exists() or (child/'PAUSE_REQUEST.json').exists():
            cycle_control.resume(child,note='explicit user Resume BAT for exact N27 child')


def dispatch(run,note):
    import psutil
    run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.angular_supervision.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    token={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)}
    common.write_json(run/'DISPATCH.json',token)
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        if common.owner_alive(run):print({'status':'WORKER_ACKNOWLEDGED',**token});return
        if p.poll() is not None:raise ValueError(f'N27 worker exited{p.returncode}; log:{log}')
        time.sleep(.2)
    print({'status':'PROCESS_ALIVE_PENDING_ADMISSION',**token})


def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json');active=None
    def save(status,**kwargs):
        state.update(status=status,**kwargs);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        with common.worker_session(run,stage='N27 supervisor'):
            config.validate(cfg)
            if cfg['elapsed_time_policy']!='advisory':raise ValueError('N27 time policy mismatch')
            stages=[('features',run/'features',lambda p:features.execute(cfg,p))]
            stages += [(m,run/'training'/m,lambda p,m=m:training.train(cfg,p,int(m.split('_')[1]),m.split('_')[0])) for m in cfg['models']]
            stages += [('evaluation',run/'evaluation',lambda p:evaluation.execute(cfg,p))]
            for name,path,fn in stages:
                active=path
                if name in state['stages']:
                    if common.sha256_file(path/'RESULT.json')!=state['stages'][name]['sha256']:raise ValueError('committed N27 stage changed')
                    continue
                save('WAITING_RESOURCE',current_stage=name,current_run=str(path),last_error=None)
                runtime.wait_resource(run);save('RUNNING')
                with common.worker_session(path,stage='N27 '+name,device='cuda'):fn(path)
                state['stages'][name]={'status':'COMPLETE','run':str(path),'sha256':common.sha256_file(path/'RESULT.json')}
                save('RUNNING')
            result=common.read_json(run/'evaluation/RESULT.json')
            result['training_results']={m:state['stages'][m] for m in cfg['models']}
            common.write_json(run/'RESULT.json',result)
            save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except runtime.Paused:save('PAUSED',pause_reason='manual STOP or committed safe boundary; time estimate is advisory')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):save('PAUSED',pause_reason=str(exc))
        else:save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise


def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    manual='--manual-resume' in args
    args=[a for a in args if a!='--manual-resume']
    if args and args[0]=='monitor':
        from . import monitor
        return monitor.main(['--run',str(config.RUN)]+(['--once'] if '--once' in args else []))
    if args and args[0]=='resume':check_resume(manual)
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker
    shared.write_state=lambda run,state:common.write_json(Path(run)/'PIPELINE_STATE.json',state)
    return shared.main(args)


if __name__=='__main__':raise SystemExit(main())
