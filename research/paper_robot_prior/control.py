import sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.angular_supervision.runtime import wait_resource,Paused
from . import config,runner,data


def dispatch(run,note):
    import psutil
    log=Path(run)/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.paper_robot_prior.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    common.write_json(Path(run)/'DISPATCH.json',{'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)})
    print({'status':'DISPATCHED','pid':p.pid,'run':str(run),'log':str(log)})


def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json');state.setdefault('stages',{})
    def save(status,**v):state.update(status=status,**v);common.write_json(run/'PIPELINE_STATE.json',state)
    stages=[]
    for seed in cfg['train_seeds']:
        train_run=run/'training'/str(seed)
        stages += [(f'train{seed}',train_run,lambda path,seed=seed:runner.train(cfg,path,seed)),
                   (f'eval{seed}',run/'evaluation'/str(seed),lambda path,seed=seed,tr=train_run:runner.evaluate(cfg,path,seed,tr)),
                   (f'cost{seed}',run/'cost'/str(seed),lambda path,tr=train_run:runner.cost(cfg,path,tr))]
    try:
        config.validate(cfg)
        with common.worker_session(run,stage='R3M supervisor'):
            for name,path,fn in stages:
                old=state['stages'].get(name)
                if old:
                    if common.sha256_file(path/'RESULT.json')!=old['sha256']:raise ValueError('R3M committed stage drift')
                    continue
                save('WAITING_RESOURCE',current_stage=name,current_run=str(path),last_error=None);wait_resource(run);save('RUNNING')
                with common.worker_session(path,stage='R3M '+name,device='cuda'):
                    value=fn(path)
                if value is None:raise Paused('R3M training paused at committed checkpoint')
                state['stages'][name]={'status':'COMPLETE','run':str(path),'sha256':common.sha256_file(path/'RESULT.json')};save('RUNNING')
            common.write_json(run/'RESULT.json',{'status':'COMPLETE','stages':state['stages'],'contract_digest':cfg['digest'],'teacher_queries':0})
            save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused as e:save('PAUSED',pause_reason=str(e))
    except BaseException as e:
        if isinstance(e,SystemExit) and str(e).startswith('STOP present:'):save('PAUSED',pause_reason=str(e))
        else:save('FAILED',last_error=f'{type(e).__name__}: {e}');raise


def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='rehearsal':
        from .rehearsal import main as native
        return native()
    if args and args[0]=='monitor':
        from research.p1_closeout import monitor
        original=monitor.snapshot
        monitor.snapshot=lambda run:original(run).replace('P1 research and paper closeout','Frozen R3M publication comparison')
        return monitor.main(['--run',str(config.RUN)]+(['--once'] if '--once' in args else []))
    if args and args[0]=='resume':
        s=shared.status(config.RUN)
        if s['status']=='COMPLETE' or any(s[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('completed/live R3M cannot resume')
        if (config.ROOT/'STOP').exists():raise ValueError('global STOP retained')
        if (config.RUN/'STOP').exists() or (config.RUN/'PAUSE_REQUEST.json').exists():cycle_control.resume(config.RUN,note='Explicit R3M Resume')
        for p in [config.RUN/'training'/str(s) for s in (6101,6102)]+[config.RUN/'evaluation'/str(s) for s in (6101,6102)]+[config.RUN/'cost'/str(s) for s in (6101,6102)]:
            if (p/'STOP').exists() or (p/'PAUSE_REQUEST.json').exists():cycle_control.resume(p,note='Explicit exact R3M stage Resume')
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker
    shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s)
    return shared.main(args)


if __name__=='__main__':raise SystemExit(main())
