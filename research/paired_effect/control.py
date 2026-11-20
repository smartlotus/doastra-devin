from pathlib import Path
import sys,time
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.angular_supervision.runtime import wait_resource,Budget,Paused
from . import config,train,evaluate


def dispatch(run,note):
    import psutil
    log=Path(run)/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.paired_effect.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    common.write_json(Path(run)/'DISPATCH.json',{'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)})
    print({'status':'DISPATCHED','pid':p.pid,'run':str(run)})


def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']=='COMPLETE' or state['contract_digest']!=cfg['digest']:raise ValueError('matching unfinished run required')
    def save(status,**kw):state.update(status=status,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        config.validate(cfg)
        with common.worker_session(run,stage='paired-effect supervisor'):
            budget=Budget(run,.5);budget.tick();save('WAITING_RESOURCE',last_error=None);wait_resource(run)
            for arm in cfg['arms']:
                budget.tick();child=run/arm;save('RUNNING',current_stage=arm,current_run=str(child))
                if (child/'RESULT.json').exists():
                    result=common.read_json(child/'RESULT.json')
                    if result['contract_digest']!=cfg['digest'] or result['updates']!=cfg['updates']:raise ValueError('committed arm drift')
                else:
                    with common.worker_session(child,stage=arm+' CUDA:0',device='cuda'):result=train.train(cfg,child,arm)
                state['stages'][arm]={'status':'COMPLETE','run':str(child),'sha256':common.sha256_file(child/'RESULT.json')}
                save('RUNNING')
            budget.tick();save('RUNNING',current_stage='evaluation',current_run=str(run))
            with common.worker_session(run/'evaluation',stage='paired-effect GPU evaluation',device='cuda'):result=evaluate.execute(cfg,run)
            common.write_json(run/'RESULT.json',{'status':'COMPLETE','contract_digest':cfg['digest'],'reading':result['reading'],
                'result_sha256':common.sha256_file(config.REPORT/'RESULT.json'),'optimizer_updates':2*cfg['updates'],'teacher_queries':0})
            save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused as e:save('PAUSED',pause_reason=str(e))
    except BaseException as e:
        if isinstance(e,SystemExit) and str(e).startswith('STOP present:'):save('PAUSED',pause_reason=str(e))
        else:save('FAILED',last_error=f'{type(e).__name__}: {e}');raise


def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='rehearsal':
        from .rehearsal import main as native
        native();return 0
    if args and args[0]=='audit':
        from .audit import main as audit
        audit();return 0
    if args and args[0]=='monitor':
        from research.p1_closeout import monitor
        original=monitor.snapshot
        monitor.snapshot=lambda r:original(r).replace('P1 research and paper closeout','Paired differential learning / NVIDIA RTX5060')
        return monitor.main(['--run',str(config.RUN)]+(['--once'] if '--once' in args else []))
    if args and args[0]=='resume':
        s=shared.status(config.RUN)
        if s['status']=='COMPLETE' or any(s[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('completed/live run retained')
        if (config.ROOT/'STOP').exists():raise ValueError('global STOP retained')
        for p in (config.RUN,*(config.RUN/a for a in ('pointwise','differential'))):
            if (p/'STOP').exists() or (p/'PAUSE_REQUEST.json').exists():cycle_control.resume(p,note='Explicit exact paired-effect resume')
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker
    shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s)
    return shared.main(args)


if __name__=='__main__':raise SystemExit(main())
