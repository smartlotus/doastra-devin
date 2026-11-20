from copy import deepcopy
from pathlib import Path
import sys,time
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.angular_supervision.runtime import wait_resource,Paused
from research.local_policy_edit import evaluation as original_evaluation
from . import config,model


def execute(cfg,run,**kw):
    original_evaluation.model.Server=model.Server
    original_evaluation.config.decide=config.decide
    return original_evaluation.execute(cfg,run,**kw)


def dispatch(run,note):
    import psutil
    log=Path(run)/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.local_policy_edit_v2.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    common.write_json(Path(run)/'DISPATCH.json',{'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)})
    print({'status':'DISPATCHED','pid':p.pid,'run':str(run)})


def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
    def save(status,**kw):state.update(status=status,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        config.validate(cfg)
        with common.worker_session(run,stage='nonblended/support method supervisor'):
            save('WAITING_RESOURCE',current_stage='evaluation',current_run=str(run/'evaluation'),last_error=None);wait_resource(run);save('RUNNING')
            with common.worker_session(run/'evaluation',stage='fixed support/amplitude method comparison',device='cuda'):value=execute(cfg,run/'evaluation')
            state['stages']={'evaluation':{'status':'COMPLETE','run':str(run/'evaluation'),'sha256':common.sha256_file(run/'evaluation/RESULT.json')}}
            common.write_json(run/'RESULT.json',{'status':'COMPLETE','contract_digest':cfg['digest'],'reading':value['reading'],'episodes':18,'teacher_action_queries':0,'optimizer_updates':0})
            save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused as e:save('PAUSED',pause_reason=str(e))
    except BaseException as e:
        if isinstance(e,SystemExit) and str(e).startswith('STOP present:'):save('PAUSED',pause_reason=str(e))
        else:save('FAILED',last_error=f'{type(e).__name__}: {e}');raise


def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='compile':
        from .compile import main as compile_bank
        compile_bank();return 0
    if args and args[0]=='rehearsal':
        from .rehearsal import main as native
        native();return 0
    if args and args[0]=='audit':
        from research.local_policy_edit import audit as original_audit
        original_audit.config=config;original_audit.Patch=model.Patch;original_audit.main();return 0
    if args and args[0]=='monitor':
        from research.p1_closeout import monitor
        return monitor.main(['--run',str(config.RUN)]+(['--once'] if '--once' in args else []))
    if args and args[0]=='resume':
        state=shared.status(config.RUN)
        if state['status']=='COMPLETE' or any(state[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('completed/live follow-up retained')
        if (config.ROOT/'STOP').exists():raise ValueError('global manualSTOP retained')
        for p in (config.RUN,config.RUN/'evaluation'):
            if (p/'STOP').exists() or (p/'PAUSE_REQUEST.json').exists():cycle_control.resume(p,note='Explicit exact follow-up resume')
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker
    shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s)
    return shared.main(args)


if __name__=='__main__':raise SystemExit(main())
