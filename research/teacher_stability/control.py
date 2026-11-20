"""N16 reuses detached mainline dispatch and original project ownership/control."""
import json,sys,time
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
    p=spawn_detached([sys.executable,'-u','-B','-m','research.teacher_stability.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    token={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)};common.write_json(run/'DISPATCH.json',token)
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        if common.owner_alive(run):print(json.dumps({'status':'WORKER_ACKNOWLEDGED',**token}));return
        if p.poll() is not None:raise ValueError(f'N16 worker exited {p.returncode}; see {log}')
        time.sleep(.2)
    print(json.dumps({'status':'PROCESS_ALIVE_WAITING_ADMISSION',**token}))

def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
    if state['contract_digest']!=cfg['digest']:raise ValueError('N16 parent mismatch')
    def save(status,**kw):state.update(status=status,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        with common.worker_session(run,stage='N16 supervisor'):
            config.validate(cfg);save('WAITING_RESOURCE',current_stage='evaluation',current_run=str(run/'evaluation'));wait_for_lab(run)
            save('RUNNING')
            with common.worker_session(run/'evaluation',stage='N16 exact late pairing',device='cuda'):
                result=runner.execute(cfg,run/'evaluation')
            common.write_json(run/'RESULT.json',result)
            state['stages']['evaluation']={'status':'COMPLETE','run':str(run/'evaluation'),'sha256':common.sha256_file(run/'evaluation/RESULT.json')}
            save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused:save('BUDGET_EXHAUSTED' if (run/'evaluation/BUDGET_EXHAUSTED.json').exists() else 'PAUSED')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):save('PAUSED');return
        save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='monitor':
        from research.p1_closeout import monitor
        original=monitor.snapshot
        def snapshot(run):
            ledger=monitor.read(Path(run)/'evaluation/teacher_query_ledger.json')
            return original(run).replace('P1 research and paper closeout','N16 教师固定输入稳定性 / 只读')+f"\nTeacher calls: {ledger.get('attempted_calls',0)}/9"
        monitor.snapshot=snapshot
        try:return monitor.main(['--run',str(config.RUN)]+args[1:])
        finally:monitor.snapshot=original
    if args and args[0]=='resume':
        current=shared.status(config.RUN)
        if any(current[k] for k in ('owner_alive','dispatch_alive','launcher_alive')) or common.owner_alive(config.RUN/'evaluation'):raise ValueError('N16 owner still alive')
        child=config.RUN/'evaluation'
        if (child/'BUDGET_EXHAUSTED.json').exists():raise ValueError('N16 original budget exhausted')
        if (child/'PAUSE_REQUEST.json').exists() or (child/'STOP').exists():cycle_control.resume(child,note='explicit exact N16 resume')
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker
    shared.write_state=lambda run,state:common.write_json(Path(run)/'PIPELINE_STATE.json',state)
    return shared.main(args)

if __name__=='__main__':raise SystemExit(main())
