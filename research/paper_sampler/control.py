import argparse
import sys
import time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.angular_supervision.runtime import wait_resource,Paused
from . import config,runner


def dispatch(run,note):
    import psutil
    log=Path(run)/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.paper_sampler.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    common.write_json(Path(run)/'DISPATCH.json',{'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)})
    print({'status':'DISPATCHED','pid':p.pid,'run':str(run),'log':str(log)})


def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
    def save(status,**fields):state.update(status=status,current_stage='sampler',current_run=str(run),**fields);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        config.validate(cfg)
        with common.worker_session(run/'supervisor',stage='paper DDIM25 resource admission'):
            save('WAITING_RESOURCE');wait_resource(run)
            with common.worker_session(run,stage='paper DDIM25 supplementary evaluation',device='cuda'):
                save('RUNNING');runner.execute(cfg,run)
                save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused as e:save('PAUSED',pause_reason=str(e))
    except BaseException as e:
        if isinstance(e,SystemExit) and str(e).startswith('STOP present:'):save('PAUSED',pause_reason=str(e))
        else:save('FAILED',last_error=f'{type(e).__name__}: {e}');raise


def monitor_snapshot(run):
    from research.p1_closeout.monitor import read
    from scripts.rbc_monitor import gpu_line
    run=Path(run);s=shared.status(run);hb=read(run/'heartbeat.json');ledger=read(run/'teacher_query_ledger.json')
    completed=len(list((run/'units/evaluation').glob('*.json')))
    return '\n'.join(['P1 supplementary DDIM25 teacher | read-only; Q closes',str(run),
        f"State: {s['status']} | worker alive: {s['owner_alive']} | dispatcher alive: {s['dispatch_alive']}",
        f'Committed episodes: {completed}/100 | attempted calls: {ledger.get("attempted",0)}/17011',
        f'Current: {hb.get("stage","--")} | reset {hb.get("seed","--")} | step {hb.get("episode_step","--")}',
        f'Heartbeat: {hb.get("updated_utc","--")} | pause: {"requested; current episode finishes" if runner.stopped(run) else "not requested"}',
        f'Elapsed estimate is advisory; fixed work counts and manual STOP are hard.',
        f'Error: {s.get("last_error","--")}',gpu_line()])


def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='monitor':
        from research.p1_closeout import monitor
        monitor.snapshot=monitor_snapshot
        return monitor.main(['--run',str(config.RUN)]+(['--once'] if '--once' in args else []))
    if args and args[0]=='rehearsal':
        from .rehearsal import main as native
        return native(repair='--repair' in args)
    if args and args[0]=='resume':
        s=shared.status(config.RUN)
        if s['status']=='COMPLETE' or any(s[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):
            raise ValueError('completed or live sampler cannot resume')
        if (config.ROOT/'STOP').exists():raise ValueError('global STOP retained')
        if (config.RUN/'BUDGET_EXHAUSTED.json').exists():raise ValueError('scientific attempted-call budget exhausted')
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker
    return shared.main(args)


if __name__=='__main__':raise SystemExit(main())
