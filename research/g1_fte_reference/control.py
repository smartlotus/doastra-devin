import argparse,sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.angular_supervision.runtime import Paused,wait_resource
from . import config,runner,audit

def dispatch(run,note):
    import psutil
    log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.g1_fte_reference.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    common.write_json(run/'DISPATCH.json',{'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)})
    print({'status':'DISPATCHED','pid':p.pid,'run':str(run),'log':str(log)})

def worker(cfg,run):
    state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']=='COMPLETE' or state['contract_digest']!=cfg['digest']:raise ValueError('unfinished matching dispatch required')
    def save(status,**v):state.update(status=status,**v);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        config.validate(cfg)
        with common.worker_session(run,stage='reference supervisor'):
            save('WAITING_RESOURCE',current_stage='evaluation',current_run=str(run/'evaluation'),last_error=None);wait_resource(run);save('RUNNING')
            with common.worker_session(run/'evaluation',stage='current-pool FTE reference',device='cuda'):result=runner.execute(cfg,run/'evaluation')
            save('AUDITING',current_stage='saved evidence');proof=audit.audit(cfg,run/'evaluation');common.write_json(config.REPORT/'RAW_AUDIT.json',proof)
            common.write_json(run/'RESULT.json',{'status':'COMPLETE','contract_digest':cfg['digest'],'episodes':result['episodes'],'effects':proof['effects'],'reading':proof['reading'],'raw_audit_sha256':common.sha256_file(config.REPORT/'RAW_AUDIT.json'),'optimizer_updates':0,'teacher_queries':0})
            state['stages']={'evaluation':{'status':'COMPLETE','run':str(run/'evaluation'),'sha256':common.sha256_file(run/'evaluation/RESULT.json')}}
            save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused as e:save('PAUSED',pause_reason=str(e))
    except BaseException as e:
        if isinstance(e,SystemExit) and str(e).startswith('STOP present:'):save('PAUSED',pause_reason=str(e))
        else:save('FAILED',last_error=f'{type(e).__name__}:{e}');raise

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('action',choices=['rehearsal','prepare','launch','resume','pause','status','monitor','run']);p.add_argument('--run',default=str(config.RUN));p.add_argument('--user-note');p.add_argument('--once',action='store_true');a=p.parse_args(argv);run=Path(a.run).resolve()
    if run!=config.RUN.resolve():raise ValueError('exact registered reference run only')
    if a.action=='rehearsal':
        from .rehearsal import main as native
        return native()
    if a.action=='prepare':print({'status':'PREPARED_NOT_LAUNCHED','digest':config.prepare()['digest']});return
    if a.action=='status':print(shared.status(run));return
    if a.action=='monitor':
        from research.p1_closeout import monitor
        original=monitor.snapshot;monitor.snapshot=lambda r:original(r).replace('P1 research and paper closeout','Current-pool FTE reference /40 episodes /zero training')
        return monitor.main(['--run',str(run)]+(['--once'] if a.once else []))
    if a.action=='pause':
        if shared.status(run)['status'] in ('COMPLETE','PREPARED_NOT_LAUNCHED'):raise ValueError('no unfinished reference run')
        print(cycle_control.request_pause(run,note='User requested exact reference pause'));return
    if not a.user_note:raise ValueError('explicit authorized reference action required')
    cfg=config.load();config.validate(cfg)
    if a.action=='run':return worker(cfg,run)
    with common.worker_session(run/'control',stage='exact reference dispatch reservation'):
        if a.action=='resume':
            s=shared.status(run)
            if s['status']=='COMPLETE' or any(s[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('completed/live reference retained')
            if (config.ROOT/'STOP').exists():raise ValueError('global STOP retained')
            for target in (run,run/'evaluation'):
                if (target/'STOP').exists() or (target/'PAUSE_REQUEST.json').exists():cycle_control.resume(target,note=a.user_note)
        shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s);shared.start(cfg,run,a.action,a.user_note);dispatch(run,a.user_note)

if __name__=='__main__':raise SystemExit(main())
