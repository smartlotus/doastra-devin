"""Exact-run noise-removal controls using the existing owner/dispatcher protocol."""
import argparse
import sys
import time
from pathlib import Path
from research.skill_recovery import common, cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.angular_supervision.runtime import Paused, wait_resource
from . import config, runner


def dispatch(run, note):
    import psutil
    log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.chunk_mixture.control','run',
                     '--run',str(run),'--user-note',note],config.ROOT,log)
    common.write_json(run/'DISPATCH.json',{'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)})
    print({'status':'DISPATCHED','pid':p.pid,'run':str(run),'log':str(log)})


def worker(cfg,run):
    state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']=='COMPLETE' or state['contract_digest']!=cfg['digest']:raise ValueError('matching unfinished dispatch required')
    def save(status,**kw):state.update(status=status,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        config.validate(cfg)
        with common.worker_session(run,stage='G1 noise-removal supervisor'):
            save('WAITING_RESOURCE',current_stage='evaluation',current_run=str(run/'evaluation'),last_error=None)
            wait_resource(run);save('RUNNING')
            with common.worker_session(run/'evaluation',stage='G1 noise-removal NVIDIA evaluation',device='cuda'):
                result=runner.execute(cfg,run/'evaluation')
            save('AUDITING',current_stage='saved raw evidence')
            from .audit import audit
            proof=audit(cfg,run/'evaluation')
            common.write_json(config.REPORT/'RAW_AUDIT.json',proof)
            common.write_json(run/'RESULT.json',{'status':'COMPLETE','contract_digest':cfg['digest'],
                'episodes':result['episodes'],'reading':result['reading'],'effects':result['effects'],
                'optimizer_updates':0,'teacher_queries':0,'raw_audit_sha256':common.sha256_file(config.REPORT/'RAW_AUDIT.json')})
            state['stages']={'evaluation':{'status':'COMPLETE','run':str(run/'evaluation'),
                'sha256':common.sha256_file(run/'evaluation/RESULT.json')}}
            save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused as e:save('PAUSED',pause_reason=str(e))
    except BaseException as e:
        if isinstance(e,SystemExit) and str(e).startswith('STOP present:'):save('PAUSED',pause_reason=str(e))
        else:save('FAILED',last_error=f'{type(e).__name__}: {e}');raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['materialize','rehearsal','prepare','launch','pause','resume','status','monitor','run','audit','diagnose'])
    p.add_argument('--run',default=str(config.RUN));p.add_argument('--user-note');p.add_argument('--once',action='store_true')
    args=p.parse_args(argv);run=Path(args.run).resolve()
    if run!=config.RUN.resolve():raise ValueError('controls bind exact registered run')
    if args.action=='diagnose':
        from .diagnose_g1 import main as diagnose
        diagnose();return
    if args.action=='materialize':runner.materialize();return
    if args.action=='rehearsal':
        from .rehearsal import main as native
        native();return
    if args.action=='prepare':print({'status':'PREPARED_NOT_LAUNCHED','digest':config.prepare()['digest']});return
    if args.action=='status':print(shared.status(run));return
    if args.action=='monitor':
        from research.p1_closeout import monitor
        snapshot=monitor.snapshot
        monitor.snapshot=lambda r:snapshot(r).replace('P1 research and paper closeout','G1 noise removal / 80 episodes / zero training')
        return monitor.main(['--run',str(run)]+(['--once'] if args.once else []))
    if args.action=='pause':
        if shared.status(run)['status'] in ('COMPLETE','PREPARED_NOT_LAUNCHED'):raise ValueError('no unfinished run to pause')
        print(cycle_control.request_pause(run,note='User requested G1 noise-removal pause'));return
    cfg=config.load();config.validate(cfg)
    if args.action=='audit':
        if common.owner_alive(run) or shared.dispatch_alive(run):raise ValueError('live owner retained')
        from .audit import audit
        proof=audit(cfg,run/'evaluation');common.write_json(config.REPORT/'RAW_AUDIT.json',proof);print(proof);return
    if not args.user_note:raise ValueError('explicit user authorization note required')
    if args.action=='run':return worker(cfg,run)
    with common.worker_session(run/'control',stage='G1 exact dispatch reservation'):
        if args.action=='resume':
            state=shared.status(run)
            if state['status']=='COMPLETE' or any(state[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('completed/live run retained')
            if (config.ROOT/'STOP').exists():raise ValueError('global manual STOP retained')
            for path in (run,run/'evaluation'):
                if (path/'STOP').exists() or (path/'PAUSE_REQUEST.json').exists():cycle_control.resume(path,note=args.user_note)
        shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s)
        shared.start(cfg,run,args.action,args.user_note)
        try:dispatch(run,args.user_note)
        except BaseException as e:
            state=common.read_json(run/'PIPELINE_STATE.json');state.update(status='FAILED_DISPATCH',last_error=str(e))
            common.write_json(run/'PIPELINE_STATE.json',state);raise


if __name__=='__main__':main()
