import argparse,json,subprocess,sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.followup_suite.resources import wait_for_lab
from research.p1_closeout.runtime import Paused,progress
from . import config,probe

def dispatch(run,note):
    import psutil
    run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.perception_lifecycle.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    token={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)};common.write_json(run/'DISPATCH.json',token)
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        if common.owner_alive(run):print(json.dumps({'status':'WORKER_ACKNOWLEDGED',**token}));return
        if p.poll() is not None:raise ValueError(f'N9 worker exited {p.returncode}; see {log}')
        time.sleep(.2)
    print(json.dumps({'status':'PROCESS_ALIVE_WAITING_ADMISSION',**token}))

def supervisor(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
    if state['contract_digest']!=cfg['digest']:raise ValueError('N9 parent identity mismatch')
    def save(status,**kw):state.update(status=status,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        with common.worker_session(run,stage='N9 lifecycle supervisor'):
            config.validate(cfg)
            for arm in cfg['arms']:
                child=run/arm;result=child/'RESULT.json';previous=state['stages'].get(arm)
                if previous and previous['status']=='COMPLETE':
                    if common.sha256_file(result)!=previous['sha256']:raise ValueError('completed N9 arm drift')
                    continue
                if (run/'STOP').exists():save('PAUSED');return
                child.mkdir(parents=True,exist_ok=True);log=run/'logs'/f'{arm}.log';log.parent.mkdir(parents=True,exist_ok=True)
                with log.open('ab') as stream:
                    process=subprocess.Popen([sys.executable,'-u','-B','-m','research.perception_lifecycle.control','arm','--name',arm,'--user-note',note],
                        cwd=config.ROOT,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                    state['stages'][arm]={'status':'RUNNING','run':str(child),'log':str(log)}
                    save('RUNNING',current_stage=arm,current_run=str(child),child_pid=process.pid)
                    while process.poll() is None:
                        progress(run,arm,current_run=str(child),child_pid=process.pid)
                        time.sleep(.5)
                if (child/'BUDGET_EXHAUSTED.json').exists():save('BUDGET_EXHAUSTED');return
                if (run/'STOP').exists() or (child/'PAUSE_REQUEST.json').exists():save('PAUSED');return
                if process.returncode or not result.exists():save('FAILED',last_error=f'{arm}: exit {process.returncode}; see {log}');return
                if common.read_json(result)['contract_digest']!=cfg['digest']:raise ValueError('N9 arm identity mismatch')
                state['stages'][arm].update(status='COMPLETE',sha256=common.sha256_file(result));save('RUNNING')
            results={a:common.read_json(run/a/'RESULT.json') for a in cfg['arms']};reading=config.decide(cfg,results)
            common.write_json(run/'RESULT.json',{'status':'COMPLETE','contract_digest':cfg['digest'],'reading':reading,'arms':results,
                'observations':18,'policy_actions':0,'teacher_action_queries':0,'scope':cfg['scope']})
            save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused:save('PAUSED')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):save('PAUSED');return
        save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise

def arm_worker(arm):
    cfg=config.load();config.validate(cfg)
    if arm not in cfg['arms']:raise ValueError('unregistered lifecycle arm')
    run=config.RUN/arm
    with common.worker_session(run,stage='N9 resource admission'):
        wait_for_lab(run)
    with common.worker_session(run,stage='N9 '+arm,device='cuda'):
        try:probe.execute(cfg,run,arm)
        except Paused:return

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='arm':
        parser=argparse.ArgumentParser();parser.add_argument('command');parser.add_argument('--name',required=True);parser.add_argument('--user-note',required=True)
        a=parser.parse_args(args);arm_worker(a.name);return 0
    if args and args[0]=='monitor':
        from . import monitor;return monitor.main(args[1:])
    if args and args[0]=='resume':
        current=shared.status(config.RUN)
        if any(current[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('N9 still has live owner')
        for arm in config.ARMS:
            child=config.RUN/arm
            if common.owner_alive(child):raise ValueError('N9 child still alive')
            if (child/'BUDGET_EXHAUSTED.json').exists():raise ValueError('N9 original budget exhausted')
            if (child/'PAUSE_REQUEST.json').exists():cycle_control.resume(child,note='exact N9 authorized resume')
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=supervisor
    shared.write_state=lambda run,state:common.write_json(Path(run)/'PIPELINE_STATE.json',state)
    return shared.main(args)

if __name__=='__main__':raise SystemExit(main())
