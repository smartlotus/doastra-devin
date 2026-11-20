import json,sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached,update_progress
from research.followup_suite.resources import wait_for_lab
from research.p1_closeout.runtime import Paused
from . import config,training,evaluate

def dispatch(run,note):
    import psutil
    run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.matched_execution_loss.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    token={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)};common.write_json(run/'DISPATCH.json',token)
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        if common.owner_alive(run):print(json.dumps({'status':'WORKER_ACKNOWLEDGED',**token}));return
        if p.poll() is not None:raise ValueError(f'N11 worker exited {p.returncode}; see {log}')
        time.sleep(.2)
    print(json.dumps({'status':'PROCESS_ALIVE_WAITING_ADMISSION',**token}))

def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
    if state['contract_digest']!=cfg['digest']:raise ValueError('N11 parent identity mismatch')
    def save(status,**kw):state.update(status=status,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        with common.worker_session(run,stage='N11 matched initialization supervisor'):
            stages=[(f'train_{s}',run/'training'/f'candidate_{s}') for s in cfg['seeds']]+[('evaluation',run/'evaluation')]
            for name,child in stages:
                config.validate(cfg);prior=state['stages'].get(name)
                if prior and prior['status']=='COMPLETE':
                    if common.sha256_file(child/'RESULT.json')!=prior['sha256']:raise ValueError('N11 committed stage drift')
                    continue
                save('WAITING_RESOURCE',current_stage=name,current_run=str(run));update_progress(run,name,resource_wait='shared GPU/render admission')
                wait_for_lab(run);save('RUNNING')
                with common.worker_session(child,stage='N11 '+name,device='cuda'):
                    if name=='evaluation':result=evaluate.execute(cfg,child)
                    else:
                        callback=lambda **details:update_progress(run,name,**details)
                        result=training.train(cfg,child,int(name.split('_')[1]),callback)
                state['stages'][name]={'status':'COMPLETE','run':str(child),'sha256':common.sha256_file(child/'RESULT.json')};save('RUNNING')
            result=common.read_json(run/'evaluation/RESULT.json')
            result['candidate_trainings']={str(s):common.read_json(run/'training'/f'candidate_{s}'/'RESULT.json') for s in cfg['seeds']}
            if sum(item['updates'] for item in result['candidate_trainings'].values())!=cfg['new_training_updates']:raise ValueError('N11 training count mismatch')
            common.write_json(run/'RESULT.json',result);save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused:save('BUDGET_EXHAUSTED' if any(run.rglob('BUDGET_EXHAUSTED.json')) else 'PAUSED')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):save('PAUSED');return
        save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='monitor':
        from . import monitor;return monitor.main(args[1:])
    if args and args[0]=='resume':
        current=shared.status(config.RUN)
        if any(current[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('N11 live owner')
        if any(config.RUN.rglob('BUDGET_EXHAUSTED.json')):raise ValueError('N11 original budget exhausted')
        for receipt in config.RUN.rglob('PAUSE_REQUEST.json'):
            if receipt.parent!=config.RUN:cycle_control.resume(receipt.parent,note='authorized exact N11 resume')
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker
    shared.write_state=lambda run,state:common.write_json(Path(run)/'PIPELINE_STATE.json',state)
    return shared.main(args)

if __name__=='__main__':raise SystemExit(main())
