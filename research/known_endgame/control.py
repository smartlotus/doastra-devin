import json,sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.followup_suite.resources import wait_for_lab
from research.p1_closeout.runtime import Paused
from . import config,compute

def dispatch(run,note):
    import psutil
    run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.known_endgame.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    token={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)};common.write_json(run/'DISPATCH.json',token)
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        if common.owner_alive(run):print(json.dumps({'status':'WORKER_ACKNOWLEDGED',**token}));return
        if p.poll() is not None:raise ValueError(f'N18 worker exited {p.returncode}; see {log}')
        time.sleep(.2)
    print(json.dumps({'status':'PROCESS_ALIVE_WAITING_ADMISSION',**token}))

def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
    if state['contract_digest']!=cfg['digest']:raise ValueError('N18 parent identity mismatch')
    def save(status,**details):state.update(status=status,**details);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        with common.worker_session(run,stage='N18 known-state learning supervisor'):
            config.validate(cfg)
            stages=[('features',run/'features',lambda path:compute.features(cfg,path))]
            for model in cfg['models']:
                arm,seed=model.split('_');stages.append((model,run/'training'/model,lambda path,arm=arm,seed=int(seed):compute.train(cfg,path,seed,arm)))
            stages.append(('evaluation',run/'evaluation',lambda path:compute.evaluate(cfg,path)))
            for name,path,execute in stages:
                config.validate(cfg);item=state['stages'].get(name)
                if item and item['status']=='COMPLETE':
                    if common.sha256_file(path/'RESULT.json')!=item['sha256'] or common.read_json(path/'RESULT.json')['contract_digest']!=cfg['digest']:raise ValueError('N18 complete stage receipt drift')
                    continue
                save('WAITING_RESOURCE' if name!='features' else 'RUNNING',current_stage=name,current_run=str(path))
                if name!='features':wait_for_lab(run)
                save('RUNNING')
                with common.worker_session(path,stage='N18 '+name,device='cpu' if name=='features' else 'cuda'):execute(path)
                state['stages'][name]={'status':'COMPLETE','run':str(path),'sha256':common.sha256_file(path/'RESULT.json')};save('RUNNING')
            result=common.read_json(run/'evaluation/RESULT.json');result['new_training_updates']=len(cfg['models'])*cfg['train']['updates']
            common.write_json(run/'RESULT.json',result);save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused:save('BUDGET_EXHAUSTED' if any(run.rglob('BUDGET_EXHAUSTED.json')) else 'PAUSED')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):save('PAUSED');return
        save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='monitor':
        from research.p1_closeout import monitor
        original=monitor.snapshot;monitor.snapshot=lambda path:original(path).replace('P1 research and paper closeout','N18 已知收尾学习 / 只读')+'\nScientific teacher queries: 0'
        try:return monitor.main(['--run',str(config.RUN)]+args[1:])
        finally:monitor.snapshot=original
    if args and args[0]=='resume':
        current=shared.status(config.RUN)
        if any(current[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('N18 owner/dispatch/launcher still alive')
        if any(config.RUN.rglob('BUDGET_EXHAUSTED.json')):raise ValueError('N18 original stage budget exhausted')
        for path in config.RUN.rglob('PAUSE_REQUEST.json'):
            if path.parent!=config.RUN:cycle_control.resume(path.parent,note='explicit exact N18 resume')
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker
    shared.write_state=lambda run,state:common.write_json(Path(run)/'PIPELINE_STATE.json',state)
    return shared.main(args)

if __name__=='__main__':raise SystemExit(main())
