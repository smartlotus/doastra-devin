"""N8 controller: detached worker, scoped pause, exact-run resume, no downstream launch."""
import json, os, subprocess, sys, time
from pathlib import Path
from research.skill_recovery import common, cycle_control
from research.g2_diagnostic import control as shared
from research.p1_closeout.runtime import Paused
from research.followup_suite.resources import wait_for_lab
from . import config, training, compute

def status(run=None):
    run=Path(run or config.RUN); result=shared.status(run)
    result['run']=str(run)
    if result['status'] in ('RUNNING','WAITING_RESOURCE','READY') and not any(result[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):
        result['observed_status']='OWNER_EXITED_REQUIRES_REVIEW'
    result['episodes_committed']=len(list((run/'evaluation/units/evaluation').glob('*.json')))
    return result

def state_write(run,**values):
    path=Path(run)/'PIPELINE_STATE.json'; state=common.read_json(path); state.update(values)
    common.write_json(path,state); return state

def update_progress(run,stage,**details):
    # Replace stage-specific details instead of carrying old loss/episode fields into new stages.
    common.write_json(Path(run)/'heartbeat.json',{'status':'RUNNING','stage':stage,'updated_utc':common.now_utc(),**details})

def spawn_detached(args,cwd,log,*,env=None):
    """Detach using the same Windows job-breakaway path tested by the lifecycle fixture."""
    flags=(subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_BREAKAWAY_FROM_JOB) if os.name=='nt' else 0
    with Path(log).open('ab') as stream:
        return subprocess.Popen(args,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
            close_fds=True,creationflags=flags,start_new_session=os.name!='nt')

def dispatch(run,note):
    import psutil
    run=Path(run); log=run/'logs'/f'dispatch-{time.time_ns()}.log'; log.parent.mkdir(parents=True,exist_ok=True)
    args=[sys.executable,'-u','-B','-m','research.baseline_stability.control','run','--run',str(run),'--user-note',note]
    process=spawn_detached(args,config.ROOT,log)
    token={'pid':process.pid,'created':psutil.Process(process.pid).create_time(),'log':str(log)}
    common.write_json(run/'DISPATCH.json',token)
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        if common.owner_alive(run): print(json.dumps({'status':'WORKER_ACKNOWLEDGED',**token})); return
        if process.poll() is not None: raise ValueError(f'N8 worker exited {process.returncode}; see {log}')
        time.sleep(.2)
    print(json.dumps({'status':'PROCESS_ALIVE_WAITING_ADMISSION',**token}))

def _completed(run,name,child,expected_digest):
    state=common.read_json(Path(run)/'PIPELINE_STATE.json'); item=state.get('stages',{}).get(name)
    if not item or item['status']!='COMPLETE': return False
    path=Path(child)/'RESULT.json'
    if not path.exists() or common.sha256_file(path)!=item['sha256']: raise ValueError('committed stage receipt drift')
    if common.read_json(path)['contract_digest']!=expected_digest: raise ValueError('committed stage contract drift')
    return True

def supervisor(cfg,run,note):
    run=Path(run)
    if common.read_json(run/'PIPELINE_STATE.json')['contract_digest']!=cfg['digest']: raise ValueError('N8 run contract mismatch')
    try:
        with common.worker_session(run,stage='N8 supervisor'):
            from spatial.runtime import check_runtime
            check_runtime()
            config.validate(cfg)
            stages=[('audit',run/'audit','cpu')]+[(f'train_{s}',run/'training'/f'seeded_{s}','cuda') for s in cfg['seeds']]+[('evaluation',run/'evaluation','cuda')]
            for name,child,device in stages:
                config.validate(cfg)
                if _completed(run,name,child,cfg['digest']): continue
                if device=='cuda':
                    state_write(run,status='WAITING_RESOURCE',current_stage=name,current_run=str(child))
                    update_progress(run,name,resource_wait='Waiting for existing shared GPU/render admission')
                    wait_for_lab(run)
                state_write(run,status='RUNNING',current_stage=name,current_run=str(child))
                callback=lambda **details:update_progress(run,name,**details)
                with common.worker_session(child,stage='N8 '+name,device=device):
                    if name=='audit': result=compute.audit(cfg,child,callback)
                    elif name.startswith('train_'): result=training.train(cfg,child,int(name.split('_')[1]),callback,device=device)
                    else: result=compute.evaluate(cfg,child,callback,device=device)
                state=common.read_json(run/'PIPELINE_STATE.json')
                state['stages'][name]={'status':'COMPLETE','run':str(child),'sha256':common.sha256_file(child/'RESULT.json')}
                common.write_json(run/'PIPELINE_STATE.json',state)
            result=common.read_json(run/'evaluation/RESULT.json'); common.write_json(run/'RESULT.json',result)
            state_write(run,status='COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused:
        exhausted=any(run.rglob('BUDGET_EXHAUSTED.json'))
        state_write(run,status='BUDGET_EXHAUSTED' if exhausted else 'PAUSED')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):
            state_write(run,status='PAUSED'); return
        state_write(run,status='FAILED',last_error=f'{type(exc).__name__}: {exc}'); raise

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='monitor':
        from . import monitor
        return monitor.main(args[1:])
    if args and args[0]=='status': print(json.dumps(status(),ensure_ascii=False)); return 0
    if args and args[0]=='resume':
        cfg=config.load(); config.validate(cfg); current=status()
        if any(current[k] for k in ('owner_alive','dispatch_alive','launcher_alive')): raise ValueError('N8 worker/control is still alive')
        if not (config.RUN/'PIPELINE_STATE.json').exists(): raise ValueError('resume cannot create N8')
        if any(config.RUN.rglob('BUDGET_EXHAUSTED.json')): raise ValueError('budget exhausted; exact run retained, no extension')
        for path in config.RUN.rglob('PAUSE_REQUEST.json'):
            if path.parent!=config.RUN: cycle_control.resume(path.parent,note='manual N8 exact-run resume')
    shared.config=config; shared.dispatch=dispatch; shared.run_worker=supervisor
    shared.write_state=lambda run,state:common.write_json(Path(run)/'PIPELINE_STATE.json',state)
    return shared.main(args)

if __name__=='__main__': raise SystemExit(main())
