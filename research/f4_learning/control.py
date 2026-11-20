"""F4 exact-run controller. Controls are separate from the read-only monitor."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.followup_suite.resources import wait_for_lab
from research.p1_closeout.runtime import Paused
from . import config,dense_cache,evaluate,train

def status(run):
    run=Path(run); path=run/'PIPELINE_STATE.json'; state=common.read_json(path) if path.exists() else {'status':'PREPARED_NOT_LAUNCHED'}
    alive=common.owner_alive(run); dispatch=False
    token_path=run/'DISPATCH.json'
    if token_path.exists():
        try:
            import psutil; token=common.read_json(token_path); p=psutil.Process(int(token['pid'])); dispatch=abs(p.create_time()-float(token['created']))<.01
        except Exception: dispatch=False
    return dict(state,owner_alive=alive,dispatch_alive=dispatch)

def _state(run,**updates):
    path=Path(run)/'PIPELINE_STATE.json'; value=common.read_json(path); value.update(updates); common.write_json(path,value); return value

def _start(run,cfg,note,command):
    run=Path(run); path=run/'PIPELINE_STATE.json'
    if common.owner_alive(run): raise ValueError('F4 owner is already alive')
    if command=='launch':
        if path.exists(): raise ValueError('F4 run already reserved; use Resume or inspect Status')
        run.mkdir(parents=True,exist_ok=True); common.write_json(path,{'status':'READY','contract_digest':cfg['digest'],'stages':{},'user_authorization':note,'created_utc':common.now_utc()})
    else:
        if not path.exists(): raise ValueError('resume cannot create a new F4 run')
        state=common.read_json(path)
        if state['contract_digest']!=cfg['digest']: raise ValueError('F4 contract drift')
        if state['status']=='COMPLETE': raise ValueError('completed F4 run cannot be resumed')
        if (run/'BUDGET_EXHAUSTED.json').exists(): raise ValueError('F4 budget exhausted; exact run retained')
        cycle_control.resume(run,note=note); _state(run,status='READY',resume_authorization=note)

def dispatch(run,note):
    run=Path(run); import psutil
    log=run/'logs'/f'dispatch-{time.time_ns()}.log'; log.parent.mkdir(parents=True,exist_ok=True); request=run/f'DISPATCH_REQUEST_{time.time_ns()}.json'; common.write_json(request,{'run':str(run),'user_note':note,'log':str(log)})
    args=[sys.executable,'-u','-B','-m','research.f4_learning.control','run','--run',str(run),'--user-note',note]; flags=(subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_BREAKAWAY_FROM_JOB) if os.name=='nt' else 0
    with log.open('ab') as handle: proc=subprocess.Popen(args,cwd=config.ROOT,stdout=handle,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,close_fds=True,creationflags=flags,start_new_session=os.name!='nt')
    created=psutil.Process(proc.pid).create_time(); common.write_json(run/'DISPATCH.json',{'pid':proc.pid,'created':created,'log':str(log),'request':str(request)}); print(json.dumps({'status':'DISPATCHED','pid':proc.pid,'run':str(run),'log':str(log)}))

def supervisor(cfg,run,note):
    run=Path(run); config.validate(cfg); state=common.read_json(run/'PIPELINE_STATE.json')
    if state['contract_digest']!=cfg['digest']: raise ValueError('F4 parent identity mismatch')
    try:
        with common.worker_session(run,stage='F4 supervisor'):
            _state(run,status='WAITING_RESOURCE',current_stage='resource_admission'); wait_for_lab(run)
            cache=Path(cfg['dense_cache'])
            if not (cache/'MANIFEST.json').exists():
                _state(run,status='RUNNING',current_stage='dense_cache')
                with common.worker_session(run/'dense_cache_owner',stage='F4 dense cache',device='cuda'): dense_cache.materialize(cfg,cache,device='cuda')
            for arm in cfg['arms']:
                for seed in cfg['seeds']:
                    child=run/'training'/f'{arm}_{seed}'; child.mkdir(parents=True,exist_ok=True)
                    if (child/'RESULT.json').exists(): continue
                    _state(run,status='RUNNING',current_stage=f'train_{arm}_{seed}',current_run=str(child))
                    with common.worker_session(child,stage=f'F4 {arm} seed {seed}',device='cuda'): result=train.train(cfg,child,seed,arm,device='cuda')
                    if result is None: _state(run,status='PAUSED'); return
            _state(run,status='RUNNING',current_stage='evaluation',current_run=str(run/'evaluation'))
            with common.worker_session(run/'evaluation_owner',stage='F4 evaluation',device='cuda'): result=evaluate.run(cfg,run,device='cuda')
            if result is None: _state(run,status='PAUSED'); return
            common.write_json(run/'RESULT.json',result); _state(run,status='COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused: _state(run,status='PAUSED'); return
    except BaseException as exc: _state(run,status='FAILED',last_error=f'{type(exc).__name__}: {exc}'); raise

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['prepare','launch','resume','pause','status','monitor','run']); p.add_argument('--run',default=str(config.RUN)); p.add_argument('--user-note'); p.add_argument('--once',action='store_true'); a=p.parse_args(argv); run=Path(a.run).resolve()
    if run!=config.RUN.resolve(): raise ValueError('F4 controls bind to the registered run only')
    if a.command=='prepare': cfg=config.prepare(); print(json.dumps({'status':'PREPARED_NOT_LAUNCHED','digest':cfg['digest']})); return 0
    if a.command=='status': print(json.dumps(status(run))); return 0
    if a.command=='monitor':
        from . import monitor; return monitor.main(['--run',str(run)]+(['--once'] if a.once else []))
    if a.command=='pause':
        if status(run)['status'] in ('COMPLETE','PREPARED_NOT_LAUNCHED'): raise ValueError('no unfinished F4 run to pause')
        print(json.dumps(cycle_control.request_pause(run,note='User requested F4 pause'))); return 0
    if not a.user_note: raise ValueError('explicit manual launch/resume note required')
    cfg=config.load(); config.validate(cfg)
    if a.command in ('launch','resume'): _start(run,cfg,a.user_note,a.command); dispatch(run,a.user_note)
    else: supervisor(cfg,run,a.user_note)
    return 0

if __name__=='__main__': raise SystemExit(main())
