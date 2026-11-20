"""Sequential bounded N15 chain using project dispatch, locks and state ownership."""
import json,sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.followup_suite.resources import wait_for_lab
from research.p1_closeout.runtime import Paused
from . import config,data,training,evaluation

def dispatch(run,note):
    import psutil
    run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.late_supervision.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    token={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)};common.write_json(run/'DISPATCH.json',token)
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        if common.owner_alive(run):print(json.dumps({'status':'WORKER_ACKNOWLEDGED',**token}));return
        if p.poll() is not None:raise ValueError(f'N15 worker exited {p.returncode}; see {log}')
        time.sleep(.2)
    print(json.dumps({'status':'PROCESS_ALIVE_WAITING_ADMISSION',**token}))

def completed(state,name,path,cfg):
    item=state['stages'].get(name)
    if not item or item['status']!='COMPLETE':return False
    if common.sha256_file(path/'RESULT.json')!=item['sha256'] or common.read_json(path/'RESULT.json')['contract_digest']!=cfg['digest']:raise ValueError('N15 completed stage drift')
    return True

def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
    if state['contract_digest']!=cfg['digest']:raise ValueError('N15 parent identity mismatch')
    def save(status,**kw):state.update(status=status,**kw);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        with common.worker_session(run,stage='N15 bounded supervisor'):
            config.validate(cfg)
            stages=[('collection',run/'collection',lambda p:data.collect(cfg,p)),('features',run/'features',lambda p:data.features(cfg,p)),
                ('pool',run/'pool',lambda p:evaluation.materialize(cfg,p))]
            for model in cfg['models']:
                arm,seed=model.split('_');stages.append((model,run/'training'/model,lambda p,seed=int(seed),arm=arm:training.train(cfg,p,seed,arm)))
            stages.append(('evaluation',run/'evaluation',lambda p:evaluation.evaluate(cfg,p)))
            for name,path,execute in stages:
                if completed(state,name,path,cfg):continue
                config.validate(cfg);save('WAITING_RESOURCE',current_stage=name,current_run=str(path));wait_for_lab(run)
                save('RUNNING')
                with common.worker_session(path,stage='N15 '+name,device='cuda'):result=execute(path)
                state['stages'][name]={'status':'COMPLETE','run':str(path),'sha256':common.sha256_file(path/'RESULT.json')};save('RUNNING')
                if name=='collection' and not result['qualified']:
                    final={'status':'DATA_UNQUALIFIED','contract_digest':cfg['digest'],'reason':'two successful recoveries and >=20 complete executed labels required','collection':result,'training_updates':0}
                    common.write_json(run/'RESULT.json',final);save('DATA_UNQUALIFIED',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'));return
            final=common.read_json(run/'evaluation/RESULT.json');final['new_training_updates']=len(cfg['models'])*cfg['train']['updates']
            common.write_json(run/'RESULT.json',final);save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused:save('BUDGET_EXHAUSTED' if any(run.rglob('BUDGET_EXHAUSTED.json')) else 'PAUSED')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):save('PAUSED');return
        save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='monitor':
        from research.p1_closeout import monitor
        original=monitor.snapshot
        def snapshot(run):
            q=monitor.read(Path(run)/'collection/teacher_query_ledger.json')
            return original(run).replace('P1 research and paper closeout','N15 晚期监督对照 / 只读')+f"\nTeacher acquisition calls: {q.get('attempted_calls',0)}/154"
        monitor.snapshot=snapshot
        try:return monitor.main(['--run',str(config.RUN)]+args[1:])
        finally:monitor.snapshot=original
    if args and args[0]=='resume':
        current=shared.status(config.RUN)
        if any(current[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('N15 worker/launcher alive')
        if current['status']=='DATA_UNQUALIFIED':raise ValueError('N15 data gate closed; do not replay outcomes')
        if any(config.RUN.rglob('BUDGET_EXHAUSTED.json')):raise ValueError('N15 original stage ceiling exhausted')
        for path in config.RUN.rglob('PAUSE_REQUEST.json'):
            if path.parent!=config.RUN:cycle_control.resume(path.parent,note='explicit N15 exact-run resume')
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker
    shared.write_state=lambda run,state:common.write_json(Path(run)/'PIPELINE_STATE.json',state)
    return shared.main(args)

if __name__=='__main__':raise SystemExit(main())
