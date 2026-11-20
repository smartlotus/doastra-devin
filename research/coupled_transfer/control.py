import sys,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.angular_supervision.runtime import wait_resource,Paused
from . import config,runner

def dispatch(run,note):
    import psutil
    run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    p=spawn_detached([sys.executable,'-u','-B','-m','research.coupled_transfer.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    token={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log)};common.write_json(run/'DISPATCH.json',token)
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        if common.owner_alive(run):print({'status':'WORKER_ACKNOWLEDGED',**token});return
        if p.poll() is not None:raise ValueError('N31 worker exited; inspect '+str(log))
        time.sleep(.2)
    print({'status':'PROCESS_ALIVE_PENDING_ADMISSION',**token})

def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
    def save(status,**fields):state.update(status=status,**fields);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        with common.worker_session(run,stage='N31 supervisor'):
            config.validate(cfg)
            results={}
            for phase in ('screen','confirmation'):
                if phase=='confirmation' and not results['screen']['reading']['admit_confirmation']:
                    break
                c=config.phase_cfg(cfg,phase)
                for stage,fn in (('pool',runner.materialize),('evaluation',runner.evaluate)):
                    name=phase+'_'+stage;path=run/phase/stage
                    if name in state['stages']:
                        if common.sha256_file(path/'RESULT.json')!=state['stages'][name]['sha256']:raise ValueError('N31 committed stage drift')
                        continue
                    save('WAITING_RESOURCE',current_stage=name,current_run=str(path));wait_resource(run);save('RUNNING')
                    with common.worker_session(path,stage='N31 '+name,device='cuda'):fn(c,path)
                    state['stages'][name]={'run':str(path),'status':'COMPLETE','sha256':common.sha256_file(path/'RESULT.json')};save('RUNNING')
                results[phase]=common.read_json(run/phase/'evaluation/RESULT.json')
            final={'status':'COMPLETE','contract_digest':cfg['digest'],'phases':results,
                'confirmation_executed':'confirmation' in results,'reading':results[list(results)[-1]]['reading'],
                'teacher_action_queries':0,'training_updates':0,'scope':cfg['scope']}
            common.write_json(run/'RESULT.json',final);save('COMPLETE',result_sha256=common.sha256_file(run/'RESULT.json'),completed_utc=common.now_utc())
    except Paused:save('PAUSED')
    except BaseException as e:
        if isinstance(e,SystemExit) and str(e).startswith('STOP present:'):save('PAUSED',pause_reason=str(e))
        else:save('FAILED',last_error=f'{type(e).__name__}: {e}');raise

def check_resume(manual=False):
    state=shared.status(config.RUN)
    if state['status']=='COMPLETE':raise ValueError('completed N31 cannot resume')
    if any(state[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('N31 owner alive')
    if (common.ROOT/'STOP').exists():raise ValueError('global STOP retained')
    paths=[config.RUN]+[config.RUN/p for p in ('screen','confirmation','screen/pool','screen/evaluation','confirmation/pool','confirmation/evaluation')]
    for path in paths:
        if (path/'BUDGET_EXHAUSTED.json').exists():raise ValueError('N31 work budget exhausted')
        if ((path/'STOP').exists() or (path/'PAUSE_REQUEST.json').exists()) and not manual:raise ValueError('manual pause retained')
    for path in paths[1:]:
        if (path/'STOP').exists() or (path/'PAUSE_REQUEST.json').exists():cycle_control.resume(path,note='explicit N31 Resume BAT')

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv);manual='--manual-resume' in args;args=[a for a in args if a!='--manual-resume']
    if args and args[0]=='resume':check_resume(manual)
    if args and args[0]=='monitor':
        from . import monitor;return monitor.main(['--run',str(config.RUN)]+(['--once'] if '--once' in args else []))
    shared.config=config;shared.dispatch=dispatch;shared.run_worker=worker;shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s)
    return shared.main(args)
if __name__=='__main__':raise SystemExit(main())
