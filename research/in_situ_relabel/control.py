"""Exact-run N13 control; observations never dispatch or clear human STOP."""
import argparse,json,sys,time,os
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.baseline_stability.control import spawn_detached
from research.g2_diagnostic.control import status as shared_status
from research.followup_suite.resources import wait_for_lab
from research.p1_closeout.runtime import Paused
from . import config,evaluate


def _set_runtime_env():
    paths={'HF_HOME':'.runtime/cache/hf','HF_HUB_CACHE':'.runtime/cache/hf/hub','HF_DATASETS_CACHE':'.runtime/cache/datasets','TORCH_HOME':'.runtime/cache/torch','TORCH_EXTENSIONS_DIR':'.runtime/torch_extensions','MPLCONFIGDIR':'.runtime/matplotlib','XDG_CACHE_HOME':'.runtime/cache','TEMP':'.runtime/tmp','TMP':'.runtime/tmp','TMPDIR':'.runtime/tmp','CUDA_CACHE_PATH':'.runtime/cuda','NUMBA_CACHE_DIR':'.runtime/numba'}
    for key,rel in paths.items():
        path=config.ROOT/rel
        if any(p.exists() and p.is_symlink() for p in [path,*path.parents]):raise ValueError('runtime reparse path')
        path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')


def dispatch(run,note):
    import psutil
    run=Path(run);log=run/'logs'/f'dispatch-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
    proc=spawn_detached([sys.executable,'-u','-B','-m','research.in_situ_relabel.control','run','--run',str(run),'--user-note',note],config.ROOT,log)
    token={'pid':proc.pid,'created':psutil.Process(proc.pid).create_time(),'log':str(log)}
    common.write_json(run/'DISPATCH.json',token)
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        if common.owner_alive(run):print(json.dumps({'status':'WORKER_ACKNOWLEDGED',**token}));return
        if proc.poll() is not None:raise ValueError(f'N13 worker exited {proc.returncode}; see {log}')
        time.sleep(.2)
    print(json.dumps({'status':'PROCESS_ALIVE_WAITING_ADMISSION',**token}))


def status(run):
    value=shared_status(run);value['run']=str(run)
    value['episodes_committed']=len(list((Path(run)/'relabel/units/relabel').glob('*.json')))
    return value


def worker(cfg,run,note):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
    if state['contract_digest']!=cfg['digest']:raise ValueError('N13 parent identity mismatch')
    def save(value,**details):
        state.update(status=value,**details);common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        config.validate(cfg)
        with common.worker_session(run,stage='N13 supervisor'):
            save('WAITING_RESOURCE',current_stage='relabel',current_run=str(run/'relabel'),last_error=None)
            wait_for_lab(run)
            with common.worker_session(run/'relabel_owner',stage='N13 in-situ labeling',device='cuda'):
                save('RUNNING')
                result=evaluate.execute(cfg,run/'relabel')
            common.write_json(run/'RESULT.json',result)
            state['stages']['relabel']={'status':'COMPLETE','run':str(run/'relabel'),'sha256':common.sha256_file(run/'relabel/RESULT.json')}
            save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except Paused:
        save('BUDGET_EXHAUSTED' if any(run.rglob('BUDGET_EXHAUSTED.json')) else 'PAUSED')
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):save('PAUSED');return
        save('FAILED',last_error=f'{type(exc).__name__}: {exc}');raise


def resume(run,cfg,note):
    if Path(run).resolve()!=Path(cfg['run']).resolve():raise ValueError('N13 exact run mismatch')
    config.validate(cfg);current=status(run)
    if any(current[k] for k in ('owner_alive','dispatch_alive','launcher_alive')) or common.owner_alive(Path(run)/'relabel_owner'):
        raise ValueError('N13 owner/dispatcher still alive')
    if current['status']=='COMPLETE':raise ValueError('N13 already complete')
    if not (Path(run)/'PIPELINE_STATE.json').exists():raise ValueError('N13 resume requires existing run')
    if any(Path(run).rglob('BUDGET_EXHAUSTED.json')):raise ValueError('original N13 budget exhausted; retained')
    ledger=Path(run)/'relabel/budget_ledger.json'
    if ledger.exists() and common.read_json(ledger)['spent_seconds']>=cfg['cap_hours']*3600:raise ValueError('original N13 time budget exhausted')
    # Only this explicit user control processes a STOP. Automatic recovery never calls it with STOP present.
    if (Path(run)/'STOP').exists():cycle_control.resume(run,note=note)
    child=Path(run)/'relabel'
    if (child/'STOP').exists() or (child/'PAUSE_REQUEST.json').exists():cycle_control.resume(child,note=note)
    dispatch(run,note)


def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='monitor':
        from . import monitor
        return monitor.main(args[1:])
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','launch','run','pause','resume','status'])
    parser.add_argument('--run',default=str(config.RUN));parser.add_argument('--user-note',default='User authorizes autonomous PushT mainline recovery within the original contract and budget.')
    a=parser.parse_args(args);run=Path(a.run).resolve()
    if run!=config.RUN.resolve():raise ValueError('N13 operates only on its frozen exact run')
    if a.command=='status':print(json.dumps(status(run),ensure_ascii=False));return 0
    if a.command=='pause':
        if not (run/'PIPELINE_STATE.json').exists():raise ValueError('N13 not launched')
        if common.read_json(run/'PIPELINE_STATE.json')['status']=='COMPLETE':raise ValueError('N13 already complete')
        cycle_control.request_pause(run,note=a.user_note);return 0
    _set_runtime_env()
    if a.command=='prepare':print(json.dumps(config.prepare(),ensure_ascii=False));return 0
    cfg=config.load()
    if a.command=='resume':resume(run,cfg,a.user_note);return 0
    if a.command=='launch':
        if (run/'PIPELINE_STATE.json').exists():raise ValueError('N13 already launched; use exact-run recovery')
        config.validate(cfg);common.write_json(run/'PIPELINE_STATE.json',{'status':'DISPATCHED','contract_digest':cfg['digest'],'stages':{},'user_authorization':a.user_note})
        dispatch(run,a.user_note);return 0
    worker(cfg,run,a.user_note);return 0


if __name__=='__main__':raise SystemExit(main())
