"""Reuse exact-run controls; isolate the two GPU model workers serially."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from research.skill_recovery import common, cycle_control
from research.g2_diagnostic import control as shared
from research.p1_closeout.runtime import progress, Paused
from research.followup_suite.resources import wait_for_lab
from . import config, worker


def dispatch(run, note):
    import psutil
    run = Path(run); log = run / 'logs' / f'dispatch-{time.time_ns()}.log'; log.parent.mkdir(exist_ok=True)
    request = run / f'DISPATCH_REQUEST_{time.time_ns()}.json'
    common.write_json(request, {'run': str(run), 'user_note': note, 'log': str(log)})
    import os
    args=[sys.executable,'-u','-B','-m','research.feedback_cycle.control','run','--run',str(run),'--user-note',note]
    flags=(subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_BREAKAWAY_FROM_JOB) if os.name=='nt' else 0
    with log.open('ab') as handle:
        process=subprocess.Popen(args,cwd=config.ROOT,stdout=handle,stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL,close_fds=True,creationflags=flags,start_new_session=os.name!='nt')
    pid=process.pid
    try:created=psutil.Process(pid).create_time()
    except psutil.NoSuchProcess:created=0.
    token={'pid':pid,'created':created,'log':str(log),'method':'direct detached process; breakaway from launcher job',
           'request':str(request),'startup':'WAITING_ACK'}
    common.write_json(run/'DISPATCH.json',token)
    deadline=time.monotonic()+45
    while time.monotonic()<deadline:
        current=common.read_json(run/'PIPELINE_STATE.json')
        if common.owner_alive(run) or current['status'] in ('RUNNING','WAITING_RESOURCE','COMPLETE','PAUSED','TECHNICAL_VALIDATION_FAILED'):
            token['startup']='WORKER_ACKNOWLEDGED';common.write_json(run/'DISPATCH.json',token)
            print(json.dumps({'status':'WORKER_ACKNOWLEDGED','pid':pid,'run':str(run),'log':str(log)}));return
        if process.poll() is not None:
            token.update(startup='EXITED_BEFORE_ACK',returncode=process.returncode);common.write_json(run/'DISPATCH.json',token)
            raise ValueError(f'worker exited before startup acknowledgement ({process.returncode}); retained log: {log}')
        time.sleep(.2)
    token['startup']='PROCESS_LIVE_AWAITING_HEARTBEAT';common.write_json(run/'DISPATCH.json',token)
    print(json.dumps({'status':token['startup'],'pid':pid,'run':str(run),'log':str(log)}))


def resume_children(run):
    for seed in (6101,6102):
        child = Path(run)/f'model_{seed}'
        if common.owner_alive(child): raise ValueError('model worker still alive')
        if (child/'BUDGET_EXHAUSTED.json').exists(): raise ValueError('model budget exhausted; no implicit extension')
        if (child/'STOP').exists() or (child/'PAUSE_REQUEST.json').exists():
            cycle_control.resume(child, note='User manually resumed exact parent revalidation')


def verify_child(cfg,run,seed):
    from research.g2_diagnostic.runner import verified_unit
    payload=common.read_json(config.RUN/'RESETS_MATERIALIZED.json')
    bound=config.effective_cfg(cfg,payload)
    child_cfg=config.model_cfg(bound,seed)
    for arm in bound['diagnostic']['arms']:
        for entry in bound['diagnostic']['reset_payload']['resets']:
            saved=verified_unit(run,f'{seed}|{arm}|{entry["seed"]}',child_cfg)
            if saved is None or not saved[0]['valid'] or saved[0]['initial_state_sha256']!=entry['initial_state_sha256']:
                raise ValueError('completed model evidence incomplete or invalid')


def supervisor(cfg, run, note):
    run=Path(run); state=common.read_json(run/'PIPELINE_STATE.json')
    if state['contract_digest']!=cfg['digest']: raise ValueError('parent identity mismatch')
    def save(status, **kw):
        state.update(status=status, **kw); common.write_json(run/'PIPELINE_STATE.json',state)
    try:
        config.validate(cfg)
        with common.worker_session(run,stage='Independent model supervisor'):
            for seed in cfg['diagnostic']['train_seeds']:
                child=run/f'model_{seed}'; receipt=child/'RESULT.json'; name=f'model_{seed}'
                previous=state['stages'].get(name)
                if previous and previous['status']=='COMPLETE':
                    if common.sha256_file(receipt)!=previous['sha256']: raise ValueError('completed child receipt drift')
                    verify_child(cfg,child,seed)
                    continue
                if (run/'STOP').exists(): save('PAUSED'); return
                child.mkdir(parents=True,exist_ok=True); log=run/'logs'/f'{name}.log'; log.parent.mkdir(exist_ok=True)
                with log.open('a',encoding='utf-8') as handle:
                    process=subprocess.Popen([sys.executable,'-u','-B','-m','research.feedback_cycle.control','seed',
                                              '--seed',str(seed),'--user-note',note],cwd=config.ROOT,stdout=handle,stderr=subprocess.STDOUT)
                    state['stages'][name]={'status':'RUNNING','run':str(child),'log':str(log)}
                    save('RUNNING',current_stage=name,current_run=str(child),child_pid=process.pid)
                    while process.poll() is None:
                        progress(run,name,current_run=str(child),child_pid=process.pid)
                        if ((run/'STOP').exists() or (config.ROOT/'STOP').exists()) and not (child/'STOP').exists():
                            cycle_control.request_pause(child,note='Authorized parent pause')
                        time.sleep(1)
                if (child/'BUDGET_EXHAUSTED.json').exists(): save('BUDGET_EXHAUSTED'); return
                if (child/'STOP').exists() or (child/'PAUSE_REQUEST.json').exists(): save('PAUSED'); return
                if process.returncode or not receipt.exists(): save('FAILED',last_error=f'{name}: exit {process.returncode}; see {log}'); return
                result=common.read_json(receipt)
                if result['status']!='COMPLETE':
                    common.write_json(run/'RESULT.json',{'status':'TECHNICAL_VALIDATION_FAILED','source':str(receipt),
                                      'detail':result,'scientific_comparison_qualified':False})
                    save('TECHNICAL_VALIDATION_FAILED'); return
                verify_child(cfg,child,seed)
                state['stages'][name].update(status='COMPLETE',sha256=common.sha256_file(receipt))
                save('RUNNING')
            results={str(s):common.read_json(run/f'model_{s}/RESULT.json')['models'][str(s)] for s in (6101,6102)}
            common.write_json(run/'RESULT.json',{'status':'COMPLETE','models':results,'total_episodes':240,
                              'contract_digest':cfg['digest'],'method_admitted':False,
                              'scientific_comparison_qualified':True,
                              'scientific_scope':'fresh development-state replication and feedback comparison, not independent confirmation'})
            lines=['# Fresh-state noise replication and feedback comparison','',
                   'Both models passed image validity and historical first-target parity checks. '
                   'This is a development diagnostic on reused resets, not independent method confirmation.', '',
                   '| Seed | H6 / H1 (fresh feedback) | Noise A / anti-A / B / anti-B | Mean effect (pp), reset-cluster 95% interval |',
                   '|---|---|---|---|']
            for seed,value in results.items():
                s=value['summary']; effect=value['noise_mean_minus_h6']
                lines.append(f"| {seed} | {s['baseline_h6']['successes']}/20 / {s['baseline_h1']['successes']}/20 | "+
                             ' / '.join(f"{s[arm]['successes']}/20" for arm in ('noise_a','anti_a','noise_b','anti_b'))+
                             f" | {effect['difference_pp']:+.2f}, {effect['reset_cluster_bootstrap_95_pp']} |")
            lines+=['','No draw/sign is selected as best. Previous G2 records remain unchanged. H1 executes one action then uses a new observation. '
                    'No G3/G4 training is admitted automatically. Interpret remaining replay variability and model-specific effects before a new method contract.','']
            (run/'RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
            save('COMPLETE',completed_utc=common.now_utc(),result_sha256=common.sha256_file(run/'RESULT.json'))
    except BaseException as exc:
        if isinstance(exc,SystemExit) and str(exc).startswith('STOP present:'):
            common.write_json(run/'PAUSE_REQUEST.json',{'boundary':'supervisor admission'}); save('PAUSED'); return
        save('FAILED',last_error=f'{type(exc).__name__}: {exc}'); raise


def seed_worker(seed, note):
    cfg=config.load(); config.validate(cfg); run=config.RUN/f'model_{seed}'
    if seed not in (6101,6102): raise ValueError('unregistered seed')
    try:
        with common.worker_session(run,stage='resource admission'):
            try: wait_for_lab(run)
            except Paused: return
        with common.worker_session(run,stage=f'FTE {seed} independent process',device='cuda'):
            worker.execute(cfg,run,seed)
    except SystemExit as exc:
        if str(exc).startswith('STOP present:'):
            common.write_json(run/'PAUSE_REQUEST.json',{'boundary':'model admission'}); return
        raise


def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0]=='seed':
        parser=argparse.ArgumentParser(); parser.add_argument('command'); parser.add_argument('--seed',type=int,required=True); parser.add_argument('--user-note',required=True)
        a=parser.parse_args(args); seed_worker(a.seed,a.user_note); return 0
    if args and args[0]=='monitor':
        from .monitor import main as monitor
        return monitor(args[1:])
    shared.config=config; shared.dispatch=dispatch; shared.run_worker=supervisor
    # Retain child completion receipts when shared controls update READY/FAILED_DISPATCH.
    shared.write_state=lambda run,state: common.write_json(Path(run)/'PIPELINE_STATE.json',state)
    if args and args[0]=='resume':
        current=shared.status(config.RUN)
        if current['owner_alive'] or current['dispatch_alive']: raise ValueError('parent is still alive')
        if current['status']=='TECHNICAL_VALIDATION_FAILED': raise ValueError('technical gate failed; retain exact run, investigate before another version')
        config.validate(config.load()); resume_children(config.RUN)
    return shared.main(args)


if __name__=='__main__': raise SystemExit(main())
