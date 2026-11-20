"""Exact-run controls over the established detached worker and read-only monitor."""
import argparse,json,os,subprocess,time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.synchronized_visual_capture.control import same_process
from . import config,codec

def read(path):return common.read_json(path) if Path(path).exists() else {}

def snapshot(run=None):
    run=Path(run or config.RUN);s=read(run/'PIPELINE_STATE.json');b=read(run/'budget_ledger.json');h=read(run/'heartbeat.json')
    age=time.time()-(run/'heartbeat.json').stat().st_mtime if (run/'heartbeat.json').exists() else None
    owner=common.owner_alive(run);stop=(run/'STOP').exists() or (common.ROOT/'STOP').exists()
    lines=[config.LABEL+' — observation only',str(run),
        f"Status: {s.get('status','PREPARED_NOT_LAUNCHED')} | owner live: {owner} | dispatch live: {same_process(read(run/'DISPATCH.json'))}",
        f"Phase: {b.get('phase','--')} | unit: {h.get('case_key',h.get('model','--'))} | step: {h.get('episode_step',h.get('updates','--'))}",
        f"Heartbeat age: {round(age,1) if age is not None else 'UNKNOWN'} s; old heartbeat does not establish death",
        f"Cumulative active seconds: {b.get('spent_seconds',0):.1f}/15000 | actual committed controls: {b.get('actual_live_controls',0)}"]
    lines.extend(f"{n}: {b.get('used',{}).get(n,0)}/{cap}" for n,cap in config.CAPS.items())
    lines.extend(['Pending: '+str({n:b.get(n) for n in ('pending_live','pending_forward','pending_external')}),
        'Pause: '+('requested, awaiting safe boundary' if owner and stop else 'STOP retained' if stop else 'not requested'),
        'Reason: '+str(s.get('reason','--')),'Log: '+str(read(run/'DISPATCH.json').get('log','--')),
        'Home capability calibration. No method validity/space/novelty claim. Q closes monitor only.'])
    from scripts.rbc_monitor import gpu_line
    lines.append(gpu_line());return '\n'.join(lines)

def prepare():
    if config.PREPARED.exists() or config.FROZEN.exists():raise ValueError('retain existing contract; check instead')
    c=config.build();common.write_json(config.PREPARED,c)
    folder=config.PLAN/'source_snapshot_v3'
    for name,h in c['sources'].items():
        source=config.ROOT/name;target=folder/name;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(source.read_bytes())
        if common.sha256_file(target)!=h:raise ValueError('source changed during snapshot')
    common.write_json(folder/'MANIFEST.json',dict(contract_digest=c['digest'],sources=c['sources']))
    return dict(status=c['status'],digest=c['digest'],execution_enabled=False,sources=len(c['sources']))

def dispatch(c,action,run=None,launcher=None,*,validator=None,module='research.multiroot_correction',task='multiroot-corrective-calibration'):
    if validator is None:validator=config.validate
    validator(c,execution=True);run=Path(run or config.RUN)
    if run.resolve()!=(config.ROOT/c['run']).resolve():raise ValueError('only exact frozen run allowed')
    if (common.ROOT/'STOP').exists():raise ValueError('global STOP retained')
    from .storage import check,preflight
    if 'storage' in c:
        if action=='launch':preflight(config.ROOT,c)
        check(run,c)
    with common.worker_session(run/'control',stage='multi-root campaign dispatch'):
        s=read(run/'PIPELINE_STATE.json')
        if common.owner_alive(run) or same_process(read(run/'DISPATCH.json')) or same_process(s.get('pending_launcher')):
            raise ValueError('existing exact owner/dispatcher retained')
        if (run/'RESULT.json').exists() or s.get('status') in ('COMPLETE','BUDGET_EXHAUSTED','FAILED_TECHNICAL'):
            raise ValueError('closed campaign retained; no implicit retry')
        manifest=dict(task=task,contract_digest=c['digest'])
        if action=='launch':
            if (run/'MANIFEST.json').exists() or (run/'PIPELINE_STATE.json').exists():raise ValueError('exact resume required')
            if (run/'STOP').exists():raise ValueError('retained local STOP; no new launch')
            if 'storage' in c:codec.anchor(run,c,create=True,force=True)
            common.write_json(run/'MANIFEST.json',manifest)
        elif action=='resume':
            if read(run/'MANIFEST.json')!=manifest:raise ValueError('resume cannot create or change a campaign')
            if s.get('status') not in ('PAUSED','READY','RUNNING'):raise ValueError('no recoverable exact campaign')
            if 'storage' in c:codec.anchor(run,c,force=True)
            if (run/'STOP').exists() or (run/'PAUSE_REQUEST.json').exists():
                cycle_control.resume(run,note=c['authorization_source']+'; unchanged bounded scope')
        else:raise ValueError('unsupported dispatch action')
        import psutil
        from .runtime import state
        state(run,'READY',c,pending_launcher=dict(pid=os.getpid(),created=psutil.Process().create_time()))
        stamp=time.time_ns();log=run/'logs'/f'campaign-{stamp}.log';log.parent.mkdir(parents=True,exist_ok=True)
        request=run/f'DISPATCH_REQUEST_{stamp}.json'
        common.write_json(request,dict(module=module,args=['worker'],log=str(log)))
        if launcher is None:
            out=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(config.ROOT/'scripts/fte_detach.ps1'),
                '-Request',str(request)],capture_output=True,text=True,check=True)
            pid=int(out.stdout.strip().splitlines()[-1]);token=dict(pid=pid,created=psutil.Process(pid).create_time())
        else:token=launcher(request)
        common.write_json(run/'DISPATCH.json',dict(token,log=str(log),request=str(request)))
        return dict(status='DISPATCHED',run=str(run),**token)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','check','launch','resume','pause','status','monitor','worker','audit'])
    p.add_argument('--decision');p.add_argument('--once',action='store_true');a=p.parse_args(argv)
    if a.decision and a.action!='launch':raise ValueError('--decision is only accepted for the first launch')
    if a.action=='prepare':print(json.dumps(prepare()));return
    if a.action in ('status','monitor'):
        if a.action=='status':print(snapshot())
        else:
            from research.p1_closeout import monitor
            monitor.snapshot=lambda run:snapshot(run)
            monitor.main(['--run',str(config.RUN)]+(['--once'] if a.once else []))
        return
    if a.action=='check':
        c=config.load();print(json.dumps(dict(status='PASS_STATIC_PREPARATION',digest=c['digest'],execution_enabled=c['execution_enabled'])));return
    if a.action=='pause':
        if not (config.RUN/'MANIFEST.json').exists() or (config.RUN/'RESULT.json').exists():raise ValueError('no unfinished exact run; STOP not written')
        if read(config.RUN/'MANIFEST.json').get('task')!='multiroot-corrective-calibration':raise ValueError('foreign run')
        print(json.dumps(cycle_control.request_pause(config.RUN,note='manual multi-root pause')));return
    if a.action=='launch' and a.decision:
        if config.FROZEN.exists():raise ValueError('execution contract retained; omit --decision to reuse')
        config.freeze(a.decision)
    c=config.load(execution=True)
    if a.action=='worker':
        from .campaign import execute
        execute(c);return
    if a.action=='audit':
        from .audit import saved
        print(json.dumps(saved(c,config.RUN)));return
    print(json.dumps(dispatch(c,a.action)))
