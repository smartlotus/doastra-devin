"""Manual fixed-run controls using the existing project dispatcher and monitor."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as supervisor
from . import config


def snapshot(run):
    from research.p1_closeout.monitor import read
    from scripts.rbc_monitor import gpu_line
    run=Path(run);s=supervisor.status(run);b=read(run/'budget_ledger.json');hb=read(run/'heartbeat.json')
    def value(key):return hb[key] if hb.get(key) is not None else '--'
    age=time.time()-(run/'heartbeat.json').stat().st_mtime if (run/'heartbeat.json').exists() else None
    lines=['Privileged native-cut reference / 原生断点特权专家可行性 — observation only',str(run),
        f"Status: {s['status']} | worker: {s['owner_alive']} | dispatcher: {s['dispatch_alive']}",
        f"Case: {value('case_key')} | step: {value('episode_step')}/1000 | phase: {value('stage')}",
        f"Sweep: {value('sweep')}/25 | candidate: {value('candidate_cursor')}/48",
        f'Heartbeat age: {round(age,1) if age is not None else "unknown"} s; not a death verdict',
        f"Worker seconds: {b.get('spent_seconds',0):.1f}/1800 | completion ETA UNKNOWN"]
    for name,cap in config.CAPS.items():lines.append(f"{name} charged: {b.get('used',{}).get(name,0)}/{cap}")
    lines.append(f"Committed actual trial controls/substeps: {b.get('actual_trial_controls',0)} / {b.get('actual_trial_substeps',0)}")
    lines.append(f"Unknown interrupted trial reservation: {b.get('unknown_trial_reserved_controls',0)} controls (not asserted executed)")
    for key,seconds in b.get('case_seconds',{}).items():lines.append(f'{key} charged seconds: {seconds:.1f}/900')
    stop=(run/'STOP').exists() or (common.ROOT/'STOP').exists()
    lines.append('Pause: '+('requested; finishing admitted trial or up to6 live actions/checkpoint' if stop and s['owner_alive'] else 'STOP retained' if stop else 'not requested'))
    if s.get('reason') or s.get('error'):lines.append('Reason: '+(s.get('error') or s.get('reason')))
    log=read(run/'DISPATCH.json').get('log')
    if log:lines.append('Log: '+log)
    lines.extend([gpu_line(),'Trial dynamics: CPU MuJoCo. Live rendering: NVIDIA. No policy forward, reset or training.',
        'Resource/planning censoring is not full-horizon failure. Q only closes monitor; F/P/R/arrows do not control work.'])
    return '\n'.join(lines)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','check','launch','resume','pause','status','monitor','worker'])
    p.add_argument('--authorization-source');p.add_argument('--once',action='store_true');a=p.parse_args(argv)
    run=config.RUN
    if a.action=='prepare':
        if config.DRAFT.exists() or config.FROZEN.exists():raise ValueError('retain prepared identity; changed preparation requires a new version')
        c=config.build();config.validate(c);common.write_json(config.DRAFT,c)
        print(json.dumps(dict(status=c['status'],digest=c['digest'],caps=c['caps'],seconds=c['cap_seconds'])));return
    if a.action=='check':
        c=common.read_json(config.FROZEN if config.FROZEN.exists() else config.DRAFT);config.validate(c)
        print(json.dumps(dict(status='PASS_STATIC_CONTRACT_AND_INPUTS',digest=c['digest'],launch_authorized=c['launch_authorized'])));return
    if a.action in ('status','monitor'):
        if a.action=='status':print(snapshot(run))
        else:
            from research.p1_closeout import monitor
            monitor.snapshot=lambda path:snapshot(Path(path))
            return monitor.main(['--run',str(run)]+(['--once'] if a.once else []))
        return
    if a.action=='pause':
        if not (run/'MANIFEST.json').exists() or (run/'RESULT.json').exists():raise ValueError('no unfinished exact reference run; no STOP written')
        if common.read_json(run/'MANIFEST.json')['task']!='privileged-native-cut':raise ValueError('foreign run')
        print(cycle_control.request_pause(run,note='Manual privileged-reference pause'));return
    if a.action=='worker':
        if not config.FROZEN.exists():raise ValueError('specific new human launch instruction/frozen contract missing')
        c=config.validate(common.read_json(config.FROZEN),authorized=True)
        from .runner import execute
        execute(c,resume=(run/'MANIFEST.json').exists());return
    if not a.authorization_source:raise ValueError('specific human launch/resume instruction required')
    if (common.ROOT/'STOP').exists():raise ValueError('global STOP retained')
    c=common.read_json(config.FROZEN if config.FROZEN.exists() else config.DRAFT)
    config.validate(c,authorized=config.FROZEN.exists())
    # The string records an actual human action; it cannot authorize an agent.
    with common.worker_session(run/'control',stage='privileged-reference dispatch reservation'):
        s=supervisor.status(run)
        if any(s[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('existing actual owner/dispatcher retained')
        if (run/'RESULT.json').exists():raise ValueError('completed bounded run remains closed')
        if a.action=='launch':
            if (run/'MANIFEST.json').exists() or (run/'PIPELINE_STATE.json').exists():raise ValueError('existing run requires Resume')
            if not config.FROZEN.exists():
                c.update(status='FROZEN_AUTHORIZED',launch_authorized=True,authorization_source=a.authorization_source)
                c['digest']=config.digest({k:v for k,v in c.items() if k!='digest'});config.shape(c,authorized=True)
                common.write_json(config.FROZEN,c)
            common.write_json(run/'PIPELINE_STATE.json',dict(status='READY',contract_digest=c['digest'],current_stage='dispatch'))
        else:
            if not config.FROZEN.exists() or not (run/'PIPELINE_STATE.json').exists():raise ValueError('Resume cannot create an experiment')
            if s.get('contract_digest')!=c['digest']:raise ValueError('exact contract changed')
            if not (run/'MANIFEST.json').exists() and (run/'budget_ledger.json').exists():raise ValueError('inconsistent ledger without manifest')
            if (run/'STOP').exists() or (run/'PAUSE_REQUEST.json').exists():cycle_control.resume(run,note=a.authorization_source)
        stamp=time.time_ns();log=run/'logs'/f'privileged-{stamp}.log';log.parent.mkdir(parents=True,exist_ok=True)
        request=run/f'DISPATCH_REQUEST_{stamp}.json'
        common.write_json(request,dict(module='research.p1_closeout.pipeline',args=['privileged-native-cut','worker'],log=str(log)))
        p=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(common.ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,check=True)
        import psutil
        pid=int(p.stdout.strip().splitlines()[-1]);created=psutil.Process(pid).create_time()
        common.write_json(run/'DISPATCH.json',dict(pid=pid,created=created,log=str(log),request=str(request)))
        print(json.dumps(dict(status='DISPATCHED',pid=pid,created=created,run=str(run),log=str(log))))


if __name__=='__main__':main()
