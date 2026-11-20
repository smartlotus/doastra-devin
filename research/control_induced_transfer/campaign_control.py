"""Manual bounded-screen controls. Status and monitor are observation only."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as supervisor
from . import campaign,campaign_contract
from .runtime import Ledger,Paused,Exhausted


def snapshot(run):
    from research.p1_closeout.monitor import read
    from scripts.rbc_monitor import gpu_line
    state=supervisor.status(run);budget=read(run/'budget_ledger.json');hb=read(run/'heartbeat.json')
    age=time.time()-(run/'heartbeat.json').stat().st_mtime if (run/'heartbeat.json').exists() else None
    status=state['status'];owner=state['owner_alive'];dispatch=state['dispatch_alive']
    lines=['纠偏迁移筛查 / Conditional recovery transfer — Q only closes this monitor',str(run),
        f'Status: {status} | worker alive: {owner} | dispatcher alive: {dispatch}',
        'Stage: '+state.get('current_stage','prepared; not launched'),
        f"Unit: {hb.get('unit','--')} | absolute step: {hb.get('episode_step','--')} /1000",
        f'Heartbeat age: {round(age,1) if age is not None else "unknown"} s (not a death verdict)']
    for kind,cap in campaign.CAPS.items():lines.append(f'{kind}: {budget.get(kind,0)} / {cap}')
    elapsed=budget.get('spent_seconds',0);controls=budget.get('controls',0)
    rate=controls/elapsed if elapsed>0 else None
    # The cap is an upper work bound, not a prediction of how many tasks qualify.
    lines.append(f'Elapsed: {elapsed/60:.1f} min, advisory; measured controls/s: {round(rate,2) if rate else "unknown"}')
    if rate:lines.append(f'Conservative remaining work-cap estimate: {(campaign.CAPS["controls"]-controls)/rate/60:.1f} min; early source successes/quotas can shorten it.')
    stop=(run/'STOP').exists() or (common.ROOT/'STOP').exists()
    lines.append('Pause: '+('requested, finishing bounded episode' if stop and (owner or dispatch) else 'STOP retained; worker absent' if stop else 'not requested'))
    seal=read(run/'SOURCE_POOL_SEAL.json')
    counts={stage:len(list((run/'units'/stage).glob('*.json'))) for stage in ('sources','candidates')}
    lines.append(f'Committed source episodes: {counts["sources"]} / at most72 | Candidate branches: {counts["candidates"]} / at most40')
    if seal:
        for seed,pools in seal['pools'].items():lines.append(f'Seed {seed}: sealed recovery {len(pools["recovery"])}/12; finishing {len(pools["finishing_sentinel"])}/8')
    error=state.get('error') or state.get('reason')
    if error:lines.append('Reason: '+error)
    log=read(run/'DISPATCH.json').get('log')
    if log:lines.append('Log: '+log)
    lines.extend([gpu_line(),'Zero training / teacher queries. Paused/failed runs retain their exact identity.',
                  'Start, pause, resume use named BATs; F/P/R and arrow keys do not control work.'])
    return '\n'.join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','check','launch','resume','pause-main','status-main','monitor-main','main-worker'])
    parser.add_argument('--authorization-source');parser.add_argument('--once',action='store_true')
    args=parser.parse_args(argv);run=campaign.RUN
    if args.action=='prepare':
        if campaign.CONTRACT.exists() or (run/'PIPELINE_STATE.json').exists():raise ValueError('existing frozen identity retained')
        if campaign_contract.DRAFT.exists():raise ValueError('draft already exists; preserve or explicitly version preparation')
        c=campaign_contract.build();campaign_contract.validate(c);common.write_json(campaign_contract.DRAFT,c)
        print({'status':c['status'],'digest':c['digest'],'root_ids':c['root_ids'],'caps':c['caps']});return
    if args.action=='check':
        c=common.read_json(campaign.CONTRACT if campaign.CONTRACT.exists() else campaign_contract.DRAFT)
        campaign_contract.validate(c);print({'status':'PASS_PREPARED_INPUTS','launch_authorized':c['launch_authorized'],'digest':c['digest'],'caps':c['caps']});return
    if args.action in ('status-main','monitor-main'):
        if args.action=='status-main':print(snapshot(run))
        else:
            from research.p1_closeout import monitor
            monitor.snapshot=lambda path:snapshot(Path(path))
            monitor.main(['--run',str(run)]+(['--once'] if args.once else []))
        return
    if args.action=='pause-main':
        if not (run/'PIPELINE_STATE.json').exists() or (run/'RESULT.json').exists():raise ValueError('no unfinished main run to pause')
        print(cycle_control.request_pause(run,note='Manual conditional transfer pause'));return
    if args.action=='main-worker':
        c=common.read_json(campaign.CONTRACT)
        try:campaign.execute(c,resume=(run/'MANIFEST.json').exists())
        except (Paused,Exhausted) as e:print({'status':type(e).__name__,'reason':str(e)})
        return
    # This string records an existing human action; it never supplies authority
    # to an agent that has not received the corresponding launch/resume request.
    if not args.authorization_source:raise ValueError('specific human launch/resume action required')
    if (common.ROOT/'STOP').exists():raise ValueError('global manual STOP retained')
    with common.worker_session(run/'control',stage='conditional transfer dispatch reservation'):
        state=supervisor.status(run)
        if any(state[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('existing actual worker/dispatcher retained')
        if (run/'RESULT.json').exists():raise ValueError('completed experiment retained')
        if args.action=='launch':
            if (run/'PIPELINE_STATE.json').exists() or (run/'MANIFEST.json').exists():raise ValueError('existing exact run requires Resume')
            c=common.read_json(campaign_contract.DRAFT);campaign_contract.validate(c)
            if campaign.CONTRACT.exists():
                c=common.read_json(campaign.CONTRACT);campaign_contract.validate(c,authorized=True)
            else:
                c.update(status='FROZEN_AUTHORIZED_SCREEN',launch_authorized=True,authorization_source=args.authorization_source)
                c['digest']=campaign_contract.digest({k:v for k,v in c.items() if k!='digest'})
                common.write_json(campaign.CONTRACT,c)
            with (run/'PIPELINE_STATE.json').open('x',encoding='utf-8') as f:
                json.dump({'status':'READY','contract_digest':c['digest'],'current_stage':'dispatch'},f)
        else:
            if not (run/'PIPELINE_STATE.json').exists():raise ValueError('resume cannot create a run')
            c=common.read_json(campaign.CONTRACT);campaign_contract.validate(c,authorized=True)
            if state.get('contract_digest')!=c['digest']:raise ValueError('run contract changed')
            ledger=common.read_json(run/'budget_ledger.json') if (run/'budget_ledger.json').exists() else None
            if ledger and ledger['pending_query'] is not None:
                # A crash may occur after atomic query submission and before
                # clearing the ledger marker. Reconcile that exact receipt;
                # unknown/uncommitted work must still refuse resampling.
                Ledger(run,c['digest'],c['caps']).reconcile_pending()
            if (run/'STOP').exists() or (run/'PAUSE_REQUEST.json').exists():cycle_control.resume(run,note=args.authorization_source)
        stamp=time.time_ns();log=run/'logs'/f'transfer-{stamp}.log';log.parent.mkdir(parents=True,exist_ok=True)
        request=run/f'DISPATCH_REQUEST_{stamp}.json'
        common.write_json(request,{'module':'research.p1_closeout.pipeline','args':['control-induced-transfer','main-worker'],'log':str(log)})
        result=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(common.ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,check=True)
        import psutil
        pid=int(result.stdout.strip().splitlines()[-1]);created=psutil.Process(pid).create_time()
        common.write_json(run/'DISPATCH.json',{'pid':pid,'created':created,'log':str(log),'request':str(request)})
        print({'status':'DISPATCHED','pid':pid,'created':created,'run':str(run),'log':str(log)})
