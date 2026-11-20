"""Prepare and operate the finite old-state qualification; no main launch path."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
from research.skill_recovery import common,cycle_control
from research.g2_diagnostic import control as existing
from . import qualification as native


def main(argv=None):
    actual=list(sys.argv[1:] if argv is None else argv)
    if actual and actual[0] in ('prepare','check','launch','resume','pause-main','status-main','monitor-main','main-worker'):
        from .campaign_control import main as campaign_main
        return campaign_main(actual)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare-native','freeze-native','validate-native','qualify','resume-native','pause','status','monitor','worker'])
    parser.add_argument('--authorization-source');parser.add_argument('--once',action='store_true')
    args=parser.parse_args(argv);run=native.RUN
    if args.action=='prepare-native':
        if native.CONTRACT.exists() or (run/'MANIFEST.json').exists():raise ValueError('existing native identity retained')
        c=native.build();common.write_json(native.CONTRACT,c);print({'status':c['status'],'digest':c['digest']});return
    if args.action=='freeze-native':
        if not args.authorization_source or (run/'MANIFEST.json').exists():raise ValueError('specific authority before technical test required')
        c=native.build();c.update(status='FROZEN_TECHNICAL_QUALIFICATION',launch_authorized=True,authorization_source=args.authorization_source)
        c['digest']=native.digest({k:v for k,v in c.items() if k!='digest'});native.validate(c)
        if native.CONTRACT.exists():
            old=common.read_json(native.CONTRACT)
            if old['launch_authorized']:raise ValueError('already frozen technical identity retained')
            common.write_json(native.CONTRACT.with_name('NATIVE_CONTRACT_PREPARED.json'),old)
        common.write_json(native.CONTRACT,c);print({'status':c['status'],'digest':c['digest']});return
    if args.action in ('status','monitor'):
        from research.p1_closeout import monitor
        original=monitor.snapshot
        def snapshot(path):
            state=monitor.read(Path(path)/'budget_ledger.json')
            return original(path).replace('P1 research and paper closeout','Control-induced transfer / old-state native qualification')+(
                '\nTechnical scope only; no new roots, teacher actions or training.'
                f"\nControls {state.get('controls',0)}/2000 | resets {state.get('resets',0)}/4"
                f" | restores {state.get('restores',0)}/12 | H6 queries {state.get('queries',0)}/32"
                '\nElapsed time advisory; pause after this bounded known-state work unit.')
        monitor.snapshot=snapshot
        if args.action=='status':print(snapshot(run))
        else:monitor.main(['--run',str(run)]+(['--once'] if args.once else []))
        return
    if args.action=='pause':
        if not (run/'MANIFEST.json').exists() or (run/'RESULT.json').exists():raise ValueError('no open qualification to pause')
        print(cycle_control.request_pause(run,note='Manual finite-native qualification pause'));return
    c=common.read_json(native.CONTRACT);native.validate(c)
    if args.action=='validate-native':print({'status':'PASS_FROZEN_TECHNICAL_INPUTS','digest':c['digest']});return
    if args.action=='worker':
        try:native.execute(c,resume=(run/'MANIFEST.json').exists())
        except (native.Paused,native.Exhausted) as e:print({'status':type(e).__name__,'reason':str(e)})
        return
    with common.worker_session(run/'control',stage='finite native dispatch reservation'):
        status=existing.status(run)
        if any(status[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('real existing qualification process retained')
        if (run/'RESULT.json').exists():raise ValueError('closed qualification retained')
        if args.action=='resume-native':
            if not (run/'MANIFEST.json').exists():raise ValueError('resume cannot create a new run')
            if (common.ROOT/'STOP').exists():raise ValueError('global manual STOP retained')
            if (run/'STOP').exists() or (run/'PAUSE_REQUEST.json').exists():cycle_control.resume(run,note='Explicit exact native resume')
        elif (run/'MANIFEST.json').exists():raise ValueError('existing qualification requires exact resume')
        common.write_json(run/'PIPELINE_STATE.json',{'status':'READY','contract_digest':c['digest'],'current_stage':'native qualification'})
        stamp=time.time_ns();log=run/'logs'/f'qualification-{stamp}.log';log.parent.mkdir(parents=True,exist_ok=True)
        request=run/f'DISPATCH_REQUEST_{stamp}.json'
        common.write_json(request,{'module':'research.p1_closeout.pipeline','args':['control-induced-transfer','worker'],'log':str(log)})
        result=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(common.ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,check=True)
        import psutil
        pid=int(result.stdout.strip().splitlines()[-1]);created=psutil.Process(pid).create_time()
        common.write_json(run/'DISPATCH.json',{'pid':pid,'created':created,'log':str(log),'request':str(request)})
        print({'status':'DISPATCHED_TECHNICAL_ONLY','pid':pid,'created':created,'run':str(run),'log':str(log)})


if __name__=='__main__':main()
