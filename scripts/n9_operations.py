"""N9 operator driver: existing control reservations plus gated, serial stage dispatch."""
from __future__ import annotations
import argparse
import datetime as dt
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from spatial.core import inside,read_json,write_json,file_hash
from spatial.control import Controller,process_identity,process_alive,safe_json
import n9_spatial_eval as n9

RECOVERY_CONFIG=ROOT/'plans/20260922_next_stage/RECOVERY_PROBE_CONFIG.json'
RECOVERY_CONTROL=ROOT/'.runtime/n9_intracell_control'
# DETACHED, not merely invisible: a console child is terminated when its window closes, and closing
# the launcher window on 2026-09-22 killed supervisor, coordinator and rollout child together at
# 78/100 episodes inside one cell with no traceback and no chance to record the stop.
DETACHED_FLAGS=(subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP) if os.name=='nt' else 0


def now():return dt.datetime.now(dt.timezone.utc).isoformat()


def target_run():
    config=n9.validate(n9.load_config())
    return ROOT/n9.suggested_run(config)


def related_operations(run):
    result=[]
    for path in (ROOT/'.runtime/control/operations').glob('*'):
        request=safe_json(path/'request.json')
        if request.get('command')=='n9-chain' and request.get('run')==str(run):result.append(path)
    return sorted(result,reverse=True)


def ensure_committed():
    paths=list(n9.n9_source_manifest()['runtime'])+[
        'scripts/n9_monitor.py','scripts/n9_spatial_report.py','configs/n9_spatial_response.json',
        str(RECOVERY_CONFIG.relative_to(ROOT))]
    check=subprocess.run(['git','ls-files','--error-unmatch','--',*paths],cwd=ROOT,capture_output=True,text=True)
    if check.returncode:raise RuntimeError('N9 runtime/control sources must be committed before dispatch')
    check=subprocess.run(['git','diff','--quiet','HEAD','--',*paths],cwd=ROOT)
    if check.returncode:raise RuntimeError('N9 runtime/control sources changed after the reviewed commit')
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()


def check_gpu_idle():
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                          capture_output=True,text=True,timeout=10,check=True)
    gpu_pids=[int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]
    if any(pid!=os.getpid() for pid in gpu_pids):raise RuntimeError(f'GPU workers already active: {gpu_pids}')
    # Project ownership is protected by Controller/ProjectLock. Unrelated CPU
    # Python processes are not GPU ownership evidence, regardless of their names.


def dispatch(resume=False, recovery_only=False):
    run=target_run();controller=Controller(ROOT)
    with controller.dispatch_lock():
        if controller.active():raise RuntimeError('an existing project worker or launch request is active')
        revision=ensure_committed()
        probe=ROOT/n9.load_config(RECOVERY_CONFIG)['rehearsal']['root']
        if not resume and ((run/'state.json').exists() or (probe/'state.json').exists()):
            raise RuntimeError(f'{run} has state recorded from an earlier N9 run: Start will not reuse '
                               f'it. Inspect its heartbeat and recovery tickets, then use Resume '
                               f'(恢复N9.bat, or scripts/n9_operations.py --resume), which is bound to '
                               f'the recorded path and to nothing else.')
        if n9.resume_support.stop_requested(ROOT) and not resume:raise RuntimeError('STOP is set; inspect and explicitly Resume')
        operation=controller.operations/('n9_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
        request={'command':'n9-chain','run':str(run),'config':str(n9.CONFIG),
                 'recovery_config':str(RECOVERY_CONFIG),'resume':resume,'recovery_only':recovery_only,
                 'requested_at':now(),'git_commit':revision,
                 'sources':n9.n9_source_manifest()['runtime'],
                 'config_hash':file_hash(n9.CONFIG),'recovery_config_hash':file_hash(RECOVERY_CONFIG)}
        write_json(operation/'request.json',request)
        write_json(operation/'reservation.json',{'at':time.time(),'owner':process_identity(os.getpid())})
        with (operation/'supervisor.log').open('xb') as log:
            child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--worker',str(operation)],
                                   cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                   creationflags=DETACHED_FLAGS,close_fds=True)
        write_json(operation/'worker_identity.json',process_identity(child.pid))
        return {'operation':str(operation),'worker':process_identity(child.pid),'run':str(run)}


def pause():
    run=target_run();probe=ROOT/n9.load_config(RECOVERY_CONFIG)['rehearsal']['root']
    lock=safe_json(ROOT/'.runtime/campaign.lock')
    if lock and process_alive(lock) and lock.get('run') not in (str(run),str(probe)):
        raise RuntimeError('another stage owns the project; N9 pause will not affect it')
    request={'requested':now(),'stage':'n9','reason':'operator pause'}
    for operation in related_operations(run):
        status=safe_json(operation/'status.json')
        if process_alive(safe_json(operation/'worker_identity.json')) or process_alive(status.get('child')):
            write_json(operation/'STOP',request,overwrite=True)
    write_json(ROOT/'STOP',request,overwrite=True)
    # The recovery probe's own marker is polled by a probe that is still rolling out. Left behind in
    # a finished probe directory it is not inert: n9_recovery_check.verify_complete reads it back as
    # 'the recovery marker is still set after claimed completion', and because the launch gate
    # re-derives that acceptance every time, one stray marker refuses the frozen matrix forever.
    probe_state=safe_json(probe/'state.json')
    if probe_state.get('children') or process_alive(probe_state.get('coordinator')):
        write_json(RECOVERY_CONTROL/'STOP',request,overwrite=True)
    return {'status':'PAUSE_REQUESTED','run':str(run)}


def check_request(request):
    if request.get('command')!='n9-chain' or Path(request['run'])!=target_run():
        raise RuntimeError('operation target is not the registered matrix path')
    if file_hash(n9.CONFIG)!=request['config_hash'] or file_hash(RECOVERY_CONFIG)!=request['recovery_config_hash']:
        raise RuntimeError('configuration drift since dispatch')
    if n9.n9_source_manifest()['runtime']!=request['sources']:
        raise RuntimeError('runtime drift since dispatch')


def report_complete(run, folder):
    if not (folder/'OUTPUT_HASHES.json').exists():return False
    manifest=read_json(folder/'OUTPUT_HASHES.json')
    for name,expected in manifest.items():
        if file_hash(inside(folder,folder/name))!=expected:raise RuntimeError('existing final report output drift')
    report=read_json(folder/'REPORT.json')
    if (report.get('mode')!='final' or report.get('run')!=str(run) or report.get('cells_pass')!=78
            or report.get('episodes_attempted')!=7800 or not report.get('input_hashes')):
        raise RuntimeError('existing output is not the complete report for this run')
    for name,expected in report['input_hashes'].items():
        if file_hash(inside(run,run/name))!=expected:raise RuntimeError('existing final report input drift')
    return True


def run_worker(operation):
    operation=inside(ROOT,operation);request=read_json(operation/'request.json')
    run=Path(request['run']);probe_config=n9.load_config(RECOVERY_CONFIG);probe=ROOT/probe_config['rehearsal']['root']
    evidence=n9.load_config()['acceptance_evidence']['recovery']
    snapshot=ROOT/evidence['snapshot'];acceptance=ROOT/evidence['receipt']
    owner=process_identity(os.getpid());counter=0

    def status(phase,child=None,error=None):
        value={'status':phase,'updated':now(),'supervisor':owner,'child':child,'run':str(run),
               'recovery_run':str(probe),'git_commit':request['git_commit']}
        if error:value['error']=error
        write_json(operation/'status.json',value,overwrite=True)

    def stopped():return (operation/'STOP').exists() or n9.resume_support.stop_requested(ROOT)

    def wait_gpu_idle():
        deadline = time.monotonic() + 600
        while True:
            if stopped():raise n9.batched.Paused('operator STOP while waiting for GPU')
            try:
                check_gpu_idle()
                return
            except RuntimeError as exc:
                if 'GPU workers already active' not in str(exc) or time.monotonic() >= deadline:
                    raise
                status('WAITING_GPU', error=str(exc))
                time.sleep(5)

    def phase(name,script,arguments,allowed=(0,)):
        nonlocal counter
        if stopped():raise n9.batched.Paused('operator STOP; downstream stages were not started')
        check_request(request)
        if script=='n9_spatial_eval.py' and any(flag in arguments for flag in ('--launch','--freeze')):
            wait_gpu_idle()
        counter+=1
        logpath=operation/f'{counter:02d}_{name}.log'
        with logpath.open('xb') as log:
            child=subprocess.Popen([sys.executable,'-u','-B',str(ROOT/'scripts'/script),*arguments],
                                   cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                   creationflags=DETACHED_FLAGS)
            identity=process_identity(child.pid);last=0.
            while child.poll() is None:
                if time.monotonic()-last>5:status(name,identity);last=time.monotonic()
                time.sleep(.5)
        status(name)
        if stopped():raise n9.batched.Paused('operator STOP acknowledged at the existing boundary')
        if child.returncode not in allowed:
            raise RuntimeError(f'{name} exited {child.returncode}; inspect {logpath}')
        return child.returncode

    try:
        status('CHECKING');check_request(request)
        if request['resume']:
            # Explicit operator resume. No marker is cleared by the observer or a phase transition.
            lock=safe_json(ROOT/'.runtime/campaign.lock')
            if lock and process_alive(lock):raise RuntimeError('live project lock still exists')
            if n9.resume_support.stop_requested(ROOT):(ROOT/'STOP').unlink()
        if stopped():raise n9.batched.Paused('operator STOP')
        wait_gpu_idle()
        recovery_args=['--launch','--rehearsal','--authorize-rehearsal','--config',str(RECOVERY_CONFIG),
                       '--control-root',str(RECOVERY_CONTROL)]
        if not acceptance.is_file():
            if not snapshot.is_file():
                if safe_json(probe/'heartbeat.json').get('status')=='COMPLETE':
                    raise RuntimeError('recovery finished without a paused snapshot; do not fabricate acceptance')
                phase('RECOVERY_TO_PAUSE','n9_spatial_eval.py',recovery_args,allowed=(3,))
                phase('CAPTURE_PAUSE','n9_recovery_check.py',
                      ['--capture-paused','--run',str(probe),'--config',str(RECOVERY_CONFIG),'--out',str(snapshot)])
            phase('RECOVERY_RESUME','n9_spatial_eval.py',recovery_args)
            phase('VERIFY_RECOVERY','n9_recovery_check.py',
                  ['--verify-complete','--run',str(probe),'--config',str(RECOVERY_CONFIG),
                   '--snapshot',str(snapshot),'--out',str(acceptance)])
        if not (run/'frozen_protocol.json').is_file():
            n9.verify_recovery_acceptance(n9.load_config())
        if request['recovery_only']:status('RECOVERY_ACCEPTED');return 0
        if not (run/'frozen_protocol.json').is_file():
            phase('PREFLIGHT','n9_spatial_eval.py',['--preflight'])
            phase('FREEZE','n9_spatial_eval.py',['--freeze','--run',str(run)])
        wait_gpu_idle()
        summary=n9.summary_of(run,n9.load_config())
        if safe_json(run/'heartbeat.json').get('status')!='COMPLETE' or summary['cells_pass']!=78:
            phase('FORMAL_EVALUATION','n9_spatial_eval.py',['--launch','--confirm-frozen','--run',str(run)])
        else:n9.require_frozen(run,n9.load_config())
        output=ROOT/'reports'/run.name/'final'
        if not report_complete(run,output):
            phase('FINAL_REPORT','n9_spatial_report.py',['--run',str(run),'--final','--out',str(output)])
            if not report_complete(run,output):raise RuntimeError('report command returned without a verified final package')
        status('COMPLETE');return 0
    except n9.batched.Paused as exc:
        status('PAUSED',error=str(exc));return 3
    except Exception as exc:
        status('FAILED',error=f'{type(exc).__name__}: {exc}');raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--start',action='store_true');action.add_argument('--resume',action='store_true')
    action.add_argument('--pause',action='store_true');action.add_argument('--status',action='store_true')
    action.add_argument('--worker');parser.add_argument('--recovery-only',action='store_true')
    args=parser.parse_args(argv)
    if args.worker:return run_worker(args.worker)
    if args.start or args.resume:result=dispatch(args.resume,args.recovery_only)
    elif args.pause:result=pause()
    else:
        run=target_run();ops=related_operations(run)
        result={'run':str(run),'operation':str(ops[0]) if ops else None,
                'status':safe_json(ops[0]/'status.json') if ops else {},
                'formal_heartbeat':safe_json(run/'heartbeat.json')}
    print(__import__('json').dumps(result,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
