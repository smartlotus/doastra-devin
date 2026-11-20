"""Read-only terminal view. No control writes, launch, pause or resume commands."""
from __future__ import annotations
import datetime
import json
import os
from pathlib import Path
import time

from .worker import RUN,PLAN,REPORT


def read_optional(path):
    try:return json.loads(Path(path).read_text(encoding='utf8')),None
    except FileNotFoundError:return None,None
    except (OSError,ValueError) as exc:return None,f'{Path(path).name}: {exc}'


def owner_live(token):
    if not token:return False
    import psutil
    try:return abs(psutil.Process(int(token['pid'])).create_time()-float(token['created']))<.01
    except (psutil.NoSuchProcess,KeyError,ValueError):return False
    except psutil.AccessDenied:return None


def snapshot(run=RUN,now=None,alive=owner_live):
    now=time.time() if now is None else now;run=Path(run)
    result={'run':str(run),'observed_unix':now,'read_errors':[]}
    for key,name in [('budget','BUDGET.json'),('pipeline','PIPELINE_STATE.json'),('heartbeat','heartbeat.json'),
                     ('owner','owner.json'),('result','RESULT.json')]:
        value,error=read_optional(run/name);result[key]=value or {}
        if error:result['read_errors'].append(error)
    state=result['budget'];token=result['owner'];status=state.get('status','NOT_PREPARED')
    result['owner_alive']=alive(token)
    result['status']=status
    result['launch_transport']={}
    transport_folder=run.parent.parent/'.runtime'/run.name
    if transport_folder.is_dir():
        candidates=sorted(transport_folder.glob('*_dispatch.json'),key=lambda p:p.stat().st_mtime,reverse=True)
        if candidates:
            dispatch,error=read_optional(candidates[0])
            if dispatch:
                result['launch_transport']=dispatch
                result['launch_transport']['wrapper_alive']=alive(dispatch)
                if status=='PREPARED' and alive(dispatch):result['status']='STARTING_WAIT_WORKER_ACK'
                log=Path(dispatch.get('log',''))
                exit_path=log.with_name(log.stem+'_exit.json') if str(log)!='.' else None
                exit_record,_=read_optional(exit_path) if exit_path else (None,None)
                if status=='PREPARED' and exit_record and exit_record.get('returncode'):
                    result['status']='STARTUP_REFUSED_SEE_LOG'
                    result['launch_transport']['exit']=exit_record
            if error:result['read_errors'].append(error)
    if status=='RUNNING' and result['owner_alive'] is False:result['status']='OWNER_MISSING_CHECK_LOG'
    result['pause_requested']=(run/'STOP').exists()
    if status=='RUNNING' and result['pause_requested']:result['status']='PAUSE_REQUESTED_WAIT_SAFE_BOUNDARY'
    hb=result['heartbeat'];observed=state.get('observed_unix')
    result['heartbeat_age_s']=max(0.,now-observed) if isinstance(observed,(float,int)) else None
    result['heartbeat_stale']=result['heartbeat_age_s'] is not None and result['heartbeat_age_s']>120
    result['stage']=hb.get('stage') if status=='RUNNING' else state.get('stage',state.get('phase','not started'))
    result['updates']=state.get('step',0);used=state.get('used',{})
    result['used']=used
    result['qualification_optimizer_calls']=3 if (run.parent.parent/'reports/smolvla_compact_pilot_20261018/ACTUAL_RESTORE_QUALIFICATION.json').is_file() else used.get('qualification_updates',0)
    rows=[]
    try:
        # Training history max1000 short rows; no model arrays are touched.
        for line in (run/'TRAINING.jsonl').read_text(encoding='utf8').splitlines():
            try:rows.append(json.loads(line))
            except ValueError:pass
    except (FileNotFoundError,OSError):pass
    result['latest_training']=rows[-1] if rows else {}
    spent=state.get('spent_s',{})
    result['spent_s']=spent;result['total_spent_s']=sum(v for v in spent.values() if isinstance(v,(float,int)))
    train_s=spent.get('training',0);step=result['updates']
    result['training_update_s']=train_s/step if step and train_s>0 else None
    # Same observed work, no assumed success/promotion or cross-stage speedup.
    result['training_eta_to_250_s']=result['training_update_s']*max(0,250-step) if result['training_update_s'] is not None else None
    result['training_eta_to_1000_s']=result['training_update_s']*max(0,1000-step) if result['training_update_s'] is not None else None
    result['closed_loop_rows']={}
    for endpoint in (0,250,1000):
        ev,error=read_optional(run/f'EVALUATION_{endpoint}.json')
        if ev:result['closed_loop_rows'][str(endpoint)]={k:ev.get(k) for k in ('registered','valid_n','success','legal_rate')}
        if error:result['read_errors'].append(error)
    result['reason']=state.get('reason') or result['result'].get('disposition')
    try:
        import psutil
        result['resources']={'free_disk_bytes':psutil.disk_usage(str(run)).free,'available_ram_bytes':psutil.virtual_memory().available}
    except Exception as exc:result['resources']={'error':str(exc)}
    return result


def duration(seconds):
    if seconds is None:return 'UNKNOWN'
    seconds=max(0,int(seconds));return f'{seconds//3600:02}:{seconds//60%60:02}:{seconds%60:02}'


def render(view,width=100):
    b=view['budget'];u=view['used'];latest=view['latest_training'];hb=view['heartbeat']
    pct=min(1.,view['updates']/250);bar='='*int(pct*30)+'.'*(30-int(pct*30))
    lines=['SMOLVLA COMPACT PILOT — READ ONLY / 只读实时监控',
        datetime.datetime.fromtimestamp(view['observed_unix']).strftime('Updated %Y-%m-%d %H:%M:%S  (refresh 2 seconds)'),
        f"Run: {view['run']}",f"State: {view['status']}  Stage: {view['stage']}",
        f"Worker: PID {view['owner'].get('pid','--')}  alive={view['owner_alive']}  created={view['owner'].get('created','--')}",
        f"Heartbeat age: {duration(view['heartbeat_age_s'])}  {'STALE: inspect owner/log; do not restart blindly' if view['heartbeat_stale'] else ''}",
        '',f"Training [{bar}] {view['updates']}/250 first gate (conditional maximum 1000)",
        f"Actual optimizer calls: scientific {u.get('optimizer_updates',0)} /1000; engineering recovery test {view['qualification_optimizer_calls']} /3",
        f"Loss: {latest.get('loss','--')}  grad norm: {latest.get('grad_norm_before_clip','--')}  LR: {latest.get('lr','--')}",
        f"Evaluation episodes: {u.get('episodes_committed',0)}/36  root: {hb.get('case_key','--')}  control in episode: {hb.get('episode_step',0)}",
        f"Controls {u.get('controls',0)}/36000  chunk queries {u.get('chunk_queries',0)}/6012  validation forwards {u.get('validation_forwards',0)}/252",
        f"Spent: total {duration(view['total_spent_s'])}; training {duration(view['spent_s'].get('training',0))}; eval {duration(view['spent_s'].get('evaluation',0))}",
        f"ETA training only: to250 {duration(view['training_eta_to_250_s'])}; to1000 {duration(view['training_eta_to_1000_s'])} (if promoted; excludes evaluation)",
        'Wall caps: first250 training 00:30:00; all training 02:00:00; evaluation 01:00:00; whole worker 03:20:00',
        '']
    resource=view['resources']
    if 'free_disk_bytes' in resource:
        lines.append(f"Disk free {resource['free_disk_bytes']/2**30:.2f} GiB (floor2); RAM available {resource['available_ram_bytes']/2**30:.2f} GiB")
    lines.extend([f"Recorded new output: {b.get('output_bytes',0)/2**30:.3f}/4 GiB",f"Pending work: {b.get('pending')}"])
    for key,row in view['closed_loop_rows'].items():lines.append(f"Endpoint {key}: {row['success']}/{row['valid_n']} valid successes; registered {row['registered']}; action legal rate {row['legal_rate']}")
    if view['reason']:lines.extend(['',f"Result/error: {view['reason']}"])
    if view.get('launch_transport'):
        transport=view['launch_transport']
        lines.append(f"Launch wrapper PID {transport.get('pid')} alive={transport.get('wrapper_alive')}  log: {transport.get('log')}")
    if view['read_errors']:lines.append('Read issue: '+'; '.join(view['read_errors']))
    lines.extend(['','Q / Esc: close THIS monitor only. F/R/P and arrows do not control training.',
        'Pause: Pause_SmolVLA_Compact.bat  |  Resume: Resume_SmolVLA_Compact.bat',
        'Pause boundary: one optimizer step / validation block / episode (up to1000 controls).',
        'Closing GPT, launcher or this monitor does not stop the detached worker.'])
    return '\n'.join(lines)


def key_action(first,next_key=None):
    # Windows scan-code prefixes must be consumed before interpreting a letter.
    if first in ('\x00','\xe0'):return 'ignore'
    return 'close' if first.lower()=='q' or first=='\x1b' else 'ignore'


def main(once=False):
    if os.name=='nt':
        import ctypes
        try:
            handle=ctypes.windll.kernel32.GetStdHandle(-11);mode=ctypes.c_ulong()
            if ctypes.windll.kernel32.GetConsoleMode(handle,ctypes.byref(mode)):
                ctypes.windll.kernel32.SetConsoleMode(handle,mode.value|4)
        except Exception:pass
    try:
        while True:
            view=snapshot();print(('' if once else '\x1b[2J\x1b[H')+render(view),flush=True)
            if once:return
            until=time.monotonic()+2
            while time.monotonic()<until:
                if os.name=='nt':
                    import msvcrt
                    if msvcrt.kbhit():
                        first=msvcrt.getwch()
                        second=msvcrt.getwch() if first in ('\x00','\xe0') else None
                        if key_action(first,second)=='close':return
                time.sleep(.1)
    except KeyboardInterrupt:return
