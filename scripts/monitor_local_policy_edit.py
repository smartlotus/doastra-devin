"""Independent read-only observer; no launch/pause/resume path."""
import argparse,json,time,os,subprocess
from pathlib import Path
import psutil

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/local_policy_edit_20261012'


def read(path):
    try:return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return {}


def snapshot():
    state=read(RUN/'PIPELINE_STATE.json');hb=read(RUN/'evaluation/heartbeat.json');owner=read(RUN/'owner.json')
    live=False
    try:live=abs(psutil.Process(owner['pid']).create_time()-owner['created'])<.01
    except (KeyError,psutil.Error):pass
    cfg=read(ROOT/'plans/20261012_local_policy_edit/CONTRACT.json');cells=cfg.get('states',[])
    rows={}
    for p in (RUN/'evaluation/units/evaluation').glob('*.json'):
        r=read(p).get('row',{});rows[(r.get('model'),r.get('state_id'))]=r
    lines=['LOCAL POLICY EDIT | base / always-on residual / protected residual',str(RUN),
           f"Status: {state.get('status','NOT LAUNCHED')} | PID: {owner.get('pid','--')} | verified live: {live}",
           f"Committed: {len(rows)}/{cfg.get('episodes',18)} | current policy: {hb.get('model','--')}"]
    cell=next((c for c in cells if c['id']==hb.get('state_id')),None)
    if cell:
        step=hb.get('episode_step',0);phase='REPLAY PREFIX (no new policy call yet)' if step<cell['cut_step'] else 'AUTONOMOUS CONTINUATION'
        lines.append(f"State: {cell['id']} | step {step}/{cell['cut_step']+cell['continuation_steps']} | {phase}")
    age=time.time()-(RUN/'evaluation/heartbeat.json').stat().st_mtime if (RUN/'evaluation/heartbeat.json').exists() else None
    lines.append(f"Heartbeat age: {age:.1f}s" if age is not None else 'Heartbeat age: unknown')
    lines.extend(['','Policy          Recovery A   Recovery B   Old skill'])
    for name in cfg.get('models',[]):
        values=[]
        for c in cells:
            row=rows.get((name,c['id']));values.append('--' if row is None else 'SUCCESS' if row['success'] else 'FAILED')
        lines.append(f"{name:<15} "+' '.join(f'{v:<12}' for v in values))
    count=read(RUN/'evaluation/CALLS.json').get('attempted',0)
    ledger=read(RUN/'evaluation/budget_ledger.json')
    lines+=['',f"Attempted student calls: {count}/{cfg.get('max_forward_attempts','--')} | new teacher queries: 0 | optimizer updates: 0",
            f"Charged elapsed: {ledger.get('spent_seconds',0)/60:.1f}min (advisory; not a scientific failure threshold)"]
    try:lines.append('GPU util / used memory: '+subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],text=True,timeout=3).strip())
    except (OSError,subprocess.SubprocessError):lines.append('GPU telemetry: unavailable')
    if state.get('last_error'):lines.append('Error: '+state['last_error'])
    if state.get('pause_reason'):lines.append('Pause reason: '+state['pause_reason'])
    dispatch=read(RUN/'DISPATCH.json');lines.append('Log: '+dispatch.get('log','--'))
    lines.append('Q closes this view only. No control keys; worker remains independent.')
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');args=parser.parse_args()
    while True:
        print(('' if args.once else '\x1b[2J\x1b[H')+snapshot(),flush=True)
        if args.once:return
        for _ in range(20):
            if os.name=='nt':
                import msvcrt
                if msvcrt.kbhit():
                    first=msvcrt.getch()
                    if first in (b'\x00',b'\xe0'):msvcrt.getch()
                    elif first.lower()==b'q':return
            time.sleep(.1)


if __name__=='__main__':main()
