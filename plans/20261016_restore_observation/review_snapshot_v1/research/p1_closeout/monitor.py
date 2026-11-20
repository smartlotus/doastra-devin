"""Read-only P1 monitor; all extended keys are consumed, only Q closes it."""
import argparse
import json
import os
import time
from pathlib import Path
from .contract import RUN


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (ValueError,OSError):return {}


def snapshot(run):
    from research.skill_recovery import common
    from scripts.rbc_monitor import gpu_line
    run=Path(run);state=read(run/'PIPELINE_STATE.json')
    lines=['P1 research and paper closeout — observation only; Q closes monitor',str(run),
           f"Status: {state.get('status','PREPARED_NOT_LAUNCHED')} | owner alive: {common.owner_alive(run)}"]
    records=state.get('stages',{})
    lines.append(f"Stages: {sum(r.get('status')=='COMPLETE' for r in records.values())} complete | current: {state.get('current_stage','--')}")
    target=Path(state.get('current_run',run))
    for _ in range(3):
        hb=read(target/'heartbeat.json');lines.append('Run: '+str(target))
        age=time.time()-(target/'heartbeat.json').stat().st_mtime if (target/'heartbeat.json').exists() else None
        lines.append(f"Heartbeat: {hb.get('updated_utc','--')} | age: {round(age,1) if age is not None else 'unknown'} s")
        for key in ('stage','status','updates','updates_planned','loss','episodes_done','episodes_planned','seed','episode_step','samples_done','samples_planned','last_error'):
            if key in hb:lines.append(f'{key}: {hb[key]}')
        budget=read(target/'budget_ledger.json')
        if budget:lines.append(f"Charged wall time: {budget.get('spent_seconds',0)/3600:.2f} / {budget.get('cap_seconds',0)/3600:.2f} h")
        pause=(target/'STOP').exists() or (run/'STOP').exists()
        lines.append('Pause: '+('requested; waiting for safe boundary' if pause and common.owner_alive(run) else 'paused' if pause else 'not requested'))
        if not hb.get('current_run') or Path(hb['current_run'])==target:break
        target=Path(hb['current_run'])
    current=records.get(state.get('current_stage'),{})
    if current.get('log'):lines.append('Log: '+current['log'])
    lines.append(gpu_line())
    lines.append('No launch/pause/resume keys. Failed/budget-exhausted stages retain their exact run.')
    return '\n'.join(lines)


def key_is_quit(reader):
    first=reader()
    if first in (b'\x00',b'\xe0'):
        reader();return False
    return first.lower()==b'q'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',default=str(RUN));parser.add_argument('--once',action='store_true')
    args=parser.parse_args(argv)
    while True:
        text=snapshot(args.run)
        print(('' if args.once else '\x1b[2J\x1b[H')+text,flush=True)
        if args.once:return 0
        for _ in range(20):
            if os.name=='nt':
                import msvcrt
                if msvcrt.kbhit() and key_is_quit(msvcrt.getch):return 0
            time.sleep(.1)


if __name__=='__main__':raise SystemExit(main())
