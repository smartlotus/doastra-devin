"""Read-only N9 monitor. Start/pause/resume are available only through BAT/CLI controls."""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from spatial.control import safe_json,process_alive
import n9_operations as ops
import n9_spatial_eval as n9


TERMINAL_PHASES=('NOT_STARTED','COMPLETE','PAUSED','FAILED','STOP','TOTAL_BUDGET','RECOVERY_ACCEPTED')


def read_control_key(reader):
    """Windows arrow/function keys have a prefix plus a scan code, not a letter.

    Down-arrow's scan code is 'P': treating it as text silently requests pause.
    """
    key = reader()
    if key in ('\x00', '\xe0'):
        reader()
        return None
    return 'q' if key.lower() == 'q' else None


def phase_of(status,alive):
    """A phase name in a status file is not evidence of a live run; the process identities are."""
    return status if (alive or not status or status in TERMINAL_PHASES) else 'INTERRUPTED'


def snapshot():
    formal=ops.target_run();operations=ops.related_operations(formal)
    operation=operations[0] if operations else None
    state=safe_json(operation/'status.json') if operation else {}
    config=n9.load_config();recovery=ROOT/n9.load_config(ops.RECOVERY_CONFIG)['rehearsal']['root']
    run=formal if (formal/'manifest.json').exists() else recovery
    view=config if run==formal else n9.rehearsal_view(n9.load_config(ops.RECOVERY_CONFIG))
    heartbeat=safe_json(run/'heartbeat.json');live=safe_json(run/'state.json')
    cells=n9.matrix(view);rows=[]
    for cell in cells:
        folder=run/cell['id'];gate=safe_json(folder/'gate.json');progress=safe_json(folder/'progress.json')
        committed=gate.get('observed',progress.get('episodes_committed',0))
        rows.append({'cell':cell['id'],'gate':gate.get('verdict','-'),'committed':committed,
                     'expected':view['evaluation']['count_per_cell'],'batch':progress.get('batch_number'),
                     'batches':progress.get('batches'),'tick':progress.get('tick'),
                     'limit':progress.get('tick_limit'),'updated':progress.get('updated'),
                     'successes':gate.get('successes'),'valid':gate.get('valid')})
    supervisor_alive=process_alive(state.get('supervisor'));child_alive=process_alive(state.get('child'))
    compute_alive=any(process_alive(child) for child in live.get('children',[]))
    return {'run':str(run),'scope':'FORMAL' if run==formal else 'DEVELOPMENT RECOVERY',
            'operation':str(operation) if operation else None,
            'phase':phase_of(state.get('status','NOT_STARTED'),supervisor_alive or child_alive or compute_alive),
            'error':state.get('error'),'supervisor_alive':supervisor_alive,
            'child_alive':child_alive,'heartbeat':heartbeat,'recorded_status':state.get('status'),
            'compute_alive':compute_alive,
            'seconds':n9.budget_used(live),'cap_hours':n9.resume_support.cap_hours(run,view),
            'pending_downtime':n9.unaccounted_downtime(live),
            'pause_requested':n9.resume_support.stop_requested(ROOT) or bool(operation and (operation/'STOP').exists()),
            'pause_reason':safe_json(ROOT/'STOP').get('reason') or safe_json(ROOT/'STOP').get('note'),
            'rows':rows,'committed':sum(row['committed'] for row in rows),
            'expected':view['evaluation']['num_episodes']}


def render(data,height=30):
    rows=data['rows'];current=data['heartbeat'].get('cell','')
    index=next((i for i,row in enumerate(rows) if row['cell']==current),0)
    capacity=max(3,height-12);start=max(0,min(index-2,len(rows)-capacity));shown=rows[start:start+capacity]
    lines=['N9 READ-ONLY MONITOR   Use Start/Resume/Pause BAT files | Q=close monitor',
           f'{data["scope"]} | phase {data["phase"]} | supervisor {data["supervisor_alive"]} coordinator {data["child_alive"]} worker {data["compute_alive"]}',
           data['run'],
           f'Episodes {data["committed"]}/{data["expected"]} | cells {sum(r["gate"]=="PASS" for r in rows)}/{len(rows)} PASS | '
           f'active {data["seconds"]/3600:.2f}/{data["cap_hours"]} h | pause {data["pause_requested"]}']
    if data['phase']=='INTERRUPTED':
        lines.append(f'INTERRUPTED: {data["recorded_status"]} was recorded but no process behind it is '
                     f'alive, so nothing is running. Use Resume BAT for the Resume '
                     f'entry, bound to the recorded path. Downtime a resume still charges: '
                     f'{data.get("pending_downtime",0.)/3600:.2f} h.')
    lines.append('CELL                                      RECORDS     BATCH    STEP       GATE')
    lines.append('-'*86)
    for row in shown:
        batch=f'{row["batch"]}/{row["batches"]}' if row['batch'] else '-'
        tick=f'{row["tick"]}/{row["limit"]}' if row['tick'] is not None else '-'
        lines.append(f'{row["cell"]:<41} {row["committed"]:>3}/{row["expected"]:<3} {batch:>9} {tick:>10} {row["gate"]:>7}')
    if data['error']:lines+=['Last error: '+data['error']]
    if data.get('pause_reason'):lines+=['Pause request: '+str(data['pause_reason'])]
    lines+=['STOP waits for the current atomic unit. Closing this window does not stop the run: '
            'the coordinator is detached from it; use Pause BAT to pause.',
            'S1 short-term paper COMPLETE | L1 ongoing | no policy-effectiveness claim from PASS.']
    return '\n'.join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--snapshot',action='store_true')
    parser.add_argument('--json',action='store_true');args=parser.parse_args(argv)
    if args.snapshot or not sys.stdout.isatty():
        data=snapshot();print(json.dumps(data,indent=2) if args.json else render(data));return
    message='';sys.stdout.write('\x1b[?1049h')
    try:
        while True:
            try:
                frame=render(snapshot(),shutil.get_terminal_size((110,35)).lines-2)
            except (OSError,ValueError,KeyError) as exc:frame='Snapshot temporarily unavailable: '+str(exc)
            sys.stdout.write('\x1b[H\x1b[2J'+frame+'\n'+message);sys.stdout.flush()
            if os.name=='nt':
                import msvcrt
                if msvcrt.kbhit():
                    key=read_control_key(msvcrt.getwch)
                    if key=='q':return
            time.sleep(1)
    except KeyboardInterrupt:pass
    finally:sys.stdout.write('\x1b[?1049l');sys.stdout.flush()


if __name__=='__main__':main()
