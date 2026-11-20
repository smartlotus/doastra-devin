import time
from pathlib import Path
from research.skill_recovery import common
from research.g2_diagnostic.control import status
from research.p1_closeout import monitor as base


def snapshot(run):
    run=Path(run);state=status(run);target=Path(state.get('current_run',run))
    hb=base.read(target/'heartbeat.json');budget=base.read(target/'budget_ledger.json')
    live=any(state[k] for k in ('owner_alive','dispatch_alive','launcher_alive'))
    observed='WORKER_EXITED — review exact run' if state['status'] in ('RUNNING','READY','WAITING_RESOURCE') and not live else state['status']
    token=base.read(run/'DISPATCH.json')
    lines=['N27 ANGULAR SUPERVISION — read-only; Q closes monitor',str(run),
        f"Observed:{observed} | persisted:{state['status']} | live:{live}",
        f"PID:{token.get('pid','--')} | creation:{token.get('created','--')}",
        f"Stage:{state.get('current_stage','--')} | complete:{len(state.get('stages',{}))}/6"]
    if (target/'heartbeat.json').exists():lines.append(f"Heartbeat:{hb.get('updated_utc','--')} | age:{time.time()-(target/'heartbeat.json').stat().st_mtime:.1f}s")
    for key in ('samples_done','samples_planned','updates','updates_planned','loss','episodes_done','episodes_planned','state_id','model','episode_step','reason','resource_wait_seconds'):
        if key in hb:lines.append(f'{key}:{hb[key]}')
    if budget:lines.append(f"Accumulated:{budget['spent_seconds']:.1f}s | estimate:{budget['cap_seconds']:.1f}s (advisory, no time stop)")
    checkpoint=base.read(target/'CHECKPOINT.json').get('current',{})
    if checkpoint:lines.append(f"Saved update:{checkpoint['step']} | SHA:{checkpoint['sha256'][:12]}")
    paused=any((p/'STOP').exists() or (p/'PAUSE_REQUEST.json').exists() for p in (common.ROOT,run,target))
    lines.append('Pause:'+('requested; saving at safe boundary' if paused and live else 'paused' if paused else 'not requested'))
    if state.get('last_error'):lines.append('Technical error:'+state['last_error'])
    lines.append('Log:'+token.get('log','--'))
    from scripts.rbc_monitor import gpu_line
    lines += [gpu_line(),'Fixed work:4x200 updates;12 known-state continuations;zero teacher sampling.',
        'No launch/pause/resume keys. Use named BATs for control.']
    return '\n'.join(lines)


def main(argv=None):
    base.snapshot=snapshot
    return base.main(argv)
