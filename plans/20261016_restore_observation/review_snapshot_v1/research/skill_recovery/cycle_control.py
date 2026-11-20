"""Pause protection and lossless resume for the 2026-10-07 cycle stages.

Why this module exists
----------------------
Every stage of the FTE-6 cycle pauses by writing a ``STOP`` marker in its run
directory and honouring it at the next safe unit boundary (it records
``PAUSE_REQUEST.json`` and exits). ``execution.check_authorization`` then
REFUSES any dispatch while ``STOP`` exists -- by design, so a paused run can
never be double-owned. That means re-clicking a Launch BAT after a pause is not
a resume: it dies with "STOP present in the run directory". Before this module
nothing in the project removed that marker except the N9/L1 operators scripts,
so the cycle had no working resume entry at all.

Rules implemented here (runtime-capabilities + AGENTS):
* pause is a FILE request, never a process kill;
* the marker is only consumed by an explicit operator resume entry, and the
  marker bytes are ARCHIVED to ``pause_history/`` instead of vanishing;
* a resume refuses a run that does not exist and refuses a run that was never
  paused -- so "resume" can never masquerade as a fresh launch;
* a live owner is refused (fresh heartbeat still RUNNING);
* the budget ledger is never touched, so cumulative GPU seconds survive a
  pause/resume and a resume cannot silently buy more time;
* requests are per stage: pausing one stage does not stamp STOP into a
  sibling's run directory;
* the chain records 'requested' vs 'paused' separately so the TUI can show the
  difference.

``chain`` resume also clears the marker of the stage the chain is sitting on,
because the chain cannot re-dispatch a stage that is still paused.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

#: A heartbeat younger than this with status RUNNING means a live worker owns
#: the run (same threshold as ``common.assert_not_running``).
LIVE_OWNER_SECONDS = 180.0

#: stage name -> run directory, exactly the directories the 2026-10-07 BATs
#: and ``fte_chain`` use. Keeping this table in one place is what makes the
#: pause requests scoped instead of blanket.
STAGE_RUNS = {
    'recovery_validation': 'runs/fte_recovery_validation_20261008',
    'plan_e2': 'runs/fte_followup_e2_20261008',
    'plan_d': 'runs/fte_followup_d_20261008',
    'followup': 'runs/fte_followup_20261008',
    'chain': 'runs/fte_chain_20261007',
    'deployment_fit': 'runs/deployment_fit_20261007',
    'fte_split': 'runs/fte_bridge_20261007',
    'cache_features': 'runs/fte_bridge_20261007',
    'train_pilot': 'runs/fte_bridge_20261007',
    'train_full': 'runs/fte_bridge_20261007',
    'replay': 'runs/fte_bridge_20261007',
    'closed_loop_train': 'runs/fte_bridge_20261007',
    'perturbation': 'runs/fte_bridge_20261007',
    'truth_state': 'runs/fte_bridge_20261007',
    'bridge_cost': 'runs/fte_bridge_20261007',
    'dev_eval': 'runs/fte_bridge_20261007_dev',
    'relabel': 'runs/rbc_relabel_20261007',
}

#: Stage names whose GPU seconds are billed to the bridge ledger. Several
#: bridge stages share one run directory, so their pause state is shared too;
#: resuming one of them resumes the directory, and the stage itself is chosen
#: by the BAT that dispatches it.
BRIDGE_STAGES = ('cache_features', 'train_pilot', 'train_full', 'replay',
                 'closed_loop_train', 'fte_split')


def now_utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    """Temp-write then same-directory replace: a reader never sees a half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    return path


def run_dir(run):
    return Path(run) if Path(str(run)).is_absolute() else ROOT / str(run)


def resolve_run(stage=None, run=None):
    if run:
        return run_dir(run)
    if stage in STAGE_RUNS:
        return run_dir(STAGE_RUNS[stage])
    raise SystemExit(f'unknown stage {stage!r}; known stages: '
                     f'{sorted(STAGE_RUNS)}')


def _append_event(path, record):
    events = read_json(path) if path.is_file() else {'schema': 'cycle-pause-events-v1',
                                                     'events': []}
    events['events'].append(record)
    write_json(path, events)
    return events


def pause_state(run):
    """Classify one run directory without writing anything.

    'requested' means the operator asked for a pause but the worker has not
    reached its safe boundary yet; 'paused' means it did, wrote its receipt and
    exited. The TUI must show these as different states.
    """
    run = Path(run)
    stop_path = run / 'STOP'
    pause_path = run / 'PAUSE_REQUEST.json'
    budget_path = run / 'BUDGET_EXHAUSTED.json'
    heartbeat_path = run / 'heartbeat.json'

    heartbeat = None
    age_s = None
    if heartbeat_path.is_file():
        age_s = time.time() - heartbeat_path.stat().st_mtime
        try:
            heartbeat = read_json(heartbeat_path)
        except (ValueError, OSError):
            heartbeat = {'status': 'UNREADABLE'}
    live_owner = bool(heartbeat and heartbeat.get('status') == 'RUNNING'
                      and age_s is not None and age_s < LIVE_OWNER_SECONDS)
    from research.skill_recovery.common import owner_alive
    if (run / 'owner.json').is_file():
        live_owner = owner_alive(run)

    if not run.is_dir():
        status = 'NO_RUN'
    elif budget_path.is_file() and not stop_path.exists():
        status = 'BUDGET_EXHAUSTED'
    elif pause_path.is_file():
        status = 'PAUSED'
    elif stop_path.exists():
        status = 'PAUSE_REQUESTED'
    elif live_owner:
        status = 'RUNNING'
    elif heartbeat:
        status = str(heartbeat.get('status') or 'UNKNOWN').upper()
    else:
        status = 'NOT_STARTED'

    ledger_path = run / 'budget_ledger.json'
    used_s = None
    cap_s = None
    if ledger_path.is_file():
        try:
            ledger = read_json(ledger_path)
        except (ValueError, OSError):
            ledger = {}
        # execution.Budget persists {"spent_seconds": float, "entries": [...]};
        # the cap lives in the frozen authorization, never in the ledger.
        used_s = ledger.get('spent_seconds')
    auth_path = run / 'authorization.json'
    if auth_path.is_file():
        try:
            cap_s = float(read_json(auth_path).get('cap_hours') or 0) * 3600.0
        except (ValueError, OSError, TypeError):
            cap_s = None
    return {
        'schema': 'cycle-pause-state-v1',
        'run': str(run),
        'status': status,
        'stop_present': stop_path.exists(),
        'live_owner': live_owner,
        'heartbeat_age_s': None if age_s is None else round(age_s, 1),
        'heartbeat': heartbeat,
        'pause_request': read_json(pause_path) if pause_path.is_file() else None,
        'budget_exhausted': read_json(budget_path) if budget_path.is_file() else None,
        'budget_used_s': None if used_s is None else round(float(used_s), 1),
        'budget_cap_s': None if cap_s is None else float(cap_s),
        'resume_events': (read_json(run / 'PAUSE_EVENTS.json')['events']
                          if (run / 'PAUSE_EVENTS.json').is_file() else []),
        'checked_utc': now_utc(),
    }


def request_pause(run, *, note=None, stage=None):
    """Write the scoped pause request for ONE run directory."""
    run = Path(run)
    if not run.is_dir():
        return {'ok': False, 'run': str(run),
                'reason': 'the run directory does not exist yet - nothing to pause'}
    stop_path = run / 'STOP'
    created = not stop_path.exists()
    if created:
        temp = stop_path.with_name('STOP.tmp')
        temp.write_text(f'pause requested {now_utc()} stage={stage or "?"}\n',
                        encoding='utf-8')
        os.replace(temp, stop_path)
    record = {'event': 'pause_requested', 'utc': now_utc(), 'stage': stage,
              'note': note, 'created_marker': created, 'run': str(run)}
    _append_event(run / 'PAUSE_EVENTS.json', record)
    return {'ok': True, **record, 'state': pause_state(run)['status']}


def resume(run, *, note, stage=None):
    """Consume the pause markers of ONE run directory, with evidence kept.

    Refuses: a directory that does not exist; a live owner; a run that carries
    no pause marker and no pause receipt (that is a launch, not a resume). A
    crashed worker (stale RUNNING heartbeat, no marker) is allowed through the
    normal dispatch path, so this entry is not needed for it.
    """
    run = Path(run)
    if not run.is_dir():
        raise SystemExit(f'REFUSED resume: {run} does not exist. A new run is '
                         'started with its Launch BAT, never with a resume.')
    state = pause_state(run)
    if state['live_owner']:
        raise SystemExit(
            f"REFUSED resume: {run / 'heartbeat.json'} is "
            f"{state['heartbeat_age_s']}s old and still RUNNING "
            f"(last unit {state['heartbeat'].get('last_unit')}). The worker "
            'still owns this run; wait for it to reach its safe boundary.')
    chain = chain_state(run)
    chain_paused = bool(chain and (str(chain.get('status', '')).startswith('PAUSED_AT_')
                                 or chain.get('status') == 'STOPPED_BY_USER'))
    if not state['stop_present'] and state['pause_request'] is None and not chain_paused:
        raise SystemExit(f'REFUSED resume: {run} has no STOP marker, no pause '
                         'receipt and no heartbeat - there is nothing to '
                         'resume. Use the Launch BAT.')

    archived = []
    if state['status'] == 'BUDGET_EXHAUSTED':
        raise SystemExit('REFUSED resume: budget exhausted; a resume cannot extend the budget')
    for name in ('STOP', 'PAUSE_REQUEST.json'):
        source = run / name
        if not source.is_file():
            continue
        history = run / 'pause_history'
        history.mkdir(parents=True, exist_ok=True)
        target = history / f"{time.time_ns()}-{name}"
        shutil.move(str(source), str(target))
        archived.append(str(target.relative_to(run)).replace('\\', '/'))

    record = {'event': 'resumed', 'utc': now_utc(), 'stage': stage, 'note': note,
              'resumed_from': state['status'], 'archived_markers': archived,
              'budget_used_s_at_resume': state['budget_used_s'],
              'budget_cap_s': state['budget_cap_s'], 'run': str(run)}
    _append_event(run / 'PAUSE_EVENTS.json', record)
    return {'ok': True, **record, 'state_after': pause_state(run)['status']}


def chain_state(chain_run):
    path = Path(chain_run) / 'CHAIN_STATE.json'
    return read_json(path) if path.is_file() else None


def resume_chain(chain_run, *, note):
    """Resume the chain plus the stage it is currently sitting on.

    Without the second half the chain would re-dispatch a stage whose own
    directory is still marked STOP, and that stage would immediately pause
    again -- the loop the operator would experience as 'resume does nothing'.
    """
    chain_run = Path(chain_run)
    cleared = []
    state = chain_state(chain_run)
    record = resume(chain_run, note=note, stage='chain')
    cleared.append(record)
    if state:
        for stage in state.get('stages', []):
            name = stage.get('name', '')
            if name.startswith('gate:') or str(stage.get('status')) != 'PAUSED':
                continue
            if name not in STAGE_RUNS:
                continue
            sibling = run_dir(STAGE_RUNS[name])
            if sibling.is_dir() and ((sibling / 'STOP').exists()
                                     or (sibling / 'PAUSE_REQUEST.json').is_file()):
                cleared.append(resume(sibling, note=f'chain resume ({note})',
                                      stage=name))
    return {'ok': True, 'chain': str(chain_run), 'resumed': cleared}


# --------------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')

    status_cmd = sub.add_parser('status', help='read-only pause/resume state')
    status_cmd.add_argument('--run', default=None)
    status_cmd.add_argument('--stage', default=None, choices=[None] + sorted(STAGE_RUNS))

    pause_cmd = sub.add_parser('pause', help='request a scoped pause (STOP file)')
    pause_cmd.add_argument('--run', default=None)
    pause_cmd.add_argument('--stage', default=None, choices=[None] + sorted(STAGE_RUNS))
    pause_cmd.add_argument('--all-fte', action='store_true',
                           help='explicitly request a pause for every 2026-10-07 '
                                'stage directory (only when the whole cycle must stop)')
    pause_cmd.add_argument('--note', default=None)

    resume_cmd = sub.add_parser('resume', help='consume the pause markers of one run')
    resume_cmd.add_argument('--run', default=None)
    resume_cmd.add_argument('--stage', default=None, choices=[None] + sorted(STAGE_RUNS))
    resume_cmd.add_argument('--note', required=True,
                           help='who authorized this resume (recorded in the run)')

    args = parser.parse_args(argv)
    if args.command == 'status':
        target = resolve_run(args.stage, args.run) if (args.stage or args.run) else None
        if target is None:
            return json.dumps({name: pause_state(resolve_run(name))['status']
                               for name in sorted(STAGE_RUNS)}, indent=2)
        return json.dumps(pause_state(target), indent=2)
    if args.command == 'pause':
        if args.all_fte:
            results = {}
            for name in sorted(set(STAGE_RUNS.values())):
                target = run_dir(name)
                label = target.relative_to(ROOT).as_posix() if target.is_absolute() \
                    and str(target).startswith(str(ROOT)) else name
                if not target.is_dir():
                    results[label] = {'ok': False, 'reason': 'no run directory yet'}
                    continue
                results[label] = request_pause(target, note=args.note,
                                               stage='all-fte')
            return json.dumps(results, indent=2)
        target = resolve_run(args.stage, args.run)
        return json.dumps(request_pause(target, note=args.note, stage=args.stage),
                          indent=2)
    if args.command == 'resume':
        if args.stage == 'chain':
            return json.dumps(resume_chain(resolve_run('chain', args.run),
                                           note=args.note), indent=2)
        target = resolve_run(args.stage, args.run)
        return json.dumps(resume(target, note=args.note, stage=args.stage), indent=2)
    parser.print_help()
    return None


if __name__ == '__main__':
    result = main()
    if result is not None:
        print(result)
