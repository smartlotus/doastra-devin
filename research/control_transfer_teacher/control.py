"""Manual controls via the existing dispatcher and read-only monitor."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from research.skill_recovery import common, cycle_control
from research.g2_diagnostic import control as supervisor
from . import config


def snapshot(run):
    from research.p1_closeout.monitor import read
    from scripts.rbc_monitor import gpu_line
    run = Path(run)
    s, b, hb = supervisor.status(run), read(run / 'budget_ledger.json'), read(run / 'heartbeat.json')
    age = time.time() - (run / 'heartbeat.json').stat().st_mtime if (run / 'heartbeat.json').exists() else None
    lines = ['Two-state frozen-teacher reachability / 新失败态教师可恢复性 — observation only', str(run),
        f"Status: {s['status']} | worker: {s['owner_alive']} | dispatcher: {s['dispatch_alive']}",
        f"Case: {hb.get('case_key','--')} | absolute step: {hb.get('episode_step','--')}/1000",
        f"Heartbeat age: {round(age,1) if age is not None else 'unknown'} s; not a death verdict",
        f"Completed cases: {len(list((run/'units/continuations').glob('*.json')))} /2",
        f"Charged worker time: {b.get('spent_seconds',0):.1f} /{config.SECONDS} s; full completion ETA UNKNOWN"]
    lines.extend(f'{n}: {b.get(n,0)} /{cap}' for n, cap in config.CAPS.items())
    stop = (run / 'STOP').exists() or (common.ROOT / 'STOP').exists()
    lines.append('Pause: ' + ('requested; waiting for committed query/H6/native checkpoint' if stop and s['owner_alive'] else 'STOP retained' if stop else 'not requested'))
    if s.get('reason') or s.get('error'): lines.append('Reason: ' + (s.get('error') or s.get('reason')))
    d = read(run / 'DISPATCH.json')
    if d.get('log'): lines.append('Log: ' + d['log'])
    lines.extend([gpu_line(), 'Zero training/reset calls/new root IDs. One fixed teacher sampling stream per state.',
                  'Q closes this monitor only. F/P/R/arrows do not control the worker.'])
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'check', 'launch', 'resume', 'pause', 'status', 'monitor', 'worker'])
    p.add_argument('--authorization-source')
    p.add_argument('--once', action='store_true')
    a = p.parse_args(argv)
    run = config.RUN
    if a.action == 'prepare':
        if config.DRAFT.exists() or config.FROZEN.exists(): raise ValueError('retain existing preparation; version changes explicitly')
        c = config.build()
        config.validate(c)
        common.write_json(config.DRAFT, c)
        print(json.dumps(dict(status=c['status'], digest=c['digest'], caps=c['caps'], cap_seconds=c['cap_seconds'])))
        return
    if a.action == 'check':
        c = common.read_json(config.FROZEN if config.FROZEN.exists() else config.DRAFT)
        config.validate(c)
        print(json.dumps(dict(status='PASS_STATIC_CONTRACT_AND_INPUTS', launch_authorized=c['launch_authorized'], digest=c['digest'])))
        return
    if a.action in ('status', 'monitor'):
        if a.action == 'status': print(snapshot(run))
        else:
            from research.p1_closeout import monitor
            monitor.snapshot = lambda path: snapshot(Path(path))
            return monitor.main(['--run', str(run)] + (['--once'] if a.once else []))
        return
    if a.action == 'pause':
        if not (run / 'MANIFEST.json').exists() or (run / 'RESULT.json').exists():
            raise ValueError('no unfinished exact teacher run; no STOP written')
        if common.read_json(run / 'MANIFEST.json')['task'] != 'control-transfer-teacher':
            raise ValueError('foreign run')
        print(cycle_control.request_pause(run, note='Manual two-state teacher pause'))
        return
    if a.action == 'worker':
        if not config.FROZEN.exists(): raise ValueError('specific human launch instruction/frozen contract missing')
        c = config.validate(common.read_json(config.FROZEN), authorized=True)
        from .runner import execute
        execute(c, resume=(run / 'MANIFEST.json').exists())
        state = common.read_json(run / 'PIPELINE_STATE.json')['status']
        if state in ('FAILED_TECHNICAL', 'BUDGET_EXHAUSTED'): raise SystemExit(2)
        return
    if not a.authorization_source:
        raise ValueError('specific human launch/resume action required; preparation is not authority')
    if (common.ROOT / 'STOP').exists(): raise ValueError('global STOP retained')
    # Supplied text records an actual user action; it cannot give an agent
    # authority that the human has not granted.
    draft = common.read_json(config.FROZEN if config.FROZEN.exists() else config.DRAFT)
    config.validate(draft, authorized=config.FROZEN.exists())
    with common.worker_session(run / 'control', stage='two-state teacher dispatch reservation'):
        state = supervisor.status(run)
        if any(state[k] for k in ('owner_alive', 'dispatch_alive', 'launcher_alive')):
            raise ValueError('existing worker/dispatcher retained')
        if (run / 'RESULT.json').exists(): raise ValueError('completed experiment remains closed')
        if state.get('status') == 'BUDGET_EXHAUSTED': raise ValueError('exhausted allowance cannot be resumed')
        if a.action == 'launch':
            if (run / 'MANIFEST.json').exists() or (run / 'PIPELINE_STATE.json').exists():
                raise ValueError('existing exact run requires Resume')
            if config.FROZEN.exists():
                c = draft
            else:
                c = dict(draft, status='FROZEN_AUTHORIZED', launch_authorized=True, authorization_source=a.authorization_source)
                c['digest'] = config.digest({k: v for k, v in c.items() if k != 'digest'})
                config.shape(c, authorized=True)
                common.write_json(config.FROZEN, c)
            common.write_json(run / 'PIPELINE_STATE.json', dict(status='READY', contract_digest=c['digest'], current_stage='dispatch'))
        else:
            if not config.FROZEN.exists() or not (run / 'PIPELINE_STATE.json').exists():
                raise ValueError('resume cannot create an experiment')
            if not (run / 'MANIFEST.json').exists() and (run / 'budget_ledger.json').exists():
                raise ValueError('ledger without manifest is inconsistent; preserve evidence')
            c = draft
            if state.get('contract_digest') != c['digest']: raise ValueError('run identity changed')
            b = common.read_json(run / 'budget_ledger.json') if (run / 'budget_ledger.json').exists() else None
            if b and b['pending_query'] is not None:
                pending = b['pending_query']
                saved = common.episode_unit(run, 'queries', pending['key'])
                if saved is None or saved[0] != pending['row']:
                    raise ValueError('unknown teacher output retained; no automatic resampling')
            if (run / 'STOP').exists() or (run / 'PAUSE_REQUEST.json').exists():
                cycle_control.resume(run, note=a.authorization_source)
        stamp = time.time_ns()
        log = run / 'logs' / f'teacher-{stamp}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        request = run / f'DISPATCH_REQUEST_{stamp}.json'
        common.write_json(request, dict(module='research.p1_closeout.pipeline',
            args=['control-transfer-teacher', 'worker'], log=str(log)))
        result = subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
            str(common.ROOT / 'scripts/fte_detach.ps1'), '-Request', str(request)], capture_output=True, text=True, check=True)
        import psutil
        pid = int(result.stdout.strip().splitlines()[-1])
        created = psutil.Process(pid).create_time()
        common.write_json(run / 'DISPATCH.json', dict(pid=pid, created=created, log=str(log), request=str(request)))
        print(json.dumps(dict(status='DISPATCHED', pid=pid, created=created, run=str(run), log=str(log))))


if __name__ == '__main__': main()
