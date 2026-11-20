"""User control layer for the P1 bounded repeat-home diagnostic, behind the project BATs.

Start refuses to impersonate a resume; resume binds the recorded run path and nothing else; pause
writes the diagnostic's own scoped STOP under .runtime/p1_control (N9 ignores stage 'p1'); status
is read-only. The worker runs detached from the console, so closing windows never stops it. The
bottom CLI stays available for packaging, diagnosis and isolated tests; users operate the BATs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT)]

from research.generalization import repeatability as rep  # noqa: E402
from research.generalization.contracts import digest, read_json  # noqa: E402

OPS = ROOT / '.runtime' / 'p1_operations'
CONTROL = ROOT / '.runtime' / 'p1_control'
CONFIG = ROOT / 'configs' / 'generalization' / 'post_n9_repeatability_draft.json'
P0_RECEIPT_GLOB = 'reports/post_n9_*/RANK_STABILITY.json'
DETACHED = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
PYTHON = r'C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe'


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path: Path, value, overwrite=False) -> None:
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f'refusing to overwrite {path}')
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def recorded_run() -> dict | None:
    path = OPS / 'current_run.json'
    return read_json(path) if path.is_file() else None


def latest_operation() -> tuple[Path | None, dict | None]:
    if not OPS.is_dir():
        return None, None
    dirs = sorted(p for p in OPS.iterdir() if p.is_dir() and p.name.startswith('p1_'))
    for path in reversed(dirs):
        status = path / 'status.json'
        if status.is_file():
            return path, read_json(status)
    return None, None


def worker_alive(status: dict) -> bool:
    identity = status.get('worker')
    if not identity:
        return False
    try:
        import psutil
        process = psutil.Process(identity['pid'])
        return process.is_running() and abs(process.create_time() - identity['created']) < 5
    except Exception:
        return False


def ensure_sources_committed():
    files = ['scripts/p1_repeat_eval.py', 'scripts/p1_operations.py', 'scripts/p1_monitor.py',
             'research/generalization/repeatability.py', 'research/generalization/acquisition.py',
             'research/generalization/n9_diagnostics.py', CONFIG.relative_to(ROOT).as_posix()]
    check = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *files], cwd=ROOT, capture_output=True)
    if check.returncode:
        raise RuntimeError('P1 runtime sources changed after their last commit; commit the verified '
                           'preparation before dispatch')
    return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def p0_audit_receipt() -> Path | None:
    matches = sorted(ROOT.glob(P0_RECEIPT_GLOB))
    return matches[-1] if matches else None


def dispatch(resume: bool) -> dict:
    recorded = recorded_run()
    OPS.mkdir(parents=True, exist_ok=True)
    operation, status = latest_operation()
    if status and status.get('status') in ('RUNNING', 'DISPATCHED') and worker_alive(status):
        raise RuntimeError('a P1 diagnostic worker is already active; pause or inspect it instead')
    revision = ensure_sources_committed()
    if resume:
        if not recorded:
            raise RuntimeError('no recorded diagnostic run to resume; Start prepares a new one')
        run = Path(recorded['run'])
        receipt = run / 'freeze_receipt.json'
        if not receipt.is_file():
            raise RuntimeError(f'the recorded run has no freeze receipt: {run}')
        if (CONTROL / 'STOP').is_file():
            marker = read_json(CONTROL / 'STOP')
            if marker.get('stage') not in ('p1', rep.STAGE_ID):
                raise RuntimeError('the control STOP belongs to another scope or the whole project; '
                                   'only its owner may clear it')
            (CONTROL / 'STOP').unlink()
    else:
        if recorded and Path(recorded['run']).exists():
            raise RuntimeError('a prepared diagnostic run already exists; use Resume, which is bound '
                               'to the recorded path and to nothing else')
        receipt = p0_audit_receipt()
        if receipt is None:
            raise RuntimeError('the P0 rank-stability receipt is missing: run the offline N9 audit '
                               'first, because P1 executes only after P0 questions are answered')
        cfg = rep.validate_repeat_design(read_json(CONFIG))
        identity = rep.plan_identity(cfg)
        run = ROOT / (cfg['run_prefix'] + identity[:12])
        if run.exists():
            raise RuntimeError(f'run directory already exists: {run}')
    operation = OPS / ('p1_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    request = {'command': 'p1-repeat-diagnostic', 'resume': resume, 'run': str(run),
               'config': str(CONFIG), 'control_root': str(CONTROL),
               'p0_receipt': str(p0_audit_receipt().relative_to(ROOT)) if p0_audit_receipt() else None,
               'requested_at': now(), 'git_commit': revision}
    write_json(operation / 'request.json', request)
    log = (operation / 'worker.log').open('xb')
    child = subprocess.Popen(
        [PYTHON, '-u', '-B', str(ROOT / 'scripts' / 'p1_repeat_eval.py'),
         '--launch', '--confirm-frozen', '--config', str(CONFIG), '--run', str(run),
         '--control-root', str(CONTROL)] + (['--resume'] if resume else []),
        cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        creationflags=DETACHED, close_fds=True)
    log.close()
    import psutil
    identity = {'pid': child.pid, 'created': psutil.Process(child.pid).create_time(),
                'command': 'p1_repeat_eval.py'}
    write_json(operation / 'worker_identity.json', identity)
    write_json(operation / 'status.json',
               {'status': 'DISPATCHED', 'updated': now(), 'worker': identity,
                'run': str(run), 'resume': resume}, overwrite=True)
    write_json(OPS / 'current_run.json', {'run': str(run), 'config': str(CONFIG),
                                          'recorded_at': now()}, overwrite=True)
    return {'operation': str(operation), 'worker': identity, 'run': str(run),
            'note': 'the worker is detached; closing this window does not stop it'}


def pause() -> dict:
    OPS.mkdir(parents=True, exist_ok=True)
    CONTROL.mkdir(parents=True, exist_ok=True)
    _, status = latest_operation()
    if status and status.get('status') in ('COMPLETE', 'FAILED', 'PAUSED') and not worker_alive(status):
        return {'status': 'NOT_RUNNING', 'note': 'no live diagnostic worker to pause'}
    write_json(CONTROL / 'STOP', {'requested': now(), 'stage': rep.STAGE_ID,
                                  'reason': 'operator pause'}, overwrite=True)
    return {'status': 'PAUSE_REQUESTED', 'control': str(CONTROL / 'STOP'),
            'note': 'the runner stops at the next batch boundary; nothing is killed'}


def status() -> dict:
    recorded = recorded_run()
    operation, op_status = latest_operation()
    payload = {'schema': 'p1-status-v1', 'recorded_run': recorded,
               'control_stop_set': (CONTROL / 'STOP').is_file(),
               'operation': str(operation) if operation else None,
               'operation_status': op_status,
               'worker_alive': bool(op_status and worker_alive(op_status))}
    if recorded and Path(recorded['run']).is_dir():
        run = Path(recorded['run'])
        for name in ('heartbeat.json', 'budget_state.json', 'COMPLETENESS_LEDGER.json'):
            path = run / name
            if path.is_file():
                payload[name.replace('.json', '')] = read_json(path)
    if (CONTROL / 'STOP').is_file():
        payload['control_stop'] = read_json(CONTROL / 'STOP')
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--pause', action='store_true')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args(argv)
    if args.pause:
        result = pause()
    elif args.resume:
        result = dispatch(resume=True)
    elif args.start:
        result = dispatch(resume=False)
    elif args.status:
        result = status()
    else:
        parser.error('choose --start, --resume, --pause or --status')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
