"""Local UU diagnosis, reversible HZVPN exclusions, and bounded service recovery."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import time
import uuid

from policy import Policy, State, decide

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / '.runtime' / 'uu-remote-guard'
INSTALL = Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Netease' / 'GameViewer'
HZ_DB = Path(os.environ.get('LOCALAPPDATA', '')) / 'HZVPN' / 'vpn.db'
PS = str(Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32/WindowsPowerShell/v1.0/powershell.exe')
PROCESS_FILES = (
    'GameViewer.exe', 'GameViewerService.exe',
    'bin/GameViewer.exe', 'bin/GameViewerService.exe',
    'bin/GameViewerServer.exe', 'bin/GameViewerHealthd.exe',
    'bin/GameViewerLauncher.exe', 'bin/uuyc-cli.exe', 'bin/uuyc-mux.exe',
)


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(data, ensure_ascii=True, indent=2), encoding='utf-8')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def run(args, timeout=12, encoding='utf-8-sig'):
    p = subprocess.run([str(x) for x in args], capture_output=True, timeout=timeout,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return p.returncode, p.stdout.decode(encoding, errors='replace').strip()


def ps(script, *args, timeout=20):
    return run([PS, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                '-File', HERE / script, *args], timeout)


def hz_snapshot(db=HZ_DB):
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True, timeout=3)) as c:
        return list(c.execute('SELECT dbID, appName, id FROM AppInfo'))


def exclusion_plan(db=HZ_DB, install=INSTALL):
    rows = hz_snapshot(db)
    current = {os.path.normcase(os.path.normpath(row[2])) for row in rows}
    desired = [str((install / name).resolve()) for name in PROCESS_FILES if (install / name).is_file()]
    missing = [p for p in desired if os.path.normcase(os.path.normpath(p)) not in current]
    return {'database': str(db), 'desired': desired, 'missing': missing,
            'existing_uu': [row[2] for row in rows if 'gameviewer' in row[2].lower()],
            'activation': 'HZVPN must reload its routing configuration; database membership is not live-route proof.'}


def apply_exclusions(db=HZ_DB, install=INSTALL, runtime=RUNTIME):
    plan = exclusion_plan(db, install)
    if not plan['desired']:
        raise RuntimeError('No installed UU executables found.')
    runtime.mkdir(parents=True, exist_ok=True)
    journal = runtime / ('hz-change-' + time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8] + '.json')
    receipt = {'database': str(db.resolve()), 'plan': plan, 'inserted': [], 'phase': 'prepared'}
    # The receipt is durable before changing the external database. No credentials are copied.
    atomic_json(journal, receipt)
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=rw', uri=True, timeout=5)) as c, c:
        c.execute('BEGIN IMMEDIATE')
        current = {os.path.normcase(os.path.normpath(row[2])) for row in c.execute('SELECT dbID, appName, id FROM AppInfo')}
        for path in plan['missing']:
            if os.path.normcase(os.path.normpath(path)) in current:
                continue
            name = 'UU direct: ' + Path(path).name
            cursor = c.execute('INSERT INTO AppInfo(appName,id,iconBytes) VALUES(?,?,NULL)', (name, path))
            receipt['inserted'].append({'dbID': cursor.lastrowid, 'appName': name, 'id': path})
        # If the process dies after commit, this prepared receipt still names exact owned rows.
        atomic_json(journal, receipt)
    receipt['phase'] = 'committed'
    atomic_json(journal, receipt)
    return {'receipt': str(journal), 'inserted': len(receipt['inserted']), 'after': exclusion_plan(db, install)}


def rollback_exclusions(journal, db=HZ_DB):
    receipt = json.loads(Path(journal).read_text(encoding='utf-8'))
    if os.path.normcase(str(db.resolve())) != os.path.normcase(receipt['database']):
        raise ValueError('Receipt database mismatch.')
    removed = 0
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=rw', uri=True, timeout=5)) as c, c:
        c.execute('BEGIN IMMEDIATE')
        for row in receipt['inserted']:
            removed += c.execute('DELETE FROM AppInfo WHERE dbID=? AND appName=? AND id=?',
                                 (row['dbID'], row['appName'], row['id'])).rowcount
    return {'removed': removed, 'activation': 'Reload HZVPN routing to deactivate exclusions.'}


def tcp_probe():
    # TCP only: no WinHTTP, environment proxy, or requests proxy autodetection.
    # A TUN may still carry these sockets. This measures connectivity, not bypass.
    for address in ('223.5.5.5', '1.1.1.1'):
        try:
            with socket.create_connection((address, 443), timeout=2):
                return True
        except OSError:
            pass
    return False


def parse_device_status(output):
    """Normalize uuyc-cli device status across JSON and its plain-text empty reply."""
    text = (output or '').strip()
    if text == 'No active device connections':
        return {'session_query_ok': True, 'active_sessions': 0}
    data = json.loads(text)
    sessions = data.get('data', {}).get('connected_devices')
    if data.get('success') is True and isinstance(sessions, list):
        return {'session_query_ok': True, 'active_sessions': len(sessions)}
    return {'session_query_ok': False, 'active_sessions': None}


def cli_probe():
    cli = INSTALL / 'bin/uuyc-cli.exe'
    result = {'ipc_ok': False, 'session_query_ok': False, 'active_sessions': None}
    try:
        rc, output = run([cli, 'echo', 'uu-guard-probe'], timeout=8)
        result['ipc_ok'] = rc == 0 and output.strip() == 'uu-guard-probe'
        rc, output = run([cli, 'device', 'status'], timeout=8)
        if rc == 0:
            result.update(parse_device_status(output))
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    return result


def observe():
    rc, raw = ps('probe.ps1', '-InstallRoot', INSTALL)
    if rc:
        raise RuntimeError('Windows probe failed (no action performed).')
    result = json.loads(raw)
    result.update(cli_probe())
    result['network_ok'] = tcp_probe()
    result['observed_at'] = time.time()
    try:
        plan = exclusion_plan()
        result['hz_missing_paths'] = plan['missing']
    except (OSError, sqlite3.Error):
        result['hz_missing_paths'] = None
    return result


def manual_recovery():
    obs = observe()
    if not obs.get('identity_ok'):
        raise RuntimeError('UU service identity is unverified.')
    if obs.get('active_sessions'):
        raise RuntimeError('A reported UU session is active; recovery refused.')
    # This command is explicit because local device status may omit incoming sessions.
    action = 'Start' if obs['service'] == 'Stopped' else 'Restart'
    rc, output = ps('service.ps1', '-Action', action, '-InstallRoot', INSTALL, timeout=45)
    if rc:
        raise RuntimeError('Service recovery failed; administrator rights may be required.')
    log_event({'action': 'MANUAL_' + action.upper(), 'exit_code': rc})
    return {'service_action': output, 'after': observe(),
            'note': 'A remote controller must reconnect and verify video/input.'}


def snapshot_connections(pids):
    rc, raw = run(['netstat.exe', '-ano', '-p', 'tcp'])
    rows = []
    for line in raw.splitlines():
        cols = line.split()
        if len(cols) == 5 and cols[0] == 'TCP' and cols[4].isdigit() and int(cols[4]) in pids:
            rows.append({'local': cols[1], 'remote': cols[2], 'state': cols[3], 'pid': int(cols[4])})
    return rows


def diagnose():
    observation = observe()
    observation['tcp_connections'] = snapshot_connections({p['pid'] for p in observation['processes']})
    observation['hz_plan'] = exclusion_plan()
    _, observation['winhttp'] = run(['netsh.exe', 'winhttp', 'show', 'proxy'], encoding='oem')
    _, observation['routes_ipv4'] = run(['route.exe', 'print', '-4'], encoding='oem')
    atomic_json(RUNTIME / 'diagnosis.json', observation)
    return observation


def load_state():
    try:
        data = json.loads((RUNTIME / 'recovery-state.json').read_text(encoding='utf-8'))
        state = State(**data)
        if not isinstance(state.attempts, list) or any(not isinstance(t, (float, int)) for t in state.attempts):
            raise ValueError('Invalid recovery journal.')
        return state
    except FileNotFoundError:
        return State()


def log_event(event):
    path = RUNTIME / 'events.jsonl'
    if path.exists() and path.stat().st_size > 2 * 1024 * 1024:
        os.replace(path, path.with_suffix('.previous.jsonl'))
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps({'time': time.time(), **event}, ensure_ascii=True) + '\n')


def watch(recover=False, cycles=None):
    import msvcrt
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / 'watch.lock').open('a+b') as lock:
        if os.fstat(lock.fileno()).st_size == 0:
            lock.write(b'0'); lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise RuntimeError('UU guard already has a live owner.')
        state = load_state()
        state.bad_since = None
        state.last_seen = None
        owner = {'pid': os.getpid(), 'started': time.time(), 'recover': recover}
        atomic_json(RUNTIME / 'owner.json', owner)
        count = 0
        try:
            while not (RUNTIME / 'STOP').exists():
                started = time.monotonic()
                try:
                    obs = observe()
                    action = decide(obs, state, time.time(), Policy(), recover)
                    if action in ('START_SERVICE', 'RESTART_SERVICE'):
                        # Recheck immediately before acting; old failures cannot kill a new session.
                        fresh = observe()
                        if decide(fresh, state, time.time(), Policy(), recover) == action:
                            state.attempts.append(time.time())
                            atomic_json(RUNTIME / 'recovery-state.json', vars(state))
                            rc, _ = ps('service.ps1', '-Action', 'Start' if action == 'START_SERVICE' else 'Restart',
                                       '-InstallRoot', INSTALL, timeout=45)
                            log_event({'action': action, 'exit_code': rc})
                            state.bad_since = time.time()
                            obs = fresh
                        else:
                            action = 'RECOVERY_CANCELLED_BY_RECHECK'
                    atomic_json(RUNTIME / 'recovery-state.json', vars(state))
                    atomic_json(RUNTIME / 'status.json', {'owner': owner, 'decision': action, 'observation': obs})
                except Exception as exc:
                    state.bad_since = None
                    log_event({'error_type': type(exc).__name__, 'message': str(exc)[:300]})
                    atomic_json(RUNTIME / 'status.json', {'owner': owner, 'decision': 'PROBE_ERROR_NO_ACTION',
                                                         'observed_at': time.time(), 'error_type': type(exc).__name__})
                count += 1
                if cycles is not None and count >= cycles:
                    break
                until = time.monotonic() + max(0, 30 - (time.monotonic() - started))
                while time.monotonic() < until and not (RUNTIME / 'STOP').exists():
                    time.sleep(min(1, max(0, until - time.monotonic())))
        finally:
            atomic_json(RUNTIME / 'owner.json', {**owner, 'exited': time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['diagnose', 'plan', 'apply-hz-bypass', 'rollback-hz-bypass',
                                            'watch', 'status', 'stop', 'monitor', 'recover-now'])
    parser.add_argument('--receipt')
    parser.add_argument('--recover', action='store_true')
    parser.add_argument('--cycles', type=int)
    args = parser.parse_args()
    if args.command == 'diagnose':
        result = diagnose()
    elif args.command == 'plan':
        result = exclusion_plan()
    elif args.command == 'apply-hz-bypass':
        result = apply_exclusions()
    elif args.command == 'rollback-hz-bypass':
        if not args.receipt:
            parser.error('--receipt is required')
        result = rollback_exclusions(args.receipt)
    elif args.command == 'watch':
        watch(args.recover, args.cycles)
        return
    elif args.command == 'recover-now':
        result = manual_recovery()
    elif args.command == 'stop':
        RUNTIME.mkdir(parents=True, exist_ok=True)
        (RUNTIME / 'STOP').touch()
        result = {'stop_requested': True, 'scope': 'UU guard only; UU remains running.'}
    else:
        while True:
            try:
                result = json.loads((RUNTIME / 'status.json').read_text(encoding='utf-8'))
                owner = json.loads((RUNTIME / 'owner.json').read_text(encoding='utf-8'))
                if owner.get('started') == result.get('owner', {}).get('started'):
                    result['owner'] = owner
                result['stop_requested'] = (RUNTIME / 'STOP').exists()
                result['guard_exited'] = 'exited' in owner
                timestamp = result.get('observation', {}).get('observed_at', result.get('observed_at', 0))
                result['snapshot_age_seconds'] = round(time.time() - timestamp, 1)
                result['stale'] = result['snapshot_age_seconds'] > 90
            except FileNotFoundError:
                result = {'decision': 'NOT_STARTED'}
            if args.command == 'status':
                break
            os.system('cls')
            print(json.dumps(result, indent=2, ensure_ascii=True))
            time.sleep(5)
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, OSError, ValueError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
