"""Linux T1 event hook: bounded access-only publication to one owned M2 VM."""
from pathlib import Path
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time

from scripts.colab_cli_20261020.m2_v2.m2_common import (
    ROOT, PUBLIC, LOCAL, SESSION, read, write, require, sha, verify_message)


def owned_cli(arguments, deadline):
    from scripts.colab_cli_20261020 import cli as base
    state = read(base.PRIVATE / 'sessions.json').get(SESSION)
    require(state is not None and state['endpoint'] == ENDPOINT, 'T1 publisher endpoint ownership drift')
    remaining = min(60, deadline - time.time())
    require(remaining > 0, 'No private publication time remaining')
    child = subprocess.Popen([sys.executable, '-u', '-B', '-m',
        'scripts.colab_cli_20261020.m2_v2.m2_cli', *arguments], cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        output, _ = child.communicate(timeout=remaining)
    except BaseException:
        if child.poll() is None and os.getpgid(child.pid) == child.pid:
            os.killpg(child.pid, signal.SIGKILL)
        child.communicate(timeout=5)
        raise
    require(child.returncode == 0, 'Private file transfer failed; no credential admission')
    return output


ENDPOINT = None


def load_public_modules():
    loaded=[]
    for name in ('drive_transport','controller_access'):
        path=PUBLIC/(name+'.py');checksum=sha(path)
        module=sys.modules.get(name)
        if module is None or getattr(module,'_m2_pinned_sha',None)!=checksum:
            spec=importlib.util.spec_from_file_location(name,path)
            module=importlib.util.module_from_spec(spec)
            sys.modules[name]=module
            spec.loader.exec_module(module)
            module._m2_pinned_sha=checksum
        loaded.append(module)
    return loaded


def run(request_path, response_path):
    global ENDPOINT
    request = read(request_path)
    allocation = read(LOCAL / 'ALLOCATION.json')
    verify_message(request, allocation['contract_id'], allocation['endpoint'])
    ENDPOINT = allocation['endpoint']
    require(request['unit_seconds'] in (1, 2400) and request['sync_seconds'] == 180
            and len(request['pending']) <= 1, 'Frozen T1 event bounds differ')
    until = min(time.time() + 180, allocation['hard_deadline'] - 60)
    require(until > time.time(), 'No T1 event lease budget')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('T1 event180s cap')))
    signal.setitimer(signal.ITIMER_REAL, until - time.time())
    result = dict(request_id=request['request_id'], endpoint=ENDPOINT,
                  refresh_forced=False, refresh_completed=False, selected=None)
    try:
        contract = read(ROOT / 'plans/pusht_m2_collect_v2_20261021/EXECUTION_CONTRACT.json')
        for name in ('drive_transport.py', 'controller_access.py'):
            require(sha(PUBLIC / name) == contract['public_source_sha256'][name], 'Public T1 source drift')
        transport,access=load_public_modules()
        auth = transport.LocalAuth()
        if request['force_refresh']:
            result['refresh_forced'] = True
            auth.bearer(force=True)  # Actual provider refresh, not expiry rewriting.
            result['refresh_completed'] = True
        published = {}
        def publish(candidate, endpoint, deadline_epoch):
            require(endpoint == ENDPOINT, 'Candidate targets another endpoint')
            checksum = sha(candidate)
            remote = '/content/m2_access_' + checksum + '.json'
            own_until = min(deadline_epoch, until)
            owned_cli(['upload', '-s', SESSION, candidate.relative_to(ROOT).as_posix(), remote], own_until)
            verify = LOCAL / 'private' / ('readback-' + checksum + '.json')
            require(not verify.exists(), 'Unreconciled private candidate already exists')
            owned_cli(['download', '-s', SESSION, remote, verify.relative_to(ROOT).as_posix()], own_until)
            require(sha(verify) == checksum, 'Actual VM candidate byte readback differs')
            published.update(path=remote, sha256=checksum, expires_at_epoch=read(verify)['expires_at_epoch'])
            # It is selected by a complete, verified immutable response only;
            # the prior referenced slot remains valid until that switch.
            return dict(endpoint=endpoint, remote_sha256=checksum, verified_readback=True)
        decision = access.tick(auth=auth, private=LOCAL / 'private/t1', line='mainline',
            endpoint=ENDPOINT, lease_deadline=allocation['hard_deadline'],
            unit_seconds=request['unit_seconds'], closeout_seconds=600, sync_seconds=180,
            pending=request['pending'], max_unconfirmed=1, max_lag_seconds=180,
            publish=publish, renew_margin_seconds=300 if not request['pending'] else 60)
        if decision['sync_allowed']:
            if not published:
                path = LOCAL / 'private/t1/short/access-mainline.json'
                checksum = sha(path)
                published.update(path='/content/m2_access_' + checksum + '.json', sha256=checksum,
                                 expires_at_epoch=read(path)['expires_at_epoch'])
            result['selected'] = published
        result.update(status='T1_DECISION', decision=decision)
    except BaseException as exc:
        result.update(status='T1_NOT_ADMITTED', error_type=type(exc).__name__,
                      decision=dict(start_new_work=False, sync_allowed=False))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        result['completed_epoch'] = time.time()
        write(response_path, result)
    print(json.dumps({key: value for key, value in result.items() if key != 'selected'}))


if __name__ == '__main__':
    require(sys.platform == 'linux', 'T1 master refresh runs only in local WSL')
    run(Path(sys.argv[1]), Path(sys.argv[2]))
