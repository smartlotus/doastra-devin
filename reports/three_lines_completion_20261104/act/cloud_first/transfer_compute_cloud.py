"""Move one verified Kaggle archive through a private cloud runner into Drive."""

import argparse
import configparser
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import urlsplit

from build_compute_cloud_input import config_path
from accept_cloud import (FOLDER_ID, RECEIPTS, _commit_compact, compact_paths, drive_metadata,
                          json_bytes, manifest_for, persist, verify_drive_object)
from common import (HERE, ROOT, acceptance_path, lock, prepared, proof, put, read,
                    require_running_allowed)
from research.act_cloud_first.drive_export import DriveSession

REPO = 'smartlotus/doastraforgpt'
WORKFLOW = '.github/workflows/act_cloud_transfer.yml'
RUNTIME = ROOT / '.runtime/act_cloud_first'
PASS = 'DRIVE_EXPORT_FULL_BYTE_SHA_COMMITTED'


class ProviderCommandError(RuntimeError):
    def __init__(self, program, operation, result):
        super().__init__(f'{program} {operation} failed (exit {result.returncode})')
        self.transient = bool(re.search(
            r'connection|could not resolve|timed out|timeout|TLS|SSL|handshake|EOF|'
            r'RPC failed|curl \d+|remote end hung up|unexpected disconnect|HTTP (429|50[234])',
            result.stderr, re.IGNORECASE))
        # A failed push is reconciled against the immutable branch before any resend.
        if program == 'git' and operation == 'push' and result.returncode == 128:
            permanent = re.search(
                r'authentication failed|permission denied|access denied|repository not found|'
                r'invalid credentials|could not read username|no space left|disk full|cannot lock',
                result.stderr, re.IGNORECASE)
            self.transient = permanent is None


def command(program, *args, data=None, timeout=45):
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='never')
    options = ['-c', 'gc.auto=0', '-c', 'maintenance.auto=false',
               '-c', 'http.lowSpeedLimit=1024', '-c', 'http.lowSpeedTime=30'] if program == 'git' else []
    result = subprocess.run([program, *options, *args], cwd=ROOT, input=data, capture_output=True,
                            text=True, encoding='utf8', timeout=timeout, env=env,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if result.returncode:
        raise ProviderCommandError(program, args[0], result)
    return result.stdout.strip()


def drive_session():
    config = configparser.ConfigParser(interpolation=None)
    config.read(Path(os.environ['APPDATA']) / 'rclone/rclone.conf', encoding='utf8')
    remote = config['gdrive']
    assert remote['type'] == 'drive' and remote['scope'].split(',') == ['drive.file']
    token = json.loads(remote['token'])
    expiry = datetime.fromisoformat(token['expiry']).timestamp()
    drive = DriveSession(dict(client_id=remote['client_id'], client_secret=remote['client_secret'],
                              refresh_token=token['refresh_token'],
                              access_token=token['access_token'] if expiry > time.time() + 2400 else '',
                              expiry_epoch=expiry))
    folder = drive.request('GET', f'https://www.googleapis.com/drive/v3/files/{FOLDER_ID}',
                           params={'fields': 'id,trashed,capabilities(canAddChildren)'}).json()
    assert folder['id'] == FOLDER_ID and not folder['trashed'] and folder['capabilities']['canAddChildren']
    assert drive.expiry > time.time() + 1200
    return drive


def upload_session(drive, archive, *, file_id=None):
    if file_id is None:
        ids = drive.request('GET', 'https://www.googleapis.com/drive/v3/files/generateIds',
                            params={'count': 1, 'space': 'drive', 'type': 'files'}).json()['ids']
        file_id, = ids
    assert re.fullmatch(r'[A-Za-z0-9_-]+', file_id)
    response = drive.request(
        'POST', 'https://www.googleapis.com/upload/drive/v3/files',
        params={'uploadType': 'resumable', 'fields': 'id,name,size,parents,sha256Checksum'},
        headers={'X-Upload-Content-Length': str(archive['bytes']), 'X-Upload-Content-Type': 'application/gzip'},
        json={'id': file_id, 'name': archive['name'], 'parents': [FOLDER_ID],
              'appProperties': {'doastra_line': 'act', 'sha256': archive['sha256']}},
    )
    location = response.headers['Location']
    response.close()
    endpoint = urlsplit(location)
    assert (endpoint.scheme, endpoint.netloc, endpoint.path) == (
        'https', 'www.googleapis.com', '/upload/drive/v3/files')
    return file_id, location


def send_transfer(binding, source_url, drive, location, folder):
    require_running_allowed(binding['revision'])
    assert urlsplit(source_url).hostname == 'www.kaggleusercontent.com'
    spec = dict(source_url=source_url, upload_url=location, drive_access_token=drive.access_token,
                drive_expiry_epoch=drive.expiry, folder_id=FOLDER_ID, **{
                    key: binding[key] for key in ('revision', 'prep', 'archive', 'drive_file_id')})
    command('gh', 'secret', 'set', binding['secret'], '--repo', REPO, data=json.dumps(spec))
    require_running_allowed(binding['revision'])
    command('git', 'push', 'origin', f'{binding["head"]}:refs/heads/{binding["branch"]}', timeout=90)
    persist(folder / 'TRANSFER_PUSHED.json', json_bytes({key: binding[key] for key in ('head', 'branch')}))


def reconcile_dispatch(binding, source_url, folder):
    """Resume an unsent transfer only after reconciling its original immutable identity."""
    import requests

    if (folder / 'TRANSFER_PUSHED.json').exists():
        assert read(folder / 'TRANSFER_PUSHED.json') == {key: binding[key] for key in ('head', 'branch')}
        return
    assert re.fullmatch(r'[0-9a-f]{40}', binding['head'])
    suffix = binding['secret'].removeprefix('ACT_TRANSFER_')
    assert re.fullmatch(r'\d{3}_\d+', suffix)
    assert int(suffix.split('_', 1)[0]) == binding['revision'] and binding['automatic_replay'] is False
    assert binding['branch'] == f'codex/act-cloud-transfer-{suffix}'
    assert command('git', 'show', '-s', '--format=%B', binding['head']) == suffix
    command('git', 'cat-file', '-e', f'{binding["head"]}:{WORKFLOW}')
    command('git', 'cat-file', '-e', f'{binding["head"]}:research/act_cloud_first/ci_transfer.py')
    assert command('gh', 'repo', 'view', REPO, '--json', 'isPrivate', '--jq', '.isPrivate') == 'true'
    remote = command('git', 'ls-remote', 'origin', f'refs/heads/{binding["branch"]}')
    runs = json.loads(command('gh', 'run', 'list', '--repo', REPO, '--branch', binding['branch'],
                              '--commit', binding['head'], '--limit', '4', '--json', 'headSha,headBranch,event'))
    if remote or runs:
        if remote:
            assert remote.split() == [binding['head'], f'refs/heads/{binding["branch"]}']
        assert all((run['headSha'], run['headBranch'], run['event']) == (
            binding['head'], binding['branch'], 'push') for run in runs)
        assert len(runs) <= 1
        persist(folder / 'TRANSFER_PUSHED.json', json_bytes({key: binding[key] for key in ('head', 'branch')}))
        return
    require_running_allowed(binding['revision'])
    drive = drive_session()
    try:
        drive.request('GET', f'https://www.googleapis.com/drive/v3/files/{binding["drive_file_id"]}',
                      params={'fields': 'id'}).close()
    except requests.HTTPError as error:
        if error.response.status_code != 404:
            raise
    else:
        raise RuntimeError('Reserved Drive file already exists. Reconcile its original transfer.')
    file_id, location = upload_session(drive, binding['archive'], file_id=binding['drive_file_id'])
    assert file_id == binding['drive_file_id']
    put(folder / f'RECOVERY_{time.time_ns()}.json', dict(head=binding['head'], branch=binding['branch'],
        drive_file_id=file_id, remote_ref_absent=True, workflow_run_absent=True,
        drive_file_absent=True, automatic_replay=False))
    send_transfer(binding, source_url, drive, location, folder)


def dispatch(revision, prep, archive, source_url, folder, source_commit):
    require_running_allowed(revision)
    assert re.fullmatch(r'[0-9a-f]{40}', source_commit)
    assert command('gh', 'repo', 'view', REPO, '--json', 'isPrivate', '--jq', '.isPrivate') == 'true'
    command('git', 'cat-file', '-e', f'{source_commit}:{WORKFLOW}')
    tree = command('git', 'rev-parse', f'{source_commit}^{{tree}}')
    suffix = f'{revision:03}_{time.time_ns()}'
    branch = f'codex/act-cloud-transfer-{suffix}'
    secret = f'ACT_TRANSFER_{suffix}'
    head = command('git', 'commit-tree', tree, '-p', source_commit, '-m', suffix)
    assert urlsplit(source_url).hostname == 'www.kaggleusercontent.com'
    small_archive = {key: archive[key] for key in ('name', 'bytes', 'sha256')}
    drive = drive_session()
    file_id, location = upload_session(drive, small_archive)
    require_running_allowed(revision)
    binding = dict(revision=revision, prep=prep, archive=small_archive, drive_file_id=file_id,
                   branch=branch, head=head, secret=secret, automatic_replay=False)
    put(folder / 'TRANSFER_ATTEMPT.json', binding)
    send_transfer(binding, source_url, drive, location, folder)
    return binding


def observe_transfer(binding, folder, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        data = command('gh', 'run', 'list', '--repo', REPO, '--branch', binding['branch'],
                       '--commit', binding['head'], '--limit', '4', '--json',
                       'databaseId,status,conclusion,headSha,headBranch,event')
        matches = json.loads(data)
        if matches:
            run, = matches
            assert (run['headSha'], run['headBranch'], run['event']) == (binding['head'], binding['branch'], 'push')
            if run['status'] == 'completed':
                break
        time.sleep(15)
    else:
        raise TimeoutError('Cloud transfer is pending. Reconcile this same GitHub run.')
    secrets = json.loads(command('gh', 'secret', 'list', '--repo', REPO, '--json', 'name'))
    if any(secret['name'] == binding['secret'] for secret in secrets):
        command('gh', 'secret', 'delete', binding['secret'], '--repo', REPO)
    assert run['conclusion'] == 'success', 'Cloud transfer did not report success. Reconcile the Drive file ID.'
    run_id = str(run['databaseId'])
    jobs = json.loads(command('gh', 'run', 'view', run_id, '--repo', REPO, '--json', 'jobs'))['jobs']
    job, = jobs
    assert job['name'] == 'transfer' and job['conclusion'] == 'success'
    assert type(job['databaseId']) is int and job['databaseId'] > 0
    log = command('gh', 'api', '--allow-escape-sequences',
                  f'repos/{REPO}/actions/jobs/{job["databaseId"]}/logs', timeout=90)
    receipts = re.findall(r'ACT_TRANSFER_RECEIPT (\{[^\r\n]*\})', log)
    result = json.loads(receipts[0]) if len(receipts) == 1 else None
    assert result is not None and result['status'] == PASS and result['automatic_replay'] is False
    assert result['revision'] == binding['revision'] and result['prep'] == binding['prep']
    assert result['folder_id'] == FOLDER_ID and result['provider_mutations'] == 1
    uploaded = result['uploaded']
    assert uploaded['file_id'] == binding['drive_file_id'] and uploaded['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
    assert all(uploaded[key] == value for key, value in binding['archive'].items())
    result['github'] = {'run_id': run['databaseId'], 'head': binding['head'], 'branch': binding['branch']}
    persist(folder / 'TRANSFER_RECEIPT.json', json_bytes(result))
    return result


def accept_transfer(revision, config, packed, transferred):
    archive = dict(schema='act-kaggle-drive-export-v1', status=PASS, revision=revision, folder_id=FOLDER_ID,
                   provider_mutations=1, automatic_replay=False, archive=packed['archive'],
                   uploaded=transferred['uploaded'], cloud_transfer=transferred['github'])
    names = set(config['expected_names'])
    _, compact_names = compact_paths(names)
    manifest, uploaded = manifest_for(revision, archive, names)
    assert all(manifest[name] == expected for name, expected in config['original_compact'].items())
    verify_drive_object(uploaded, drive_metadata(uploaded['name']))
    compact = Path(packed['compact_path'])
    bodies = {name: (compact / name).read_bytes() for name in (*RECEIPTS[1:], *compact_names)}
    bodies[RECEIPTS[0]] = json_bytes(archive)
    assert json.loads(bodies[RECEIPTS[1]])['completed_units'] == config['completed_units']
    output = RUNTIME / f'act{revision:03}_native_recovery001'
    publication = dict(transferred['prep'], transfer=transferred['github'], input_config=proof(config_path(revision)))
    with lock(HERE / '.act_chain.lock'):
        target = acceptance_path(revision)
        if target.exists():
            existing = read(target)
            assert existing['cloud_storage']['archive'] == uploaded
            assert existing['cloud_storage']['publisher'] == publication
            return existing
        return _commit_compact(revision, prepared(revision), config['identity'], names, bodies, output,
                               publication=publication)


def run(revision, source_commit, wait_seconds):
    from pack_compute_cloud import observe
    from research.kaggle_adapter_20261024.account import authenticated_api
    from science import analyze

    path = config_path(revision)
    config = read(path)
    folder = RUNTIME / f'transfer{revision:03}'
    folder.mkdir(exist_ok=True)
    with lock(folder / '.lock'):
        packed = observe(authenticated_api(), path)
        assert packed['provider_status'] == 'COMPLETE' and 'archive' in packed
        prep = {key: packed[key] for key in ('ref', 'kernel_id', 'version', 'provider_status', 'source_sha256')}
        attempt_path = folder / 'TRANSFER_ATTEMPT.json'
        receipt_path = folder / 'TRANSFER_RECEIPT.json'
        if attempt_path.is_file():
            attempt = read(attempt_path)
            assert attempt['prep'] == prep and attempt['revision'] == revision
            assert all(packed['archive'][key] == value for key, value in attempt['archive'].items())
            if not receipt_path.is_file():
                reconcile_dispatch(attempt, packed['source_url'], folder)
        else:
            attempt = dispatch(revision, prep, packed['archive'], packed['source_url'], folder, source_commit)
        transferred = read(receipt_path) if receipt_path.is_file() else observe_transfer(attempt, folder, wait_seconds)
        assert transferred['prep'] == prep
        record = accept_transfer(revision, config, packed, transferred)
        analyze(revision)
        return {'status': record['status'], 'partition': record['formal_partition_after'],
                'archive': record['cloud_storage']['archive'], 'github': transferred['github']}


if __name__ == '__main__':
    import requests

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision', type=int)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--wait-seconds', type=int, default=1800)
    args = parser.parse_args()
    if not 0 < args.wait_seconds <= 3600:
        parser.error('--wait-seconds must be between 1 and 3600')
    try:
        print(json.dumps(run(args.revision, args.source_commit, args.wait_seconds)), flush=True)
    except requests.RequestException as error:
        status = getattr(error.response, 'status_code', None)
        raise SystemExit(f'Provider request failed ({type(error).__name__}, HTTP {status})') from None
