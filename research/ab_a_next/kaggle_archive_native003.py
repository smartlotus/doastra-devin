"""Archive the completed native003 bytes using the existing Kaggle Drive Secret."""
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import time

import requests

import ab_a_transfer_base as transport
from native_artifact_validate import audit_archive


def publish(binding):
    work = Path('/kaggle/working')
    if Path.cwd().resolve() != work:
        raise ValueError('Kaggle working directory required')
    receipt_path = work / 'NATIVE003_DRIVE_ACCEPTANCE.json'
    if receipt_path.exists():
        raise FileExistsError('Reconcile the existing publisher receipt')
    archive = binding['archive']
    file_id = binding['drive_file_id']
    folder_id = binding['folder_id']
    source_ref = binding['compute']['ref']
    owner, slug = source_ref.split('/')
    input_root = Path('/kaggle/input')
    mounts = [root for root in (input_root / 'notebooks' / owner / slug, input_root / slug)
              if root.is_dir() and not root.is_symlink()]
    candidates = [root / archive['name'] for root in mounts if (root / archive['name']).is_file()]
    if len(candidates) != 1 or candidates[0].is_symlink():
        raise ValueError('Exact original archive mount required')
    audited = audit_archive(candidates[0], archive, binding['expected_spec'])
    if audited['status'] != 'NATIVE_ARCHIVE_EXECUTION_RECOMPUTED_PASS':
        raise ValueError('Complete native execution audit required')

    from kaggle_secrets import UserSecretsClient
    oauth = json.loads(UserSecretsClient().get_secret('DOASTRA_GDRIVE_OAUTH_JSON'))
    if oauth.get('token_uri') != 'https://oauth2.googleapis.com/token':
        raise ValueError('Unexpected Google OAuth endpoint')
    with requests.Session() as client:
        with client.post(oauth['token_uri'], data={
            'client_id': oauth['client_id'], 'client_secret': oauth['client_secret'],
            'refresh_token': oauth['refresh_token'], 'grant_type': 'refresh_token',
        }, timeout=30, allow_redirects=False) as response:
            if response.status_code != 200:
                raise RuntimeError('Google OAuth refresh failed')
            token = response.json()
        spec = dict(archive=archive, folder_id=folder_id, drive_file_id=file_id,
                    drive_access_token=token['access_token'],
                    drive_expiry_epoch=time.time() + float(token.get('expires_in', 3600)))
        transport.require_access(spec)
        opener = transport.build_opener(transport.NoRedirect())
        api_path = f'https://www.googleapis.com/drive/v3/files/{file_id}'
        headers = {'Authorization': 'Bearer ' + spec['drive_access_token']}
        with transport.request(opener, api_path + '?fields=id', headers=headers) as response:
            current = response.status
        if current != 200:
            if current != 404:
                raise RuntimeError('Could not verify existing Drive object state')
            with transport.request(opener, f'https://www.googleapis.com/drive/v3/files/{folder_id}?fields=id,trashed,capabilities(canAddChildren)',
                                   headers=headers) as response:
                if response.status != 200:
                    raise RuntimeError('Drive destination is unavailable')
                destination = transport.read_json(response)
            if destination.get('id') != folder_id or destination.get('trashed') is not False or not destination.get('capabilities', {}).get('canAddChildren'):
                raise ValueError('Drive destination identity or permissions differ')
            attempt = work / 'NATIVE003_DRIVE_UPLOAD_ATTEMPT.json'
            with attempt.open('x', encoding='utf8') as stream:
                json.dump(dict(run_id=binding['run_id'], drive_file_id=file_id,
                               archive_sha256=archive['sha256'], automatic_replay=False), stream)
            with client.post('https://www.googleapis.com/upload/drive/v3/files',
                params={'uploadType': 'resumable', 'fields': 'id'},
                headers=dict(headers, **{'X-Upload-Content-Length': str(archive['bytes']),
                                         'X-Upload-Content-Type': 'application/gzip'}),
                json={'id': file_id, 'name': archive['name'], 'parents': [folder_id],
                      'appProperties': {'doastra_line': 'ab_a', 'run_id': binding['run_id'], 'sha256': archive['sha256']}},
                timeout=30, allow_redirects=False) as response:
                if response.status_code not in (200, 201):
                    raise RuntimeError('Drive refused the reserved ID upload session')
                upload_url = response.headers.get('Location', '')
            endpoint = transport.endpoint(upload_url)
            if endpoint.hostname != transport.DRIVE_HOST or endpoint.path != '/upload/drive/v3/files' or len(transport.parse_qs(endpoint.query).get('upload_id', ())) != 1:
                raise ValueError('Unexpected resumable endpoint')
            # Keep the session pointer in runtime memory only. The ID is fixed across attempts.
            spec['upload_url'] = upload_url
            transport.upload_archive(opener, spec, candidates[0])
        transport.readback(opener, spec)
    uploaded = {k: archive[k] for k in ('name', 'bytes', 'sha256')}
    uploaded.update(file_id=file_id, provider_readback='FULL_BYTE_SHA256_PASS')
    receipt = dict(schema='cloud-direct-write-v1', status='FULL_BYTE_SHA256_PASS', run_id=binding['run_id'],
                   folder_id=folder_id, uploaded=uploaded, compute=binding['compute'],
                   archive=archive, compact_results=binding['compact_results'], native_archive_audit=audited,
                   automatic_replay=False, scientific_calls=0, observed_utc=datetime.now(timezone.utc).isoformat())
    pending = receipt_path.with_suffix('.part')
    with pending.open('x', encoding='utf8') as stream:
        json.dump(receipt, stream, separators=(',', ':'), allow_nan=False)
    pending.rename(receipt_path)
    print(json.dumps({'status': receipt['status'], 'file_id': file_id, 'bytes': archive['bytes']}))


def main(binding):
    signal.signal(signal.SIGALRM, transport.deadline)
    signal.alarm(850)
    try:
        publish(binding)
    except Exception as error:
        # HTTP exceptions can contain signed URLs. Report the type only.
        print('NATIVE003_ARCHIVE_NEEDS_RECONCILIATION ' + type(error).__name__)
        raise SystemExit(1) from None
    finally:
        signal.alarm(0)
