"""Root-owned bounded recovery of three committed ACT originals; no replay."""
import hashlib
import json
from pathlib import Path
import sys
import time
from datetime import timezone
import shutil

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'reports/project_status_20261029/continuation092'
PRIVATE = ROOT / '.runtime/drive_transport_20261021/private'
ACCESS = ROOT / '.runtime/pusht_min_train_20261021/private/bootstrap_access.json'
DRAFT = ROOT / 'reports/act_continuation_20261029/mechanism092/RECOVERY_DRAFT.json'
SCOPES = {'https://www.googleapis.com/auth/drive.readonly',
          'https://www.googleapis.com/auth/drive.file'}


def save(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2)


def run():
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from research.act_time_kaggle_20261026.revision005.windows_store_bridge import windows_transport
    from scripts.colab_maintenance_20261021.storage.windows_tls_route_v1 import make_session
    from research.act_continuation_20261027.recovery_readonly import make_store

    work = OUT / 'act_originals'
    work.mkdir(exist_ok=False)
    plan = json.loads(DRAFT.read_bytes())
    assert hashlib.sha256(DRAFT.read_bytes()).hexdigest() == '0a1884de2eead4d2a64bed67fc9ef2e565e1425924e8198bbcbbfb7f8e582591'
    assert len(plan['objects']) == 3 and sum(r['provider']['bytes'] for r in plan['objects']) == 33802240
    for ref in [plan['source_restore_plan'], plan['prior091_missing_identity_source']] + [x for row in plan['objects'] for x in [row['original_commit']]+row['source_refs']]:
        raw=(ROOT/ref['path']).read_bytes()
        assert len(raw)==ref['bytes'] and hashlib.sha256(raw).hexdigest()==ref['sha256']
    record = dict(started_epoch=time.time(), status='INTENT', provider_metadata_GETs=0,
                  provider_payload_GETs=0, OAuth_refresh_POSTs=0, provider_writes=0,
                  native_controls=0, model_queries=0, automatic_retries=0,
                  archive_bytes_max=33802240, wall_seconds_max=600, objects=[])
    save(work/'INTENT.json', dict(record, draft_sha256=hashlib.sha256(DRAFT.read_bytes()).hexdigest()))
    deadline = time.monotonic()+600
    session = make_session(route_mode='AUTO_EXISTING')
    record['route'] = session.doastra_route
    store = None
    floor=3*1024**3
    def guard(remaining=0):
        assert time.monotonic()<deadline, 'WALL_BUDGET_EXHAUSTED'
        assert not any(p.exists() for p in (ROOT/'STOP',OUT/'STOP',work/'STOP',DRAFT.parent/'STOP')), 'STOP_PRESERVED'
        assert shutil.disk_usage(ROOT).free >= floor+remaining, 'DISK_RESERVE_NOT_MET'
    original_request=session.request
    seen=set()
    allowed={row['provider']['file_id'] for row in plan['objects']}
    def bounded_request(method,url,**kwargs):
        guard()
        kwargs['allow_redirects']=False
        if method.upper()=='GET':
            ident=url.removeprefix('https://www.googleapis.com/drive/v3/files/')
            assert ident in allowed
            kind='payload' if kwargs.get('params',{}).get('alt')=='media' else 'metadata'
            key=(ident,kind)
            assert key not in seen, 'GET_RETRY_FORBIDDEN'
            seen.add(key)
        else:
            assert method.upper()=='POST' and url=='https://oauth2.googleapis.com/token'
        return original_request(method,url,**kwargs)
    session.request=bounded_request
    class GuardedWriter:
        def __init__(self,stream): self.stream=stream
        def write(self,data):
            guard(len(data))
            return self.stream.write(data)
    try:
        guard(33802240)

        # Reuse the existing lock and atomic private writer. Never copy master secrets.
        adapter = windows_transport()
        with adapter.lock(PRIVATE/'auth.lock'):
            info = json.loads((PRIVATE/'token.json').read_bytes())
            assert set(info['scopes']) == SCOPES and info['token_uri'] == 'https://oauth2.googleapis.com/token'
            creds = Credentials.from_authorized_user_info(info)
            request = Request(session=session)

            def refresh_once(*args, **kwargs):
                method = kwargs.get('method', args[1] if len(args)>1 else 'GET')
                url = kwargs.get('url', args[0] if args else '')
                assert record['OAuth_refresh_POSTs'] == 0
                assert method.upper() == 'POST' and url == 'https://oauth2.googleapis.com/token'
                record['OAuth_refresh_POSTs'] += 1
                return request(*args, **kwargs)

            expiry = creds.expiry
            if expiry is not None and expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
            if not (creds.valid and expiry is not None and expiry.timestamp()>time.time()+900):
                creds.refresh(refresh_once)
            expiry = creds.expiry
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
            assert expiry.timestamp()>time.time()+900
            if record['OAuth_refresh_POSTs']:
                adapter.save(PRIVATE/'token.json', json.loads(creds.to_json()))
            adapter.save(ACCESS, dict(access_token=creds.token, expires_at_epoch=expiry.timestamp(),
                                     scopes=sorted(SCOPES)))
            record['short_access_expiry'] = expiry.timestamp()
        store = make_store(ACCESS, work)
        store.api.session.close()
        store.api.session = session
        paths = {}
        for index, row in enumerate(plan['objects']):
            guard(sum(x['provider']['bytes'] for x in plan['objects'][index:]))
            p = row['provider']
            record['provider_metadata_GETs'] += 1
            meta = store.api.metadata(p['file_id'])
            assert meta['id'] == p['file_id'] and int(meta['size']) == p['bytes']
            assert p['parent_id'] in meta['parents']
            props = meta.get('appProperties', {})
            assert props.get('sha256') == p['sha256'] and props.get('doastra_line') == 'mainline'
            assert meta['name'] == p['generation']+'-'+p['sha256']
            if meta.get('sha256Checksum'):
                assert meta['sha256Checksum'] == p['sha256']
            save(work/('METADATA_%d.json'%index), meta)
            part = work/('ARCHIVE_%d.partial'%index)
            guard(sum(x['provider']['bytes'] for x in plan['objects'][index:]))
            record['provider_payload_GETs'] += 1
            with part.open('xb') as stream:
                count = store.api.verify_bytes(p['file_id'], p['sha256'], p['bytes'], GuardedWriter(stream))
            assert count == p['bytes'] and time.monotonic()<deadline
            target = work/('ARCHIVE_%d.tar'%index)
            part.rename(target)
            paths[row['unit']] = str(target)
            record['objects'].append(dict(unit=row['unit'], bytes=count, sha256=p['sha256'], path=str(target)))
        save(work/'ARCHIVES.json', paths)
        record['status'] = 'THREE_ORIGINAL_ARCHIVES_FULL_BYTE_VERIFIED_PENDING_ANALYSIS'
    except Exception as error:
        record.update(status='READ_FAILED_UNKNOWN_PRESERVED', error_type=type(error).__name__)
        message = str(error)
        if message.startswith('PROVIDER_HTTP_') or message.startswith('SHORT_TOKEN_'):
            record['safe_error'] = message
        for arg in getattr(error, 'args', ()):
            if isinstance(arg, dict) and arg.get('error') in {'invalid_grant','invalid_client','access_denied'}:
                record['oauth_error_enum'] = arg['error']
    finally:
        session.close()
        record['finished_epoch'] = time.time()
        record['minimum_free_disk_bytes'] = floor
        record['final_free_disk_bytes'] = shutil.disk_usage(ROOT).free
        record['actual_unique_GETs'] = len(seen)
        record['redirects_permitted'] = False
        save(work/'RESULT.json', record)
        print(json.dumps(record))
    return 0 if record['status'].startswith('THREE_') else 1


if __name__ == '__main__':
    raise SystemExit(run())
