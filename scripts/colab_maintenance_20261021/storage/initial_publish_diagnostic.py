"""Observe one initial credential publication through the owner's existing CLI.

No allocation, refresh, retries, worker activation or old-run repair. The caller
supplies its bounded Contents client and a new private attempt directory.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


class PublicationFailure(RuntimeError):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def private_write(path, data):
    path = Path(path)
    with path.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(path, 0o600)


def record(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.pending')
    private_write(temporary, (json.dumps(value, indent=2)+'\n').encode())
    os.replace(temporary, path)


def capture_once(argv, *, cwd, private, timeout):
    """Actual process outputs stay private, including TimeoutExpired partial bytes."""
    private = Path(private)
    # Exclusive intent prevents this operation being silently replayed.
    private_write(private/'CHILD_INTENT.json', json.dumps(dict(
        started_epoch=time.time(), argv_sha256=digest(json.dumps(argv).encode()))).encode())
    started = time.monotonic()
    try:
        child = subprocess.run(argv, cwd=cwd, capture_output=True, timeout=timeout)
        stdout, stderr = child.stdout, child.stderr
        result = dict(status='CHILD_RETURNED', returncode=child.returncode,
                      remote_execution='UNKNOWN_UNTIL_SLOT_READBACK')
    except subprocess.TimeoutExpired as error:
        stdout, stderr = error.stdout or b'', error.stderr or b''
        result = dict(status='CHILD_TIMEOUT', returncode=None, error_type='TimeoutExpired',
                      remote_execution='UNKNOWN_NO_REPLAY')
    except Exception as error:
        stdout, stderr = b'', b''
        result = dict(status='CHILD_START_OR_IO_FAILED', returncode=None,
                      error_type=type(error).__name__, remote_execution='UNKNOWN_NO_REPLAY')
    for name, data in [('stdout', stdout), ('stderr', stderr)]:
        if isinstance(data, str): data = data.encode()
        private_write(private/('child.'+name), data)
        result[name] = dict(bytes=len(data), sha256=digest(data))
    result['elapsed_seconds'] = time.monotonic()-started
    record(private/'CHILD_RESULT.json', result)
    return result


def promotion_code(candidate, destination, checksum):
    """Same atomic file operation as the frozen Smol adapter, no token in code."""
    return ('from pathlib import Path\nimport os,hashlib\n'
        f'src=Path({str(candidate)!r});dst=Path({str(destination)!r})\n'
        f'assert hashlib.sha256(src.read_bytes()).hexdigest()=={checksum!r}\n'
        'os.replace(src,dst);os.chmod(dst,0o600)\n'
        'print("Private access publication promoted")\n')


def promote_once(*, candidate, destination, checksum, deadline_epoch,
                 private, cli_path, alias, project_root, python=sys.executable):
    private = Path(private)
    script = private/'promotion.py'
    private_write(script, promotion_code(candidate, destination, checksum).encode())
    limit = min(30, deadline_epoch-time.time())
    if limit <= 1:
        raise PublicationFailure('NO_TIME_FOR_INITIAL_PROMOTION')
    relative = script.resolve().relative_to(Path(project_root).resolve()).as_posix()
    argv = [python, '-B', str(cli_path), 'exec', '-s', alias, '-f', relative,
            '--timeout', str(max(1, int(limit)-5))]
    return capture_once(argv, cwd=project_root, private=private, timeout=limit)


def remote_hash(client, path):
    value = client._request('GET', path, params={'content':'1', 'format':'text'})
    raw = value['content']
    data = base64.b64decode(raw) if value.get('format')=='base64' else raw.encode('utf8')
    return digest(data)


def publish_initial(client, path, *, endpoint, expected_endpoint, deadline_epoch,
                    remote_base, private, audit_path, cli_path, alias, project_root):
    """Old tick publisher ABI: only final slot bytes permit a positive receipt."""
    private = Path(private)
    if not private.is_dir():
        raise PublicationFailure('VERIFIED_NEW_PRIVATE_DIRECTORY_REQUIRED')
    audit_path = Path(audit_path)
    if audit_path.exists():
        raise PublicationFailure('EXISTING_PUBLICATION_ATTEMPT_RECONCILE_NO_REPLAY')
    private_write(private/'PUBLICATION_INTENT.json', json.dumps(dict(
        endpoint=endpoint, started_epoch=time.time(), no_automatic_replay=True)).encode())
    audit = dict(schema='doastra.storage.initial_publication_diagnostic.v1',
        endpoint=endpoint, started_epoch=time.time(), status='IN_PROGRESS',
        stage='IDENTITY', events=[], worker_active_verified=False,
        provider_probe_verified=False)
    record(audit_path, audit)
    stage_started = time.monotonic()
    def advance(stage):
        nonlocal stage_started
        now = time.monotonic()
        audit['events'].append(dict(stage=audit['stage'], elapsed_seconds=now-stage_started))
        audit['stage'] = stage
        stage_started = now
        record(audit_path, audit)
    try:
        if not endpoint or endpoint != expected_endpoint:
            raise PublicationFailure('ENDPOINT_IDENTITY_MISMATCH')
        checksum = digest(Path(path).read_bytes())
        candidate = remote_base+'/.private/access-'+checksum+'.json'
        destination = remote_base+'/.private/access.json'
        audit.update(candidate_sha256=checksum)
        advance('CANDIDATE_UPLOAD')
        client.upload(str(path), candidate)  # Exactly once, no hidden write retry.
        advance('CANDIDATE_READBACK')
        if remote_hash(client, candidate) != checksum:
            raise PublicationFailure('CANDIDATE_READBACK_MISMATCH')
        advance('PROMOTION_CHILD')
        result = promote_once(candidate=candidate, destination=destination,
            checksum=checksum, deadline_epoch=deadline_epoch, private=private,
            cli_path=cli_path, alias=alias, project_root=project_root)
        audit['child'] = result; record(audit_path, audit)
        if result['status'] != 'CHILD_RETURNED' or result['returncode'] != 0:
            raise PublicationFailure('PROMOTION_CHILD_NOT_CONFIRMED')
        advance('FINAL_SLOT_READBACK')
        if remote_hash(client, destination) != checksum:
            raise PublicationFailure('FINAL_SLOT_READBACK_MISMATCH')
        advance('COMPLETE')
        audit.update(status='INITIAL_SLOT_READBACK_ONLY',
                     completed_epoch=time.time())
        record(audit_path, audit)
        return dict(endpoint=endpoint, remote_sha256=checksum, verified_readback=True,
                    worker_active_verified=False, provider_probe_verified=False)
    except Exception as error:
        audit['events'].append(dict(stage=audit['stage'],
            elapsed_seconds=time.monotonic()-stage_started, status='FAILED_OR_UNKNOWN'))
        raw = traceback.format_exc().encode()
        private_write(private/'exception.txt', raw)
        audit.update(status='NOT_CONFIRMED_RECONCILE_ORIGINAL_ATTEMPT',
                     error_type=type(error).__name__, failed_epoch=time.time())
        audit['private_exception'] = dict(name='exception.txt', bytes=len(raw), sha256=digest(raw))
        if isinstance(error, PublicationFailure): audit['error_enum'] = str(error)
        record(audit_path, audit)
        raise PublicationFailure('INITIAL_PUBLICATION_'+audit['stage']+'_FAILED') from None


def require_sync_decision(decision, audit_path):
    """Call immediately after old tick(), BEFORE looking for local candidates."""
    safe = {key:decision[key] for key in ('start_new_work','sync_allowed',
        'published_readback','credential_renewed') if type(decision.get(key)) is bool}
    reasons = {'CREDENTIAL_RENEWAL_OR_PUBLISH_FAILED','LEASE_CLOSEOUT_RESERVE',
        'CLOUD_CONFIRMATION_LAG','UNCONFIRMED_GENERATION_CAP',
        'WITHIN_FROZEN_BOUNDS','NO_TIME_FOR_BOUNDED_SYNC'}
    errors = {'RuntimeError','TimeoutError','TransportError','ConnectionError',
              'PermissionError','OSError','PublicationFailure','ValueError','KeyError'}
    if 'reason' in decision:
        safe['reason'] = decision['reason'] if decision['reason'] in reasons else 'OTHER_REASON'
    if 'error_type' in decision:
        safe['error_type'] = decision['error_type'] if decision['error_type'] in errors else 'OTHER_EXCEPTION'
    record(audit_path, dict(schema='doastra.storage.t1_decision.v1', decision=safe,
                           observed_epoch=time.time()))
    if decision.get('sync_allowed') is not True or decision.get('published_readback') is not True:
        raise PublicationFailure('T1_DECISION_NOT_SYNC_ALLOWED_SEE_ORIGINAL_STAGE_AUDIT')
    return decision
