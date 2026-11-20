"""Root-only fixed CPU004 inputs. Imports perform no authentication/provider I/O."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
import uuid
import zipfile

from research.act_time_kaggle_20261026.revision004 import host
from research.act_time_20261021.formal_access import credential
from research.act_time_20261021.formal_contract import file_sha, read
from research.act_time_20261021.formal_ledger import durable_new
from research.b1_remaining_kaggle_20261025.dataset_transport import metadata, indexed_files
from scripts.colab_maintenance_20261021.runtime.capture import protect

STATE = host.ROOT / '.runtime/act_time_kaggle_20261026/cpu004_input_staging'
SOURCE_SHA = '0a1d4608c58ffe384b83f20611c8944a2cf42fd9e6bbaa18000f693e5ede1c2b'
TARGETS = {'source': (host.SOURCE_DATASET, 'source_bundle.json'),
           'private': (host.PRIVATE_DATASET, 'access.json')}


def quiet():
    stack = contextlib.ExitStack()
    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
    stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
    return stack


def protected_new(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False, mode=0o700)
    os.chmod(path, 0o700)
    protect(path)
    return path


def write_bytes(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())


def disjoint(paths):
    paths = [Path(p).resolve() for p in paths]
    if any(a == b or a in b.parents or b in a.parents
           for i, a in enumerate(paths) for b in paths[i+1:]):
        raise ValueError('Independent protected locations required')


def absent(api, ref):
    token = None; seen = set()
    for unused in range(12):
        response = api.dataset_list_with_response(mine=True, page_token=token, page_size=100)
        if response is None: raise ValueError('Inventory unavailable')
        if any(row.ref == ref for row in response.datasets or []):
            raise ValueError('Existing dataset: reconcile only')
        token = response.next_page_token
        if not token: return
        if token in seen: raise ValueError('Inventory pagination cycle')
        seen.add(token)
    raise ValueError('Inventory bound exceeded')


def payload(kind, access=None):
    host.check(host.BASE)
    path = host.BASE / 'input/source_bundle.json' if kind == 'source' else Path(access).resolve()
    if path.is_symlink(): raise ValueError('Symlink input forbidden')
    if kind == 'private': protect(path.parent, verify=True)
    sha = file_sha(path)
    expiry = None
    if kind == 'source':
        if sha != SOURCE_SHA: raise ValueError('Exact packet002 source required')
    else:
        if path.stat().st_size > 16384: raise ValueError('Short grant size exceeded')
        expiry = credential(path, sha, time.time()+600)['expires_at_epoch']
    return path, sha, expiry


def validate_upload(directory, kind, sha):
    ref, name = TARGETS[kind]
    expected = dict(id=ref, title=ref.split('/')[1], licenses=[dict(name='other')])
    if (set(p.name for p in directory.iterdir()) != {name, 'dataset-metadata.json'}
            or any(not p.is_file() or p.is_symlink() for p in directory.iterdir())
            or read(directory/'dataset-metadata.json') != expected
            or file_sha(directory/name) != sha):
        raise ValueError('Upload membership/identity changed')
    if kind == 'private': credential(directory/name, sha, time.time()+600)


def create_once(api, kind, staging, readback, temporary, access=None):
    ref, name = TARGETS[kind]
    path, sha, expiry = payload(kind, access)
    disjoint([staging, readback, temporary, path.parent, STATE])
    op = STATE/kind
    STATE.mkdir(parents=True, exist_ok=True)
    # The mkdir is the permanent, global per-ref claim, before any provider call.
    op.mkdir(exist_ok=False)
    durable_new(op/'INTENT.json', dict(ref=ref, version=1, private=True, sha256=sha,
        bytes=path.stat().st_size, expires_at_epoch=expiry,
        staging=str(Path(staging).resolve()), readback=str(Path(readback).resolve()),
        temporary=str(Path(temporary).resolve()), automatic_retry=False))
    stage = protected_new(staging); protected_new(readback); temp = protected_new(temporary)
    upload = stage/'upload'; upload.mkdir(mode=0o700)
    write_bytes(upload/name, path.read_bytes())
    write_bytes(upload/'dataset-metadata.json', json.dumps(dict(id=ref,
        title=ref.split('/')[1], licenses=[dict(name='other')])).encode())
    protect(stage, verify=True); validate_upload(upload, kind, sha)
    old_retry = api.with_retry; old_temp = tempfile.tempdir
    old_attempts = api.MAX_UPLOAD_RESUME_ATTEMPTS
    def once(func, *args, **kwargs):
        kwargs['max_retries'] = 1
        return old_retry(func, **kwargs)
    try:
        with quiet():
            absent(api, ref)
            validate_upload(upload, kind, sha)
            api.with_retry = once; api.MAX_UPLOAD_RESUME_ATTEMPTS = 1
            tempfile.tempdir = str(temp)
            # One create invocation; response may contain upload tokens and is discarded.
            api.dataset_create_new(str(upload), public=False, quiet=True,
                convert_to_csv=False, dir_mode='skip')
        durable_new(op/'RETURNED.json', dict(status='CREATE_RETURNED_READBACK_REQUIRED'))
        return dict(status='CREATE_RETURNED_READBACK_REQUIRED', ref=ref)
    except BaseException as exc:
        durable_new(op/'UNKNOWN.json', dict(status='UNKNOWN_NO_REPLAY', error_type=type(exc).__name__))
        raise
    finally:
        api.with_retry = old_retry; api.MAX_UPLOAD_RESUME_ATTEMPTS = old_attempts
        tempfile.tempdir = old_temp


def admission():
    receipts = [STATE/k/'READBACK.json' for k in TARGETS]
    if not all(p.exists() for p in receipts): return None
    datasets = {TARGETS[k][0]: read(STATE/k/'READBACK.json') for k in TARGETS}
    if datasets[TARGETS['private'][0]]['expires_at_epoch'] < time.time()+600:
        raise ValueError('Admission grant lifetime below600s; no restage')
    value = dict(schema='acttime.cpu004.private-input-readback.v1', datasets=datasets)
    target = STATE/'ADMISSION.json'
    if target.exists():
        if read(target) != value: raise ValueError('Admission changed')
    else: durable_new(target, value)
    return str(target)


def readback(api, kind):
    host.check(host.BASE)
    ref, name = TARGETS[kind]; op = STATE/kind; intent = read(op/'INTENT.json')
    if intent['ref'] != ref or intent['version'] != 1 or intent['private'] is not True:
        raise ValueError('Original intent mismatch')
    if kind == 'source' and intent['sha256'] != SOURCE_SHA: raise ValueError('Source mismatch')
    destination = Path(intent['readback']); temp = Path(intent['temporary'])
    protect(destination, verify=True); protect(temp, verify=True)
    with quiet():
        if metadata(api, ref) != dict(private=True, version=1):
            raise ValueError('Exact private version1 required')
        if indexed_files(api, ref+'/1') != {name: intent['bytes']}:
            return dict(status='INDEX_PENDING_NO_RESTAGE', ref=ref)
        attempt = destination/uuid.uuid4().hex; attempt.mkdir(mode=0o700)
        old_temp = tempfile.tempdir
        try:
            tempfile.tempdir = str(temp)
            api.dataset_download_file(ref+'/1', name, path=str(attempt), quiet=True,
                force=False, unzip=False)
        finally: tempfile.tempdir = old_temp
    candidate = attempt/name
    if not candidate.exists():
        with zipfile.ZipFile(attempt/(name+'.zip')) as archive:
            if archive.namelist() != [name]: raise ValueError('Unexpected zip member')
            if archive.getinfo(name).file_size != intent['bytes']: raise ValueError('Wrong zip size')
            write_bytes(candidate, archive.read(name))
    os.chmod(candidate, 0o600)
    if candidate.stat().st_size != intent['bytes'] or file_sha(candidate) != intent['sha256']:
        raise ValueError('Full byte readback mismatch')
    if kind == 'private':
        expiry = credential(candidate, intent['sha256'], time.time()+600)['expires_at_epoch']
        if expiry != intent['expires_at_epoch']: raise ValueError('Expiry mismatch')
    with quiet():
        if metadata(api, ref) != dict(private=True, version=1): raise ValueError('Version/privacy changed')
    receipt = dict(version=1, private=True, full_byte_readback_verified=True,
                   files={name: dict(sha256=intent['sha256'], bytes=intent['bytes'])})
    if kind == 'private': receipt['expires_at_epoch'] = intent['expires_at_epoch']
    target = op/'READBACK.json'
    if target.exists():
        if read(target) != receipt: raise ValueError('Receipt changed')
    else: durable_new(target, receipt)
    return dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED', ref=ref,
                admission=admission())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=[k+'-'+c for k in TARGETS for c in ('create-once','readback')])
    parser.add_argument('--access'); parser.add_argument('--staging')
    parser.add_argument('--readback'); parser.add_argument('--temporary')
    args = parser.parse_args(); kind, command = args.command.split('-', 1)
    try:
        if command == 'create-once':
            if not all((args.staging,args.readback,args.temporary)) or (kind=='private' and not args.access):
                raise ValueError('Explicit protected locations required')
            payload(kind,args.access)  # Reject master/expired inputs before authentication.
        from research.kaggle_adapter_20261024.account import authenticated_api
        with quiet(): api = authenticated_api()
        result = (create_once(api,kind,args.staging,args.readback,args.temporary,args.access)
                  if command=='create-once' else readback(api,kind))
        print(json.dumps(result)); return 0
    except BaseException as exc:
        print(json.dumps(dict(status='STOP_NO_MUTATION_RETRY', error_type=type(exc).__name__)))
        return 1


if __name__ == '__main__': raise SystemExit(main())
