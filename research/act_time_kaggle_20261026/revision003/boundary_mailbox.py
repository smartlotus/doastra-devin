"""Private Drive mailbox transport for the unchanged ACT boundary protocol.

Reuses original Store.put/DriveAPI, never Kaggle credentials or a refresh token.
Logical /content paths are protocol names, not a claim of Colab VM access.
Root must bootstrap one access-only grant through a private Kaggle input.
"""
import io
import json
from pathlib import Path, PurePosixPath
import re
import time

from research.act_time_20261021.formal_access import (
    Worker, BoundaryPause, credential, remote, request_id, service, verify_envelope,
)
from research.act_time_20261021.formal_contract import digest, file_sha, read

API = 'https://www.googleapis.com/drive/v3/'
MAX_ENVELOPE = 65536


def require_bound_store(store, expected_parent):
    """Refuse before namespace() can create anything, and before any put()."""
    state = Path(store.private) / 'namespaces.json'
    if not state.is_file():
        raise ValueError('Existing bound Store namespace journal required before writes')
    record = read(state).get('act_time', {})
    if record.get('status') != 'READY' or record.get('id') != expected_parent:
        raise ValueError('Store namespace differs before write')
    if store.namespace('act_time') != expected_parent:
        raise ValueError('Actual Store namespace differs before write')


class DriveContents:
    """The upload/download ABI consumed by original formal_access.service.

    Scope prefix must be unique to this owned boot and restored with its Store
    journals. Duplicate immutable objects are ambiguous, never 'pick latest'.
    """
    def __init__(self, store, base, boot_id, parent_id):
        remote(base, 'check')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', parent_id):
            raise ValueError('Exact existing namespace ID required')
        if not boot_id:
            raise ValueError('Actual boot identity required')
        self.store, self.base, self.parent = store, base, parent_id
        self.prefix = 'acttime-mailbox-' + digest(dict(base=base, boot=boot_id))[:24]

    def generation(self, path):
        relative = PurePosixPath(path).relative_to(self.base)
        if '..' in relative.parts or not relative.parts:
            raise ValueError('Mailbox path escaped owned scope')
        return self.prefix + '-' + digest(relative.as_posix())[:24]

    def upload(self, source, path):
        require_bound_store(self.store, self.parent)
        source = Path(source)
        if not 0 < source.stat().st_size <= MAX_ENVELOPE:
            raise ValueError('Bounded small envelope required')
        if 'private' in PurePosixPath(path).parts:
            credential(source, file_sha(source), time.time() + 60)
        receipt = self.store.put(source, 'act_time', self.generation(path),
                                 file_sha(source), source.stat().st_size)
        if (receipt.get('parent_id') != self.parent
                or receipt.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
                or not receipt.get('file_id') or receipt.get('sha256') != file_sha(source)
                or receipt.get('bytes') != source.stat().st_size):
            raise ValueError('Mailbox write lacks actual bound provider receipt')
        return receipt

    def download(self, path, target):
        generation = self.generation(path)
        # Original Store names immutable files generation + '-' + content SHA.
        response = self.store.api.request('GET', API + 'files', params={
            'q': f"'{self.parent}' in parents and trashed = false and name contains '{generation}-'",
            'fields': 'nextPageToken,files(id,name,size,parents,appProperties)',
            'pageSize': 100, 'spaces': 'drive'})
        try:
            value = response.json()
        finally:
            response.close()
        rows = value.get('files', [])
        if value.get('nextPageToken'):
            raise ValueError('Truncated mailbox listing')
        if not rows:
            raise FileNotFoundError('Mailbox envelope not yet present')
        if len(rows) != 1:
            raise ValueError('Ambiguous mailbox generation; no guessed file ID')
        meta = rows[0]
        sha = meta.get('appProperties', {}).get('sha256', '')
        size = int(meta.get('size', -1))
        if (not re.fullmatch('[0-9a-f]{64}', sha) or meta.get('name') != generation + '-' + sha
                or self.parent not in meta.get('parents', [])
                or meta.get('appProperties', {}).get('doastra_line') != 'act_time'
                or not 0 < size <= MAX_ENVELOPE or not meta.get('id')):
            raise ValueError('Mailbox metadata identity differs')
        raw = io.BytesIO()
        if self.store.api.verify_bytes(meta['id'], sha, size, raw) != size:
            raise ValueError('Mailbox provider readback length differs')
        target = Path(target)
        if target.exists():
            if file_sha(target) != sha:
                raise ValueError('Existing immutable envelope differs')
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name('.' + target.name + '.mailbox-pending')
        with temporary.open('xb') as stream:
            stream.write(raw.getvalue()); stream.flush()
            import os
            os.fsync(stream.fileno())
        # One local writer. Atomic promotion prevents partially read credentials.
        temporary.replace(target)


class MailboxWorker(Worker):
    """Original five-message handshake; transport only changes.

    Sequence restarts are forbidden by original immutable REQUEST files. The
    same worker/model object continues inside the admitted boot.
    """
    def __init__(self, base, identity, auth, probe, *, mailbox, required_seconds, wait_seconds=180, request_notice=None):
        super().__init__(base, identity, auth, probe, required_seconds=required_seconds, wait_seconds=wait_seconds)
        self.mailbox = mailbox
        if (mailbox.parent != identity['namespace_parent_id']
                or mailbox.store.api.auth is not auth):
            raise ValueError('Worker must share mailbox Store auth and exact namespace')
        self.request_notice = request_notice or (lambda rid: print(json.dumps({'act_boundary_request_id': rid}), flush=True))

    def _remote(self, name):
        return remote(self.mailbox.base, name)

    def boundary(self, unit):
        # An expired old token cannot fetch its own replacement. Stop before
        # REQUEST and any science; host must never claim a refresh succeeded.
        try:
            credential(self.auth.path, file_sha(self.auth.path), time.time() + self.wait_seconds + 90)
        except ValueError:
            raise BoundaryPause('Old short grant cannot cover private exchange; no science') from None
        result = super().boundary(unit)
        rid = result['request_id']
        self.mailbox.upload(self.base / ('CONFIRMED_' + rid + '.json'), self._remote('CONFIRMED_' + rid + '.json'))
        return result

    def wait(self, path, rid):
        request_id(rid)
        name = Path(path).name
        if name == 'OFFER_' + rid + '.json':
            source = self.base / ('REQUEST_' + rid + '.json')
        elif name == 'CONFIRM_' + rid + '.json':
            source = self.base / ('ACTIVE_' + rid + '.json')
        else:
            raise ValueError('Unexpected handshake wait')
        self.mailbox.upload(source, self._remote(source.name))
        if name.startswith('OFFER_'):
            self.request_notice(rid)  # Safe locator only; no token, path or body.
        end = time.monotonic() + self.wait_seconds
        while time.monotonic() < end:
            if (self.base / 'STOP').exists():
                raise BoundaryPause('STOP at mailbox boundary')
            try:
                self.mailbox.download(self._remote(name), path)
            except FileNotFoundError:
                time.sleep(.5)
                continue
            value = read(path)
            verify_envelope(value, self.identity, rid)
            return value
        raise TimeoutError('ACT private mailbox exchange timeout; no science')

    def resolve_slot(self, path):
        relative = PurePosixPath(path).relative_to(self.mailbox.base)
        if len(relative.parts) != 2 or relative.parts[0] != 'private' or '..' in relative.parts:
            raise ValueError('Expected exact private immutable credential slot')
        local = self.base.joinpath(*relative.parts)
        self.mailbox.download(path, local)
        return local.resolve()


def serve_request(rid, *, mailbox, identity, private, guard_access, producer, protect_fn):
    """One host observation step; request ID comes from exact owned worker log.

    No unbounded watcher. Root can call again for the same request; original
    service retains intents and refuses ambiguous refresh/write replay.
    """
    request_id(rid)
    target = Path(private) / 'mailbox_requests' / (rid + '.json')
    mailbox.download(remote(mailbox.base, 'REQUEST_' + rid + '.json'), target)
    request = read(target)
    return service(request, identity=identity, base=mailbox.base, private=private,
                   guard_access=guard_access, contents=mailbox, drive=mailbox.store.api,
                   producer=producer, protect_fn=protect_fn)


class ExistingWindowsProducer:
    """Exact original S exporter ABI; callable only by the root host process."""
    def __init__(self, project_root, export_fn=None):
        self.root = Path(project_root).resolve()
        self.target = self.root / '.runtime/drive_transport_20261021/private/short/access-act_time.json'
        self.export_fn = export_fn

    def __call__(self, audit_path, minimum):
        if self.export_fn is None:
            source = self.root / 'scripts/colab_maintenance_20261021/storage/windows_access_export.py'
            if file_sha(source) != '6f97933fa209d0798a817c4810c8fe16a0717c23f7b3c801aea8164df99edfe8':
                raise ValueError('Existing host S exporter source differs')
            from scripts.colab_maintenance_20261021.storage.windows_access_export import export
        else:
            export = self.export_fn  # Offline tests only; live path is above.
        result = export(self.target, audit_path, minimum=minimum, cached_only=False)
        if result.get('status') != 'ACCESS_ONLY_EXPORTED_ACTUAL_PROVIDER_METADATA_PASS':
            raise RuntimeError('Existing S exporter did not produce usable short access; no retry')
        credential(self.target, file_sha(self.target), time.time() + minimum)
        return self.target
