"""MX namespace binding of ACT-TIME005's verified immutable Drive mailbox ABI.

No auth/export on import. Caller supplies the original MX-bound Store, owns the
finite lifecycle and preserves its private journals. No new probe or service.
"""
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import time
from research.act_time_20261021.formal_contract import digest, file_sha, read
from research.act_time_mix_20261021.formal_v1.access_exchange import credential

PARENT = '1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI'
API = 'https://www.googleapis.com/drive/v3/'


class MXDriveContents:
    def __init__(self, store, base, boot_id):
        p = PurePosixPath(base)
        if not p.is_absolute() or '..' in p.parts or '\\' in base or p.as_posix() != base or not boot_id:
            raise ValueError('Exact logical root and owned boot required')
        self.store, self.base, self.parent = store, base, PARENT
        self.prefix = 'mx-mailbox-' + digest(dict(base=base, boot=boot_id))[:24]

    def generation(self, path):
        relative = PurePosixPath(path).relative_to(self.base)
        if '..' in relative.parts or not relative.parts or '\\' in path:
            raise ValueError('Mailbox scope escaped')
        return self.prefix + '-' + digest(relative.as_posix())[:24]

    def require_store(self):
        record = read(Path(self.store.private) / 'namespaces.json').get('mx01', {})
        if record.get('status') != 'READY' or record.get('id') != PARENT:
            raise ValueError('Original MX namespace must already be bound')
        if self.store.namespace('mx01') != PARENT:
            raise ValueError('Actual MX namespace differs')

    def upload(self, source, path):
        generation = self.generation(path); self.require_store()
        source = Path(source); raw = source.read_bytes()
        if not 0 < len(raw) <= 65536: raise ValueError('Small envelope required')
        value = json.loads(raw)
        if 'private' in PurePosixPath(path).parts:
            credential(raw, file_sha(source), len(raw), 120, time.time())
        elif any(k in value for k in ('access_token', 'refresh_token', 'client_secret')):
            raise ValueError('Credentials require private slot')
        receipt = self.store.put(source, 'mx01', generation, file_sha(source), len(raw))
        if (receipt.get('parent_id') != PARENT or not receipt.get('file_id')
                or receipt.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
                or receipt.get('sha256') != file_sha(source) or receipt.get('bytes') != len(raw)):
            raise ValueError('Actual MX provider receipt required')
        return receipt

    def download(self, path, target):
        generation = self.generation(path); self.require_store()
        response = self.store.api.request('GET', API+'files', params={
            'q': f"'{PARENT}' in parents and trashed = false and name contains '{generation}-'",
            'fields': 'nextPageToken,files(id,name,size,parents,appProperties)', 'pageSize': 100, 'spaces': 'drive'})
        try: value = response.json()
        finally: response.close()
        rows = value.get('files', [])
        if value.get('nextPageToken'): raise ValueError('Truncated mailbox listing')
        if not rows: raise FileNotFoundError('Mailbox envelope not yet present')
        if len(rows) != 1: raise ValueError('Ambiguous immutable generation')
        meta = rows[0]; checksum = meta.get('appProperties', {}).get('sha256', ''); size = int(meta.get('size', -1))
        if (not re.fullmatch('[0-9a-f]{64}', checksum) or meta.get('name') != generation+'-'+checksum
                or PARENT not in meta.get('parents', []) or meta.get('appProperties', {}).get('doastra_line') != 'mx01'
                or not 0 < size <= 65536 or not meta.get('id')):
            raise ValueError('MX mailbox metadata differs')
        raw = io.BytesIO()
        if self.store.api.verify_bytes(meta['id'], checksum, size, raw) != size:
            raise ValueError('Full provider readback required')
        target = Path(target)
        if target.exists():
            if file_sha(target) != checksum: raise ValueError('Immutable local envelope changed')
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name('.'+target.name+'.mailbox-pending')
        with temporary.open('xb') as output:
            output.write(raw.getvalue()); output.flush(); os.fsync(output.fileno())
        temporary.replace(target)
