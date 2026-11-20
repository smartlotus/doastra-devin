"""M1-only provider bridge. Importing it performs no login, network or native work."""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import os
import tarfile
import time

LINE = 'mainline'
TIER = 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def verify_short_lease(path, hard_deadline, now=None):
    """No token value is returned/logged; no local-master secret is accepted."""
    value = read(path)
    now = time.time() if now is None else now
    require(set(value) == {'access_token', 'expires_at_epoch', 'scopes'},
            'Only an access-only credential may reach the VM')
    expiry = value['expires_at_epoch']
    require(type(expiry) in (int, float) and math.isfinite(expiry)
            and now < hard_deadline and expiry >= hard_deadline + 120,
            'Short credential must cover the full finite lease plus120s')
    require(isinstance(value['access_token'], str) and value['access_token'],
            'Missing access credential')
    return {'expires_at_epoch': expiry, 'contains_refresh_token': False}


def load_transport(path, expected_sha):
    require(sha(path) == expected_sha, 'Frozen public transport source drift')
    spec = importlib.util.spec_from_file_location('m1_frozen_drive_transport', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Provider:
    def __init__(self, module, access, manifest, manifest_sha, private, hard_deadline):
        verify_short_lease(access, hard_deadline)
        require(sha(manifest) == manifest_sha, 'Namespace manifest hash drift')
        self.api = module.DriveAPI(module.ShortAuth(access))
        self.store = module.Store(self.api, private=private)
        self.binding = self.store.bind_namespace(read(manifest), LINE)
        self.parent_id = self.binding['parent_id']

    def put(self, path, generation, maximum):
        receipt = self.store.put(path, LINE, generation, sha(path), maximum)
        require(receipt['tier'] == TIER and receipt['line'] == LINE
                and receipt['parent_id'] == self.parent_id
                and receipt['sha256'] == sha(path)
                and receipt['bytes'] == Path(path).stat().st_size,
                'Provider did not confirm this exact mainline object')
        return receipt

    def get(self, reference, output):
        """Full provider bytes/SHA check, not path resolution or mounted caching."""
        output = Path(output)
        require(not output.exists(), 'Do not overwrite a restored input')
        with output.open('xb') as stream:
            count = self.api.verify_bytes(reference['file_id'], reference['sha256'],
                                          reference['bytes'], stream)
            stream.flush()
            os.fsync(stream.fileno())
        require(count == reference['bytes'] and sha(output) == reference['sha256'],
                'Provider input length/hash differs')
        return {'bytes': count, 'sha256': sha(output), 'tier': TIER}


def evidence_archive(root, output, maximum=4 * 1024 * 1024):
    """Closed JSON evidence only; never credentials, arrays, environments or logs."""
    root, output = Path(root), Path(output)
    candidates = ['CLOUD_EXIT.json', 'ENVIRONMENT_RESTORED.json', 'WORKER_DISPATCH.json',
                  'PROVIDER_PROBE_RECEIPT.json', 'SOURCE_RECEIPT.json', 'NATIVE_ATTEMPT.json',
                  'ACCESS_PUBLICATION.json',
                  'run/OPENED.json', 'run/RESULT.json', 'run/OWNER_EXIT.json',
                  'run/NATIVE_LEDGER.json']
    names = [name for name in candidates if (root / name).is_file()]
    require('CLOUD_EXIT.json' in names, 'Supervisor must close before evidence export')
    require(sum((root / name).stat().st_size for name in names) < maximum // 2,
            'Small evidence cap exceeded')
    with tarfile.open(output, 'x') as archive:
        for name in names:
            path = root / name
            require(not path.is_symlink(), 'Evidence symlink refused')
            archive.add(path, arcname=name, recursive=False)
    require(output.stat().st_size <= maximum, 'Evidence archive cap exceeded')
    return names
