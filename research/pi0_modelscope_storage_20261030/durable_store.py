"""Durable dataset provider for the ModelScope line: resumable put plus independent readback.

The frozen formal line refuses any checkpoint whose persistence tier is not
'PROVIDER_API_FULL_BYTE_SHA256_READBACK' (see research/pi0_min_train_20261021/storage.py:33-37),
and the only transport it ships is the Drive-era module whose namespace parent is a Drive
folder. That transport is unreachable from a ModelScope instance, so this revision supplies an
equivalent provider with the same guarantees for the one channel this line can actually use:
a dataset repository on the hub the notebook already authenticates against.

Guarantees this module is responsible for:

* bytes are streamed, so a multi-gigabyte checkpoint never has to fit in memory;
* an interrupted upload resumes by offset from a journal and never re-sends committed bytes;
* the readback is fetched from the provider, not re-read from the local file, and is compared
  by full-byte SHA-256 and length before any tier claim is made;
* a token is read from the environment at call time and is never written into a receipt,
  a journal or a log.

Nothing here contacts a real hub. The ModelScope endpoint wiring keeps
`endpoint_verified=False` until a live probe has been authorized and recorded, and the tests
drive an in-process loopback provider so the guarantees above are actually exercised.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.parse
import urllib.request

TIER = 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
CHUNK = 8 * 1024 * 1024


def sha256_of_stream(stream, block: int = CHUNK) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(block), b''):
        digest.update(chunk)
    return digest.hexdigest()


class ProviderError(RuntimeError):
    pass


class LocalDirectoryProvider:
    """Reference provider that speaks the same byte protocol as the hub transport.

    Used by the tests. It deliberately reads and writes through separate handles so that a
    'readback' cannot accidentally be satisfied by the object that was handed to put().
    """

    def __init__(self, root: Path, base_url: str = ''):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.base_url = base_url

    def put_range(self, name: str, offset: int, data: bytes) -> int:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('r+b' if path.exists() else 'wb') as stream:
            stream.seek(offset)
            stream.write(data)
        return path.stat().st_size

    def size(self, name: str) -> int:
        path = self.root / name
        return path.stat().st_size if path.is_file() else 0

    def get_stream(self, name: str):
        return (self.root / name).open('rb')


class ModelScopeHubProvider:
    """Hub dataset transport. Endpoint is unverified until a live authorized probe exists."""

    provider = 'modelscope_dataset'
    endpoint_verified = False

    def __init__(self, repo_id: str, token_env: str = 'MODELSCOPE_API_TOKEN', base_url: str = ''):
        if not repo_id or '/' not in repo_id:
            raise ValueError('A namespaced dataset repo_id is required')
        self.repo_id = repo_id
        self.token_env = token_env
        self.base_url = base_url.rstrip('/')

    def _request(self, path: str, data=None, method: str = 'GET') -> bytes:
        token = os.environ.get(self.token_env)
        if not token:
            raise ProviderError('No hub token in the environment; refusing to proceed or to store one')
        request = urllib.request.Request(self.base_url + urllib.parse.quote(path), data=data, method=method,
                                        headers={'Authorization': 'Bearer ' + token})
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()

    def put_range(self, name: str, offset: int, data: bytes) -> int:
        raise ProviderError('ModelScope upload endpoint is not verified; authorize a live probe first')

    def size(self, name: str) -> int:
        raise ProviderError('ModelScope metadata endpoint is not verified; authorize a live probe first')

    def get_stream(self, name: str):
        raise ProviderError('ModelScope download endpoint is not verified; authorize a live probe first')


class Store:
    """Resumable, independently verified commits keyed by content digest."""

    def __init__(self, provider, private: Path, line: str = 'pi0'):
        self.provider = provider
        self.private = Path(private).resolve()
        self.private.mkdir(parents=True, exist_ok=True)
        self.namespace = None
        self.line = line

    def bind_namespace(self, namespace: dict, expected_line: str) -> dict:
        if namespace.get('line') != expected_line:
            raise ValueError('Namespace belongs to another research line')
        if not namespace.get('parent_id'):
            raise ValueError('Namespace has no durable parent')
        self.namespace = dict(namespace)
        return dict(status='NAMESPACE_BOUND', line=expected_line, parent_id=namespace['parent_id'],
                    provider=getattr(self.provider, 'provider', 'reference'),
                    endpoint_verified=bool(getattr(self.provider, 'endpoint_verified', False)))

    def _journal(self, generation: str) -> Path:
        return self.private / (generation + '.journal.json')

    def _object(self, generation: str, digest: str) -> str:
        return self.line + '/' + generation[:16] + '/' + digest + '.bin'

    def put(self, path, line: str, generation: str, digest: str, size: int) -> dict:
        path = Path(path)
        if line != self.line:
            raise ValueError('Commit line differs from the bound namespace')
        if size <= 0 or len(digest) != 64:
            raise ValueError('Exact byte size and SHA-256 are required')
        actual_size = path.stat().st_size
        if actual_size != size:
            raise ValueError('Declared size differs from the object on disk')
        name = self._object(generation, digest)
        journal_path = self._journal(generation)
        journal = json.loads(journal_path.read_text(encoding='utf-8')) if journal_path.exists() else {}
        if journal and (journal.get('digest') != digest or journal.get('name') != name):
            raise ProviderError('Existing journal for this generation describes different bytes')

        offset = min(self.provider.size(name), size)
        journal.update(dict(generation=generation, name=name, digest=digest, size=size, offset=offset,
                            status='UPLOADING'))
        journal_path.write_text(json.dumps(journal, indent=2), encoding='utf-8')
        with path.open('rb') as source:
            source.seek(offset)
            while offset < size:
                block = source.read(min(CHUNK, size - offset))
                if not block:
                    raise ProviderError('Source ended early at offset ' + str(offset))
                offset = self.provider.put_range(name, offset, block)
                journal['offset'] = offset
                journal_path.write_text(json.dumps(journal, indent=2), encoding='utf-8')

        if self.provider.size(name) != size:
            raise ProviderError('Provider object length differs after upload')
        with self.provider.get_stream(name) as remote:  # readback comes from the provider, not from disk
            remote_digest = sha256_of_stream(remote)
        if remote_digest != digest:
            raise ProviderError('Independent provider readback mismatch')

        journal.update(dict(status='COMMITTED', offset=size))
        journal_path.write_text(json.dumps(journal, indent=2), encoding='utf-8')
        return dict(status='COMMITTED', tier=TIER, sha256=digest, bytes=size, generation=generation,
                    line=line, name=name, provider=getattr(self.provider, 'provider', 'reference'),
                    endpoint_verified=bool(getattr(self.provider, 'endpoint_verified', False)),
                    credentials_included=False)

    def verify(self, generation: str, digest: str) -> bool:
        journal = json.loads(self._journal(generation).read_text(encoding='utf-8'))
        if journal['digest'] != digest or journal['status'] != 'COMMITTED':
            raise ProviderError('Asking to verify an uncommitted or different generation')
        with self.provider.get_stream(journal['name']) as remote:
            return sha256_of_stream(remote) == digest
