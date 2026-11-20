"""Durable provider for the formal line: the pinned commit contract over the instance NAS mount.

research/pi0_min_train_20261021/storage.py is the provider the frozen formal line admits, and what
its commit() guarantees are actually load-bearing for are the checkpoint tier assertions in
research/pi0_min_train_20261021/science_train_v1/state.py:81-97 - one generation per content
digest, a receipt whose tier, SHA-256 and byte length all agree, and a readback that comes back
from the provider rather than from the file that was handed to it.  That class binds a Google Drive
transport whose endpoints are unreachable from a ModelScope instance ([Errno 101] Network is
unreachable, measured 2026-10-30), so this revision keeps every guarantee and replaces only the
transport: the object store becomes the instance's own persistent NAS mount, which already holds
the 14GB Base weights and the common96 tar and survived a whole instance replacement on
2026-10-29.

Nothing is published and no byte leaves the user's own cloud workspace, so the owner's standing
fence (the private dataset holds the exact common96 tar only; never weights, code or other data)
is not exercised by this provider.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import time

from research.pi0_modelscope_storage_20261030.durable_store import (CHUNK, LocalDirectoryProvider,
                                                                   Store, TIER, sha256_of_stream)

DURABLE_STORE_SHA256 = '7fea27578b5130cec9015307589b172f110d867741f6b13aed290700b592e29e'
CANARY = bytes(range(256)) * 4096  # 1MiB of fixed bytes, so a mount that mangles them is caught.


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.pending')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temp.replace(path)
    return path


class NasProvider(LocalDirectoryProvider):
    """The DSW NAS mount, speaking the same byte protocol as the Drive-era transport."""

    provider = 'modelscope_nas'
    endpoint_verified = False  # Only a successful probe() may set this.

    def probe(self, line='pi0'):
        name = line + '/probe-' + format(time.time_ns(), '020x') + '.bin'
        self.put_range(name, 0, CANARY)
        if self.size(name) != len(CANARY):
            raise OSError('The mount accepted a short canary object')
        with self.get_stream(name) as stream:  # a separate handle, not the buffer we wrote
            digest = sha256_of_stream(stream)
        expected = hashlib.sha256(CANARY).hexdigest()
        if digest != expected:
            raise OSError('The mount read the canary back with different bytes')
        root = self.root
        self.endpoint_verified = True
        return dict(status='NAS_MOUNT_PROBED', provider=self.provider, endpoint_verified=True,
                    object_root=str(root), canary_bytes=len(CANARY), canary_sha256=digest,
                    free_bytes=shutil.disk_usage(root if root.exists() else root.parent).free,
                    credentials_included=False, probed_epoch=time.time())


class ModelScopeStorage:
    """Commit exact bytes once per generation, then prove them back from the mount."""

    def __init__(self, root, provider=None):
        self.root = Path(root).resolve()
        binding = read(self.root / 'MODELSCOPE_STORAGE.json')
        if binding['provider'] != 'modelscope_nas' or binding['tier'] != TIER:
            raise ValueError('A ModelScope NAS provider declaration at the full-byte tier is required')
        if binding['namespace_sha256'] != sha(self.root / 'NAMESPACE.json'):
            raise ValueError('Frozen namespace bytes mismatch')
        if binding['store_sha256'] != DURABLE_STORE_SHA256:
            raise ValueError('Durable store revision differs from the pinned bytes')
        if sha(self.root / 'durable_store.py') != DURABLE_STORE_SHA256:
            raise ValueError('Staged durable store bytes differ from the pinned revision')
        if binding.get('hub_upload_of_weights_or_code') is not False:
            raise ValueError('This provider must declare that it publishes no weights or code')
        namespace = read(self.root / 'NAMESPACE.json')
        if namespace.get('line') != 'pi0' or not namespace.get('parent_id'):
            raise ValueError('A real pi0 namespace with a durable parent is required')
        self.provider = NasProvider(namespace['parent_id']) if provider is None else provider
        self.observation = None if provider is not None else self.provider.probe()
        if getattr(self.provider, 'endpoint_verified', False) is not True:
            raise ValueError('The provider endpoint was never verified by a real round-trip')
        if self.observation is not None and self.observation['free_bytes'] < binding['minimum_free_bytes']:
            raise OSError('The mount cannot hold the declared checkpoint reserve')
        self.store = Store(self.provider, private=self.root / '.private' / 'transport')
        self.store.bind_namespace(namespace, 'pi0')
        self.receipts = self.root / 'provider_receipts'
        self.durable_receipts = Path(binding['receipt_root'])

    def commit(self, path, role):
        path = Path(path).resolve()
        relative = path.relative_to(self.root)
        if any(p.startswith('.') for p in relative.parts):
            raise ValueError('Private files cannot be uploaded')
        digest = sha(path)
        generation = 'pi0-min-' + digest
        receipt_path = self.receipts / (generation + '.json')
        if receipt_path.exists():
            receipt = read(receipt_path)
            if receipt['sha256'] != digest or receipt['bytes'] != path.stat().st_size:
                raise ValueError('Existing persistence receipt differs')
            return receipt
        result = self.store.put(path, 'pi0', generation, digest, path.stat().st_size)
        if (result['sha256'] != digest or result['bytes'] != path.stat().st_size or result['tier'] != TIER
                or result['endpoint_verified'] is not True or result['credentials_included'] is not False):
            raise ValueError('Independent provider readback failed')
        receipt = {**result, 'role': role, 'observed_epoch': time.time(),
                   'file_id': result['name'], 'parent_id': self.store.namespace['parent_id']}
        # Proofs.publish (research/pi0_min_train_20261021/science_phase_v1/proofs.py:51-52) demands
        # line/file_id/parent_id on a real receipt; here they name the mount's object key and its
        # durable parent, both read back from the provider above rather than asserted.
        write_json(receipt_path, receipt)
        write_json(self.durable_receipts / (generation + '.json'), receipt)
        return receipt

    def verify(self, generation, digest):
        """Re-read committed bytes from the mount; the run directory is not consulted."""
        return self.store.verify(generation, digest)
