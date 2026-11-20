"""Immutable B1 result publications through an existing owner Store.

No allocation, namespace creation, authentication or retry. A caller must retain
this journal AND the original Store journal when reconciling a lost operation.
"""
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import re
import time

from ..job_prepare004.entry_block import immutable, read, sha
from ..kaggle_t1_transport001.store_backend import API, LINE, PARENT

TIER = 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'


class HashSink:
    def __init__(self):
        self.digest, self.count = hashlib.sha256(), 0

    def write(self, raw):
        self.digest.update(raw)
        self.count += len(raw)
        return len(raw)


class Publisher:
    """One job, one writer, an explicitly supplied bounded operation context.

    ``operation(closeout=bool)`` must cover credential preparation, PUT and GET
    within the outer job deadline. Use from_boundary for the qualified runtime.
    """
    def __init__(self, store, job_id, directory, deadline, operation):
        if not re.fullmatch('[0-9a-f]{64}', job_id):
            raise ValueError('Exact frozen job digest required')
        if not callable(operation) or not math.isfinite(deadline) or deadline <= time.time():
            raise ValueError('Finite future job deadline and bounded operation required')
        self.store, self.job_id, self.deadline, self.operation = store, job_id, deadline, operation
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix = 'b1eval_' + job_id
        self.private = Path(store.private)
        # Store.namespace() can create a folder: never permit that here.
        mapping = read(self.private / 'namespaces.json').get(LINE, {})
        if mapping.get('id') != PARENT or mapping.get('status') != 'READY':
            raise ValueError('Existing qualified B1 namespace mapping required')
        if not callable(getattr(store.api, 'verify_bytes', None)):
            raise ValueError('Actual full-byte API readback required')
        self.assert_closed()

    @classmethod
    def from_boundary(cls, boundary, job_id, directory, deadline):
        """Use existing T1 state, closeout reserve and Linux signal IO bound."""
        from research.b1_formal30_20261024.runtime import restore_exchange
        from research.pusht_formal_act_20261024.portable_unit.access_boundary import complete_unit
        from io_common import bounded

        @contextmanager
        def operation(*, closeout=False):
            with bounded(max(.001, deadline - time.time())):
                restore_exchange(boundary.controlled)
                with complete_unit(boundary, closeout=closeout):
                    yield

        objects = boundary.controlled.objects
        if getattr(objects, 'pending', False) or getattr(boundary, 'pending_output', False):
            raise RuntimeError('Original B1 publication is unresolved')
        if objects.parent != PARENT:
            raise ValueError('Qualified B1 namespace differs')
        return cls(objects.store, job_id, directory, deadline, operation)

    def assert_closed(self):
        for intent in self.directory.glob('*.INTENT.json'):
            terminal = intent.with_name(intent.name.replace('.INTENT.', '.VERIFIED.'))
            if not terminal.is_file():
                raise RuntimeError('UNCERTAIN_PUBLICATION_RECONCILE_NO_REPLAY: ' + intent.name)
            opened, closed = read(intent), read(terminal)
            if (any(closed.get(k) != opened[k] for k in ('generation', 'bytes', 'sha256', 'parent_id', 'line'))
                    or closed.get('provider_persisted') is not True or closed.get('tier') != TIER
                    or not closed.get('independent_full_byte_sha256_readback')):
                raise ValueError('Original publication terminal differs')
        for journal in (self.private / 'uploads').glob(LINE + '-' + self.prefix + '*.json'):
            if read(journal).get('status') != 'COMMITTED':
                raise RuntimeError('Original Store journal unresolved; no automatic PUT replay')

    def assert_new_job(self):
        """Cold VM defense: local absence cannot authorize duplicate job writes."""
        self.assert_closed()
        if list(self.directory.glob('*.INTENT.json')):
            raise RuntimeError('Existing job publication journal; no replay')
        with self.operation(closeout=False):
            response = self.store.api.request('GET', API, params={
                'q': "'" + PARENT + "' in parents and trashed = false and name contains '" + self.prefix + "'",
                'fields': 'files(id,name),nextPageToken,incompleteSearch', 'pageSize': 1000,
                'spaces': 'drive'})
            try:
                page = response.json()
            finally:
                response.close()
        if (not isinstance(page, dict) or not isinstance(page.get('files'), list)
                or page.get('nextPageToken') or page.get('incompleteSearch')):
            raise ValueError('Complete provider generation search required')
        if page['files']:
            raise RuntimeError('Existing provider job objects; reconcile without replay')

    def publish(self, path, label, cap, *, closeout=False):
        self.assert_closed()
        if time.time() >= self.deadline:
            raise TimeoutError('Job publication deadline')
        if not re.fullmatch('[A-Za-z0-9_-]{1,80}', label):
            raise ValueError('Bounded exact publication label required')
        generation = self.prefix + '_' + label
        if len(generation) > 160:
            raise ValueError('Store generation bound')
        path = Path(path)
        size, digest = path.stat().st_size, sha(path)
        if type(cap) is not int or not 0 < size <= cap or path.is_symlink():
            raise ValueError('Regular source within frozen publication cap required')
        intent = self.directory / (generation + '.INTENT.json')
        immutable(intent, dict(generation=generation, bytes=size, sha256=digest,
                               parent_id=PARENT, line=LINE, no_replay=True))
        with self.operation(closeout=closeout):
            proof = self.store.put(path, LINE, generation, digest, cap)
            expected = dict(parent_id=PARENT, line=LINE, generation=generation,
                            bytes=size, sha256=digest, tier=TIER)
            if (not isinstance(proof, dict) or any(proof.get(k) != v for k, v in expected.items())
                    or not re.fullmatch('[A-Za-z0-9_-]{1,160}', str(proof.get('file_id', '')))
                    or proof.get('provider_persisted') is False
                    or proof.get('tier_actual', TIER) != TIER
                    or proof.get('provider') == 'LOCAL_FILESYSTEM'):
                raise ValueError('Actual provider Store receipt required; local receipt rejected')
            # Independently consume every provider byte. No RAM or disk copy of
            # large archives is needed, and a tier string alone cannot pass.
            sink = HashSink()
            count = self.store.api.verify_bytes(proof['file_id'], digest, size, sink)
            if (count != size or sink.count != size or sink.digest.hexdigest() != digest
                    or (path.stat().st_size, sha(path)) != (size, digest)):
                raise ValueError('Full provider readback or stable source differs')
        verified = dict(proof, provider_persisted=True, provider='GOOGLE_DRIVE_API',
                        independent_full_byte_sha256_readback=True)
        immutable(intent.with_name(generation + '.VERIFIED.json'), verified)
        return verified
