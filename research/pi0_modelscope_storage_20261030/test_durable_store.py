"""CPU-only tests for the durable provider. Loopback objects only: no hub, no credential, no account.

The point of these tests is the readback claim. A commit must be verified by fetching the
object back from the provider, and a provider that lies about the bytes must be refused
rather than trusted, because the formal line's only durability signal is that tier string.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import durable_store as ds


def digest_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FlakyProvider(ds.LocalDirectoryProvider):
    """Accepts a bounded number of bytes, then fails, to exercise resume by offset."""

    def __init__(self, root, allowance):
        super().__init__(root)
        self.allowance = allowance
        self.received = 0

    def put_range(self, name, offset, data):
        if self.received + len(data) > self.allowance:
            raise OSError('simulated transport failure')
        self.received += len(data)
        return super().put_range(name, offset, data)


class CountingProvider(ds.LocalDirectoryProvider):
    """Records how many bytes a session actually pushes, to prove resume is partial."""

    def __init__(self, root):
        super().__init__(root)
        self.received = 0

    def put_range(self, name, offset, data):
        self.received += len(data)
        return super().put_range(name, offset, data)


class LyingProvider(ds.LocalDirectoryProvider):
    """Serves bytes that are not what was stored."""

    def get_stream(self, name):
        path = self.root / ('corrupted-' + Path(name).name)
        path.parent.mkdir(parents=True, exist_ok=True)
        original = (self.root / name).read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
        return path.open('rb')


class Base(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.payload = bytes(range(256)) * 40000  # ~10 MB, several chunks
        self.object = self.root / 'step125.pt'
        self.object.write_bytes(self.payload)
        self.digest = digest_of(self.payload)

    def tearDown(self):
        self.temporary.cleanup()

    def store(self, provider=None):
        store = ds.Store(provider or ds.LocalDirectoryProvider(self.root / 'provider'), self.root / 'private')
        store.bind_namespace({'line': 'pi0', 'parent_id': 'folder-1'}, 'pi0')
        return store

    def commit(self, store=None):
        return (store or self.store()).put(self.object, 'pi0', 'gen-' + self.digest[:16], self.digest, len(self.payload))


class NamespaceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_another_line_is_refused(self):
        store = ds.Store(ds.LocalDirectoryProvider(self.root / 'provider'), self.root / 'private')
        with self.assertRaises(ValueError):
            store.bind_namespace({'line': 'act', 'parent_id': 'x'}, 'pi0')

    def test_a_namespace_without_a_durable_parent_is_refused(self):
        store = ds.Store(ds.LocalDirectoryProvider(self.root / 'provider'), self.root / 'private')
        with self.assertRaises(ValueError):
            store.bind_namespace({'line': 'pi0'}, 'pi0')


class CommitTests(Base):
    def test_receipt_claims_the_required_tier_after_provider_readback(self):
        result = self.commit()
        self.assertEqual(result['tier'], ds.TIER)
        self.assertEqual(result['sha256'], self.digest)
        self.assertEqual(result['bytes'], len(self.payload))
        self.assertEqual(result['credentials_included'], False)
        stored = Path(result['name'])
        self.assertTrue((self.root / 'provider' / stored).is_file(), 'provider object must exist')
        self.assertEqual(digest_of((self.root / 'provider' / stored).read_bytes()), self.digest)

    def test_a_provider_that_returns_different_bytes_is_refused(self):
        with self.assertRaises(ds.ProviderError):
            self.commit(self.store(LyingProvider(self.root / 'provider')))

    def test_resume_after_failure_does_not_resend_committed_bytes(self):
        provider = FlakyProvider(self.root / 'provider', allowance=ds.CHUNK)
        store = self.store(provider)
        generation = 'gen-' + self.digest[:16]
        with self.assertRaises(OSError):
            store.put(self.object, 'pi0', generation, self.digest, len(self.payload))
        self.assertEqual(provider.received, ds.CHUNK)
        journal = json.loads((self.root / 'private' / (generation + '.journal.json')).read_text(encoding='utf-8'))
        self.assertEqual(journal['offset'], ds.CHUNK)
        self.assertEqual(journal['status'], 'UPLOADING')
        self.assertLess(ds.CHUNK, len(self.payload), 'payload must span more than one chunk')

        # A healthy provider over the same stored object must continue from the recorded offset.
        resumed = CountingProvider(self.root / 'provider')
        store.provider = resumed
        result = store.put(self.object, 'pi0', generation, self.digest, len(self.payload))
        self.assertEqual(result['tier'], ds.TIER)
        self.assertEqual(resumed.received, len(self.payload) - ds.CHUNK,
                         'the resumed session must send only the missing tail')
        self.assertEqual(digest_of((self.root / 'provider' / result['name']).read_bytes()), self.digest)

    def test_a_journal_describing_different_bytes_is_refused(self):
        store = self.store()
        generation = 'gen-' + self.digest[:16]
        store.put(self.object, 'pi0', generation, self.digest, len(self.payload))
        other = self.root / 'other.pt'
        other.write_bytes(b'totally different content')
        with self.assertRaises(ds.ProviderError):
            store.put(other, 'pi0', generation, digest_of(other.read_bytes()), other.stat().st_size)

    def test_declared_size_and_digest_are_validated_before_any_transport_call(self):
        store = self.store()
        with self.assertRaises(ValueError):
            store.put(self.object, 'pi0', 'g', self.digest, len(self.payload) + 1)
        with self.assertRaises(ValueError):
            store.put(self.object, 'pi0', 'g', 'short', len(self.payload))
        with self.assertRaises(ValueError):
            store.put(self.object, 'act', 'g', self.digest, len(self.payload))

    def test_verify_round_trips_and_rejects_a_different_digest(self):
        store = self.store()
        generation = 'gen-' + self.digest[:16]
        store.put(self.object, 'pi0', generation, self.digest, len(self.payload))
        self.assertTrue(store.verify(generation, self.digest))
        with self.assertRaises(ds.ProviderError):
            store.verify(generation, 'a' * 64)


class HubProviderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_hub_transport_refuses_until_its_endpoint_is_verified(self):
        provider = ds.ModelScopeHubProvider('someone/pi0-artifacts', base_url='https://example.invalid')
        self.assertFalse(provider.endpoint_verified)
        for call in (lambda: provider.size('x'), lambda: provider.get_stream('x'),
                     lambda: provider.put_range('x', 0, b'y')):
            with self.assertRaises(ds.ProviderError):
                call()

    def test_missing_token_is_reported_without_being_stored_anywhere(self):
        import os
        os.environ.pop('MODELSCOPE_TEST_TOKEN', None)
        provider = ds.ModelScopeHubProvider('someone/pi0-artifacts', token_env='MODELSCOPE_TEST_TOKEN')
        with self.assertRaises(ds.ProviderError):
            provider._request('/anything')
        self.assertEqual(list(self.root.iterdir()), [])

    def test_a_bad_repo_identity_is_refused(self):
        with self.assertRaises(ValueError):
            ds.ModelScopeHubProvider('no-namespace-here')


class StorageContractTests(Base):
    def test_commit_shape_matches_what_the_frozen_storage_consumer_requires(self):
        # research/pi0_min_train_20261021/storage.py:33-37 inspects exactly these three keys.
        result = self.commit()
        for key in ('sha256', 'bytes', 'tier'):
            self.assertIn(key, result)


if __name__ == '__main__':
    unittest.main()
