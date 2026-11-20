"""Negative controls for the ModelScope-provider formal revision.

Every gate this file claims was made to fail first: an unprobed mount, a drifting staged store, a
corrupted provider object, a silent re-upload, and four shapes of a missing owner grant.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.pi0_modelscope_formal_20261030 import admission_r2, storage_r2
from research.pi0_modelscope_storage_20261030.durable_store import (CHUNK, LocalDirectoryProvider,
                                                                   ProviderError, TIER)

STORE_SOURCE = ROOT / 'research/pi0_modelscope_storage_20261030/durable_store.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ProbedProvider(LocalDirectoryProvider):
    """A verified endpoint that counts what it is asked to do."""

    provider = 'modelscope_nas'
    endpoint_verified = True

    def __init__(self, root):
        super().__init__(root)
        self.puts = 0
        self.readbacks = 0

    def put_range(self, name, offset, data):
        self.puts += 1
        return super().put_range(name, offset, data)

    def get_stream(self, name):
        self.readbacks += 1
        return super().get_stream(name)


class CorruptingProvider(ProbedProvider):
    def get_stream(self, name):
        real = super().get_stream(name)
        real.close()
        return io.BytesIO(b'\x00' * self.size(name))


def stage(tmp, **override):
    """Write a real package directory with a staged store and a separate NAS object root."""
    root = Path(tmp) / 'package'
    root.mkdir()
    objects = Path(tmp) / 'nas'
    objects.mkdir()
    shutil.copyfile(STORE_SOURCE, root / 'durable_store.py')
    namespace = dict(line='pi0', parent_id=str(objects))
    (root / 'NAMESPACE.json').write_text(json.dumps(namespace), encoding='utf-8')
    binding = dict(provider='modelscope_nas', tier=TIER, namespace_sha256=sha(root / 'NAMESPACE.json'),
                   store_sha256=sha(root / 'durable_store.py'), object_root=str(objects),
                   receipt_root=str(Path(tmp) / 'receipts'), minimum_free_bytes=1,
                   hub_upload_of_weights_or_code=False, session_expires_at_epoch=time.time() + 3600)
    binding.update(override)
    (root / 'MODELSCOPE_STORAGE.json').write_text(json.dumps(binding), encoding='utf-8')
    return root, ProbedProvider(objects)


class StorageTests(unittest.TestCase):
    def test_commit_proves_bytes_back_from_the_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, provider = stage(tmp)
            payload = root / 'run' / 'step1.pt'
            payload.parent.mkdir()
            payload.write_bytes(b'pi0 full state bytes' * 4096)
            storage = storage_r2.ModelScopeStorage(root, provider=provider)
            receipt = storage.commit(payload, 'full_training_state')
            self.assertEqual(receipt['tier'], TIER)
            self.assertEqual(receipt['sha256'], sha(payload))
            self.assertEqual(receipt['bytes'], payload.stat().st_size)
            self.assertTrue(provider.readbacks, 'no independent provider readback happened')
            self.assertEqual(receipt['line'], 'pi0')
            self.assertTrue(receipt['file_id'] and receipt['parent_id'],
                            'Proofs.publish requires a named object and a durable parent')
            self.assertTrue((Path(json.loads((root / 'MODELSCOPE_STORAGE.json').read_text())['receipt_root']) /
                             ('pi0-min-' + sha(payload) + '.json')).is_file())

    def test_recommit_of_same_generation_never_reuploads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, provider = stage(tmp)
            payload = root / 'a.pt'
            payload.write_bytes(b'bytes' * 100)
            storage = storage_r2.ModelScopeStorage(root, provider=provider)
            first = storage.commit(payload, 'full_training_state')
            calls = provider.puts
            second = storage.commit(payload, 'full_training_state')
            self.assertEqual(first['sha256'], second['sha256'])
            self.assertEqual(provider.puts, calls, 'the same generation was uploaded twice')

    def test_corrupted_provider_object_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = stage(tmp)
            payload = root / 'a.pt'
            payload.write_bytes(b'bytes' * 100)
            storage = storage_r2.ModelScopeStorage(root, provider=CorruptingProvider(root / 'nas2'))
            with self.assertRaises(ProviderError):
                storage.commit(payload, 'full_training_state')

    def test_unverified_endpoint_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = stage(tmp)
            with self.assertRaises(ValueError):
                storage_r2.ModelScopeStorage(root, provider=LocalDirectoryProvider(root / 'other'))

    def test_staged_store_drift_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, provider = stage(tmp)
            (root / 'durable_store.py').write_bytes(b'# rewritten\n')
            with self.assertRaises(ValueError):
                storage_r2.ModelScopeStorage(root, provider=provider)

    def test_namespace_without_a_durable_parent_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, provider = stage(tmp)
            (root / 'NAMESPACE.json').write_text(json.dumps(dict(line='pi0', parent_id='')), encoding='utf-8')
            with self.assertRaises(ValueError):
                storage_r2.ModelScopeStorage(root, provider=provider)

    def test_private_paths_are_never_committed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, provider = stage(tmp)
            hidden = root / '.private' / 'secret.pt'
            hidden.parent.mkdir()
            hidden.write_bytes(b'nope')
            storage = storage_r2.ModelScopeStorage(root, provider=provider)
            with self.assertRaises(ValueError):
                storage.commit(hidden, 'full_training_state')

    def test_mount_below_the_reserve_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = stage(tmp, minimum_free_bytes=2 ** 62)
            with self.assertRaises(OSError):
                storage_r2.ModelScopeStorage(root)

    def test_probe_round_trips_the_canary(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = storage_r2.NasProvider(Path(tmp) / 'nas')
            self.assertFalse(provider.endpoint_verified)
            record = provider.probe()
            self.assertEqual(record['status'], 'NAS_MOUNT_PROBED')
            self.assertEqual(record['canary_sha256'], hashlib.sha256(storage_r2.CANARY).hexdigest())
            self.assertTrue(provider.endpoint_verified)

    def test_staged_package_builds_a_working_storage(self):
        """The instance-side staging step, end to end, minus the parts that need the repo package."""
        from research.pi0_modelscope_formal_20261030 import build_formal_r2
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / 'package'
            package.mkdir()
            objects = Path(tmp) / 'nas'
            storage, observation = build_formal_r2.stage_package(
                package, ROOT, objects, 'dsw-test', time.time() + 3600, 1)
            self.assertTrue((package / 'durable_store.py').is_file())
            self.assertEqual(storage['namespace_sha256'], sha(package / 'NAMESPACE.json'))
            self.assertEqual(observation['object_root'], storage['object_root'])
            built = storage_r2.ModelScopeStorage(package)  # no injected provider: the real path
            payload = package / 'run.pt'
            payload.write_bytes(b'formal state' * 512)
            receipt = built.commit(payload, 'full_training_state')
            self.assertEqual(receipt['tier'], TIER)
            self.assertTrue(built.verify(receipt['generation'], receipt['sha256']))

    def test_a_grant_without_an_object_root_is_refused(self):
        from research.pi0_modelscope_formal_20261030 import build_formal_r2
        with self.assertRaises(ValueError):
            build_formal_r2.grant_nas_root(dict(durable_provider='modelscope_nas'))


GRANT_FIELDS = dict(cloud_execution_authorized=True, contract_sha256='c' * 64, durable_provider='modelscope_nas',
                    hub_upload_of_weights_or_code=False, scope='formal 250 updates and 24 episodes')


def grant_record(tmp, **override):
    fields = dict(GRANT_FIELDS)
    fields.update(override)
    path = Path(tmp) / 'GRANT.json'
    path.write_text(json.dumps(fields), encoding='utf-8')
    return dict(path=str(path), sha256=sha(path))


class GrantTests(unittest.TestCase):
    def test_grant_is_accepted_and_returned(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = grant_record(tmp)
            self.assertTrue(admission_r2.execution_grant({'execution_grant': record}, 'c' * 64)
                            ['cloud_execution_authorized'])

    def test_absent_authorization_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = grant_record(tmp, cloud_execution_authorized=False)
            with self.assertRaises(PermissionError):
                admission_r2.execution_grant({'execution_grant': record}, 'c' * 64)

    def test_grant_for_another_contract_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = grant_record(tmp)
            with self.assertRaises(ValueError):
                admission_r2.execution_grant({'execution_grant': record}, 'f' * 64)

    def test_grant_that_allows_hub_upload_of_weights_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = grant_record(tmp, hub_upload_of_weights_or_code=True)
            with self.assertRaises(ValueError):
                admission_r2.execution_grant({'execution_grant': record}, 'c' * 64)

    def test_tampered_grant_bytes_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = grant_record(tmp)
            Path(record['path']).write_text(json.dumps(dict(GRANT_FIELDS, hub_upload_of_weights_or_code=True)),
                                            encoding='utf-8')
            with self.assertRaises(ValueError):
                admission_r2.execution_grant({'execution_grant': record}, 'c' * 64)

    def test_the_drive_era_assets_are_not_admitted(self):
        self.assertNotIn('drive_transport.py', admission_r2.PROVIDER_ASSETS)
        self.assertNotIn('PUBLIC_STORAGE.json', admission_r2.PROVIDER_ASSETS)
        self.assertEqual(admission_r2.PROVIDER_ASSETS, {'MODELSCOPE_STORAGE.json', 'NAMESPACE.json', 'durable_store.py'})


class BoundaryTests(unittest.TestCase):
    def test_deadline_follows_the_shorter_of_session_and_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = stage(tmp, session_expires_at_epoch=time.time() + 1000)
            now = time.time()
            binding = dict(session_start_epoch=now - 3000, deadline_epoch=now + 3000, closeout_reserve_seconds=1200)
            boundary = admission_r2.SessionBoundary(root, binding)
            self.assertAlmostEqual(boundary.deadline(), now - 200, places=0)

    def test_a_window_without_the_reserve_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = stage(tmp)
            now = time.time()
            with self.assertRaises(ValueError):
                admission_r2.SessionBoundary(root, dict(session_start_epoch=now - 100, deadline_epoch=now + 100,
                                                        closeout_reserve_seconds=1200))


if __name__ == '__main__':
    unittest.main(verbosity=2)
