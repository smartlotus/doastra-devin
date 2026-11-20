"""CPU-only tests for the provider staging revision. No network, no credential, no upload.

Written so a weakened identity check makes them fail: staged bytes must equal the pinned
digests, an unverifiable copy must be refused rather than accepted, and the binder must
never claim a live provider probe or an upload authorization it does not have.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import bind_storage_r2 as binder

REPOSITORY = Path(__file__).resolve().parents[2]


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def real_transport() -> Path:
    return binder.find(REPOSITORY, binder.RELATIVE_TRANSPORT, binder.TRANSPORT_SHA256)


def real_namespace() -> Path:
    return binder.find(REPOSITORY, binder.RELATIVE_NAMESPACE, binder.NAMESPACE_SHA256)


class DiscoveryTests(unittest.TestCase):
    def test_pinned_inputs_exist_on_this_checkout(self):
        self.assertEqual(digest(real_transport()), binder.TRANSPORT_SHA256)
        self.assertEqual(digest(real_namespace()), binder.NAMESPACE_SHA256)

    def test_a_copy_with_the_right_name_and_wrong_bytes_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository = Path(temporary)
            destination = repository / 'webhelp/old/x' / binder.RELATIVE_TRANSPORT
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b'not the published transport')
            with self.assertRaises(FileNotFoundError):
                binder.find(repository, binder.RELATIVE_TRANSPORT, binder.TRANSPORT_SHA256)

    def test_the_stale_original_location_is_reported_not_silently_repaired(self):
        original = REPOSITORY / 'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020' \
            / '05_colab_deployment/drive_transport_20261021/qualification/model_namespaces_v2/namespace-pi0.json'
        self.assertFalse(original.exists(),
                         'the hardcoded path works again; this revision may be redundant')


class StagingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.repository = Path(self.temporary.name) / 'repo'
        for relative, source in ((binder.RELATIVE_TRANSPORT, real_transport()),
                                 (binder.RELATIVE_NAMESPACE, real_namespace())):
            target = self.repository / 'webhelp/old/archive' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    def tearDown(self):
        self.temporary.cleanup()

    def test_staged_bytes_and_ledger_fields_match_the_pinned_identity(self):
        target = self.repository / 'staging'
        binding = binder.stage(self.repository, target)
        self.assertEqual(binding['transport_sha256'], binder.TRANSPORT_SHA256)
        self.assertEqual(binding['namespace_sha256'], binder.NAMESPACE_SHA256)
        self.assertEqual(digest(target / 'drive_transport.py'), binder.TRANSPORT_SHA256)
        self.assertEqual(digest(target / 'NAMESPACE.json'), binder.NAMESPACE_SHA256)
        self.assertEqual(binding['line'], 'pi0')
        self.assertEqual(binding['credentials_included'], False)
        self.assertEqual(binding['upload_authorized'], False)
        published = json.loads((target / 'PUBLIC_STORAGE.json').read_text(encoding='utf-8'))
        self.assertEqual(published['provider_probe'], 'PINNED_BYTES_VERIFIED_NO_LIVE_PROVIDER_PROBE')

    def test_existing_staging_is_never_overwritten(self):
        target = self.repository / 'staging'
        binder.stage(self.repository, target)
        with self.assertRaises(FileExistsError):
            binder.stage(self.repository, target)

    def test_a_tampered_namespace_is_rejected_before_any_field_is_trusted(self):
        # Editing the bytes breaks the pinned digest, so discovery itself refuses the file.
        path = self.repository / 'webhelp/old/archive' / binder.RELATIVE_NAMESPACE
        value = json.loads(path.read_text(encoding='utf-8'))
        value['line'] = 'act'
        path.write_text(json.dumps(value), encoding='utf-8')
        with self.assertRaises(FileNotFoundError):
            binder.stage(self.repository, self.repository / 'staging')

    def test_namespace_fields_are_enforced_even_against_a_wrong_pinned_digest(self):
        # Defence in depth: if the pinned digest itself pointed at another namespace,
        # the line and parent folder checks must still refuse it.
        for field, bad in (('line', 'act'), ('parent_id', 'someone-elses-folder')):
            path = self.repository / 'webhelp/old/archive' / binder.RELATIVE_NAMESPACE
            value = json.loads(path.read_text(encoding='utf-8'))
            value[field] = bad
            path.write_text(json.dumps(value), encoding='utf-8')
            original = binder.NAMESPACE_SHA256
            binder.NAMESPACE_SHA256 = digest(path)
            try:
                with self.assertRaises(ValueError):
                    binder.stage(self.repository, self.repository / ('staging-' + field))
            finally:
                binder.NAMESPACE_SHA256 = original
                path.unlink()
                shutil.copyfile(real_namespace(), path)


if __name__ == '__main__':
    unittest.main()
