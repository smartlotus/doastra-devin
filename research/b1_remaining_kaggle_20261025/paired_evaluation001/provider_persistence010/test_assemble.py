"""Miniature CPU assembly fixtures, not real data/provider/VM qualification.

The fixture sets the accepted-manifest schema's nonfixture marker to exercise
the production path, but its explicit evidence label and tiny arrays are test
data only. Real manifest, source and runtime verifiers execute without mocks.
"""
from copy import deepcopy
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import assemble as assembly
from . import entry
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, digest, read, sha, verify


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='.assembly-fixture-', dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.original, self.destination = self.base / 'accepted_deployment', self.base / 'prospective'
        self.original.mkdir()
        names = set(entry.source_bindings()) | {
            'research.b1_formal30_20261024.persistence',
            'research.pusht_formal_act_20261024.portable_unit.checkpoint_store',
            'research.pusht_formal_act_20261024.portable_unit.manifest',
            'research.pusht_formal_eval_20261024.ledger',
            'research.pusht_formal_eval_20261024.models',
            'research.pusht_formal_eval_20261024.design',
            'research.pusht_act_pool_20261021.portable_unit.manifest'}
        for name in list(names):
            names.update('.'.join(name.split('.')[:n]) for n in range(1, len(name.split('.'))))
        for name in sorted(names):
            module = import_module(name)
            if not getattr(module, '__file__', None):
                continue
            relative = name.replace('.', '/') + ('/__init__.py' if hasattr(module, '__path__') else '.py')
            target = self.original / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(module.__file__, target)
        atomic(self.original / 'cubeplace_contract.json', dict(contract_id='CPU_MINIATURE_DATA_ONLY', stats={'fixture': [1, 2, 3]}))
        (self.original / 'array.npy').write_bytes(b'CPU_MINIATURE_NOT_AN_ACTUAL_NUMPY_DATASET')
        (self.original / 'native_source').mkdir()
        (self.original / 'native_source/native.py').write_text('# CPU frozen native fixture, never executed\n')
        (self.original / 'b1_t1').mkdir()
        atomic(self.original / 'b1_t1/NAMESPACE.json', dict(schema='doastra.drive.namespace.v1',
            line='b1', parent_id=assembly.PARENT, app_property_key='doastra_line', app_property_value='b1'))
        (self.original / 'b1_t1/frozen.py').write_text('# CPU frozen T1 source; no provider call\n')
        self.outer = dict(schema='doastra.round2.portable.v1', fixture_only=False,
            evidence_label='CPU_MINIATURE_ONLY_NOT_PROVIDER_OR_REAL_DATA_QUALIFICATION',
            cubeplace_contract='cubeplace_contract.json', stats=dict(frozen=[4, 5]),
            budget=dict(original_test_bound=1),
            runtime=dict(versions={'fixture-dependency': '1.0'}, lerobot_source_hashes={'fixture.py': 'unchanged'},
                b1_integration_source_sha256={},
                b1_provider=dict(task_id='CPU_TEST_ONLY', owner_thread='CPU_TEST_ONLY', complete_operation_seconds=30,
                    namespace_path='b1_t1/NAMESPACE.json', namespace_sha256=sha(self.original / 'b1_t1/NAMESPACE.json'),
                    module_directory='b1_t1', source_sha256={'frozen.py': sha(self.original / 'b1_t1/frozen.py')})),
            evaluation_provenance=dict(original_data_contract_id='CPU_MINIATURE_DATA_ONLY',
                                       source_index_sha256='CPU_ORIGINAL_INDEX_RETAINED'))
        self.seal()
        self.manifest_sha = sha(self.original / 'manifest.json')
        # Unlisted private/runtime/model material must never be discovered.
        (self.original / '.runtime/private').mkdir(parents=True)
        (self.original / '.runtime/private/access.json').write_text('CPU_SECRET_NOT_COPIED')
        (self.original / 'model.safetensors').write_bytes(b'CPU_UNUSED_MODEL_NOT_COPIED')

    def seal(self):
        self.outer['assets'] = [dict(relative_path=path.relative_to(self.original).as_posix(),
            size_bytes=path.stat().st_size, sha256=sha(path)) for path in sorted(self.original.rglob('*'))
            if path.is_file() and path != self.original / 'manifest.json'
            and '.runtime' not in path.parts and path.name != 'model.safetensors']
        self.outer.pop('contract_id', None)
        self.outer['contract_id'] = digest(self.outer)
        atomic(self.original / 'manifest.json', self.outer, replace=True)

    def invoke(self, **kwargs):
        options = dict(expected_manifest_sha256=sha(self.original / 'manifest.json'),
                       min_free_bytes=1, max_copy_bytes=16 * 1024**2)
        options.update(kwargs)
        return assembly.assemble(self.original, self.destination, **options)

    def test_real_verifiers_preserve_data_stats_native_versions_and_provider(self):
        old = deepcopy(verify(self.original))
        result = self.invoke()
        current = verify(self.destination)
        self.assertEqual(result['provider_calls'], 0)
        self.assertFalse(result['job_frozen'])
        self.assertFalse(result['vm_prepared'])
        self.assertEqual(sha(self.original / 'manifest.json'), self.manifest_sha)
        self.assertEqual(current['runtime']['b1_provider'], old['runtime']['b1_provider'])
        for key in ('stats', 'budget', 'cubeplace_contract'):
            self.assertEqual(current[key], old[key])
        for key in ('versions', 'lerobot_source_hashes'):
            self.assertEqual(current['runtime'][key], old['runtime'][key])
        for name in ('cubeplace_contract.json', 'array.npy', 'native_source/native.py', 'b1_t1/frozen.py'):
            self.assertEqual(sha(self.destination / name), sha(self.original / name))
        self.assertTrue(os.path.samefile(self.original / 'array.npy', self.destination / 'array.npy'))
        self.assertFalse(os.path.samefile(self.original / 'native_source/native.py', self.destination / 'native_source/native.py'))
        self.assertEqual(current['evaluation_provenance']['source_index_sha256'], 'CPU_ORIGINAL_INDEX_RETAINED')
        self.assertNotEqual(current['contract_id'], old['contract_id'])
        entry.verify_sources(self.destination, current, result['source_bindings'])
        self.assertFalse((self.destination / '.runtime').exists())
        self.assertFalse((self.destination / 'model.safetensors').exists())
        self.assertFalse((self.destination / 'JOB.json').exists())

    def test_old_code_is_snapshot_copy_and_new_entry_closure_is_present(self):
        self.invoke()
        old_native = self.original / 'native_source/native.py'
        old_native.write_text('# changed original fixture after assembly\n')
        self.assertNotEqual(sha(old_native), sha(self.destination / 'native_source/native.py'))
        for name, expected in entry.source_bindings().items():
            module = import_module(name)
            relative = name.replace('.', '/') + ('/__init__.py' if hasattr(module, '__path__') else '.py')
            self.assertEqual(sha(self.destination / relative), expected)

    def test_hardlink_failure_uses_bounded_copy_not_provider_or_model_restore(self):
        real_link = os.link
        def fail_asset_link(source, target, *args, **kwargs):
            if Path(source).name.endswith('.tmp'):
                return real_link(source, target, *args, **kwargs)
            raise OSError('CPU fixture cross-device link')
        with patch.object(assembly.os, 'link', side_effect=fail_asset_link):
            result = self.invoke()
        self.assertEqual(result['hardlinked_assets'], 0)
        self.assertFalse(os.path.samefile(self.original / 'array.npy', self.destination / 'array.npy'))
        self.assertLessEqual(result['copied_bytes'], 16 * 1024**2)
        verify(self.destination)

    def test_wrong_accepted_manifest_hash_prevents_destination(self):
        with self.assertRaisesRegex(ValueError, 'Host-bound'):
            self.invoke(expected_manifest_sha256='0' * 64)
        self.assertFalse(self.destination.exists())

    def test_existing_destination_refuses_overwrite(self):
        self.destination.mkdir()
        (self.destination / 'keep').write_text('preserve fixture')
        with self.assertRaises(FileExistsError): self.invoke()
        self.assertEqual((self.destination / 'keep').read_text(), 'preserve fixture')

    def test_private_asset_in_manifest_is_rejected_before_destination(self):
        secret = self.original / '.runtime/private/access.json'
        self.outer['assets'].append(dict(relative_path='.runtime/private/access.json',
            size_bytes=secret.stat().st_size, sha256=sha(secret)))
        self.outer.pop('contract_id')
        self.outer['contract_id'] = digest(self.outer)
        atomic(self.original / 'manifest.json', self.outer, replace=True)
        with self.assertRaisesRegex(ValueError, 'Private/runtime'): self.invoke()
        self.assertFalse(self.destination.exists())

    def test_local_or_missing_provider_binding_rejected(self):
        for change in ({'provider_persisted': False}, {'owner_thread': ''}, {'provider_kind': 'NONE'}):
            original = deepcopy(self.outer['runtime']['b1_provider'])
            self.outer['runtime']['b1_provider'].update(change)
            self.seal()
            with self.assertRaisesRegex(ValueError, 'actual B1 task/owner'): self.invoke()
            self.assertFalse(self.destination.exists())
            self.outer['runtime']['b1_provider'] = original

    def test_nonfinite_provider_operation_rejected(self):
        # JSON permits this test token, but the production bound rejects it.
        manifest = self.original / 'manifest.json'
        raw = read(manifest)
        raw['runtime']['b1_provider']['complete_operation_seconds'] = float('inf')
        raw['contract_id'] = 'unused-because-manifest-verifier-rejects-nonfinite'
        manifest.write_text(json.dumps(raw))
        with self.assertRaises(ValueError): self.invoke()
        self.assertFalse(self.destination.exists())

    def test_namespace_change_rejected_before_destination(self):
        self.outer['runtime']['b1_provider']['namespace_sha256'] = '0' * 64
        self.seal()
        with self.assertRaisesRegex(ValueError, 'namespace binding differs'): self.invoke()
        self.assertFalse(self.destination.exists())

    def test_provider_references_must_be_in_the_frozen_asset_manifest(self):
        self.outer['assets'] = [row for row in self.outer['assets'] if row['relative_path'] != 'b1_t1/NAMESPACE.json']
        self.outer.pop('contract_id')
        self.outer['contract_id'] = digest(self.outer)
        atomic(self.original / 'manifest.json', self.outer, replace=True)
        with self.assertRaisesRegex(ValueError, 'namespace must be a frozen manifest asset'): self.invoke()
        self.assertFalse(self.destination.exists())

    def test_copy_cap_failure_retains_partial_without_manifest(self):
        with self.assertRaisesRegex(OSError, 'copy cap/disk floor'): self.invoke(max_copy_bytes=1)
        self.assertTrue(self.destination.exists())
        self.assertFalse((self.destination / 'manifest.json').exists())
        self.assertEqual(sha(self.original / 'manifest.json'), self.manifest_sha)

    def test_initial_disk_floor_failure_creates_no_destination(self):
        with patch.object(assembly.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(OSError, 'disk floor'): self.invoke()
        self.assertFalse(self.destination.exists())

    def test_source_drift_rejected_before_destination(self):
        bindings = entry.source_bindings()
        bindings[entry.__name__] = '0' * 64
        with patch.object(assembly, 'source_bindings', return_value=bindings):
            with self.assertRaisesRegex(ValueError, 'lifecycle source changed'): self.invoke()
        self.assertFalse(self.destination.exists())

    def test_copy_corruption_never_publishes_final_manifest(self):
        real_copy = shutil.copyfile
        def corrupt(source, target, *args, **kwargs):
            result = real_copy(source, target, *args, **kwargs)
            Path(target).write_bytes(Path(target).read_bytes() + b'fixture corruption')
            return result
        with patch.object(assembly.shutil, 'copyfile', side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, 'asset copy differs'): self.invoke()
        self.assertFalse((self.destination / 'manifest.json').exists())

    def test_declared_fixture_and_nested_destination_are_rejected(self):
        self.outer['fixture_only'] = True
        self.seal()
        with self.assertRaisesRegex(ValueError, 'nonfixture deployment'): self.invoke()
        self.assertFalse(self.destination.exists())
        with self.assertRaisesRegex(ValueError, 'accepted deployment tree'):
            assembly.assemble(self.original, self.original / 'nested',
                expected_manifest_sha256=sha(self.original / 'manifest.json'), min_free_bytes=1, max_copy_bytes=1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
