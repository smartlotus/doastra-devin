"""CPU entry wiring fixtures; never a prepared VM/provider qualification."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from . import entry
from ..job_prepare004 import block_job
from ..job_prepare004.entry_block import immutable, read, sha
from ..job_prepare004.test_block_job import build, registration, reseal
from ..successor_scope010.scope import build_successor, UNKNOWN_KEY, REMAINING_KEYS


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='.entry-fixture-', dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.run = self.base / 'new_run'
        self.package = self.base / 'deployment'
        self.package.mkdir()
        self.exchange = self.base / 'exchange'
        (self.exchange / 'private').mkdir(parents=True)
        immutable(self.exchange / 'private/access.json', {'fixture': 'NO_REAL_TOKEN'})
        self.config = dict(task_id='CPU_FIXTURE_TASK', owner_thread='CPU_FIXTURE_OWNER', endpoint='CPU_FIXTURE_ENDPOINT')
        immutable(self.exchange / 'JOB_CONFIG.json', self.config)
        self.template, self.single = self.base / 'template.json', self.base / 'single.json'
        immutable(self.template, {'required_native_packages': {}})
        immutable(self.single, {})
        models = {}
        for model in block_job.MODELS:
            model_dir = self.base / 'models' / model
            model_dir.mkdir(parents=True)
            immutable(model_dir / 'TRAINING_CONTRACT.json', dict(checkpoint_sha256='fixture-checkpoint'))
            models[model] = str(model_dir)
        self.staging = dict(python=str(Path(sys.executable).resolve()), python_sha256=sha(sys.executable),
            models=models, deployment=str(self.package), native_template=str(self.template),
            single_scope=str(self.single), teacher_root='CPU_FIXTURE_ARRAYS', teacher_contract='CPU_FIXTURE_TEACHER',
            historical_base=str(self.base / 'historical'), endpoint=self.config['endpoint'],
            exchange_config_sha256=sha(self.exchange / 'JOB_CONFIG.json'),
            max_small_archive_bytes=1048576, max_result_archive_bytes=2097152,
            min_free_bytes=1, termination_grace_seconds=30)
        self.staging_path = self.base / 'STAGING.json'
        immutable(self.staging_path, self.staging)
        self.reg = registration()
        parent = build(registration_=self.reg)
        terminal = self.base / '009_TERMINAL.json'
        immutable(terminal, dict(job_id=parent['job_id'], case_keys=list(block_job.block_case_keys()),
            native_outcomes=[dict(case_id=UNKNOWN_KEY, state='ATTEMPT_RESERVED_NO_REPLAY',
                status='TECHNICAL_UNKNOWN', reason='MISSING_WORKER_TERMINAL', reserved_native_seconds=250)],
            receipts=dict(cases={key: dict(started=key == UNKNOWN_KEY, finished=key == UNKNOWN_KEY,
                                           durable=key == UNKNOWN_KEY) for key in block_job.block_case_keys()})))
        self.job = build_successor(parent, self.reg, terminal,
            production_sources={'fixture.adapter': 'fixture-source'}, staging_sha256=sha(self.staging_path),
            cost_evidence_sha256='fixture-cost')
        self.job['matrix_blueprint']['native_template_sha256'] = sha(self.template)
        self.job['matrix_blueprint']['original_single_scope_sha256'] = sha(self.single)
        self.reseal()
        self.job_path, self.reg_path = self.base / 'JOB.json', self.base / 'REGISTRATION.json'
        immutable(self.job_path, self.job)
        immutable(self.reg_path, self.reg)
        self.outer = dict(fixture_only=False, runtime=dict(b1_provider={key: self.config[key] for key in ('task_id', 'owner_thread')}))
        self.boundary = SimpleNamespace(fixture_only=True)
        self.publisher = SimpleNamespace(fixture_only=True)
        self.fake_hooks = SimpleNamespace(fixture_only=True)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(entry.sys, 'platform', 'linux'))
        self.stack.enter_context(patch.dict(entry.os.environ, B1_EXCHANGE_BASE=str(self.exchange)))
        self.mock = {}
        replacements = dict(verify_deployment=self.outer, verify_package={}, verify_sources=None,
            verify_integration_sources=None, verify_environment={}, verify_teacher_inputs=None,
            verify_diagnostic=None, create=(None, self.boundary), ProviderBlockHooks=self.fake_hooks,
            run_job=dict(status='CPU_FIXTURE_WIRING_ONLY', error=None))
        for name, result in replacements.items():
            self.mock[name] = self.stack.enter_context(patch.object(entry, name, return_value=result))
        self.from_boundary = self.stack.enter_context(patch.object(entry.Publisher, 'from_boundary', return_value=self.publisher))
        self.stack.enter_context(patch.object(entry.signal, 'signal'))

    def reseal(self):
        matrix = self.job['matrix_blueprint']
        matrix['contract_id'] = block_job.digest({k: v for k, v in matrix.items() if k != 'contract_id'})
        reseal(self.job)

    def save(self, *, staging=False):
        import json
        if staging:
            self.staging_path.write_text(json.dumps(self.staging), encoding='utf8')
            self.job['staging_sha256'] = sha(self.staging_path)
        self.reseal()
        self.job_path.write_text(json.dumps(self.job), encoding='utf8')

    def invoke(self):
        return entry.main(self.job_path, self.reg_path, self.staging_path, self.run)

    def refused_before_boundary(self, pattern, exception=ValueError):
        with self.assertRaisesRegex(exception, pattern): self.invoke()
        self.mock['create'].assert_not_called()
        self.mock['run_job'].assert_not_called()
        self.assertFalse(self.run.exists())

    def test_actual_successor_verifier_and_exact_boundary_hook_deadline_wiring(self):
        result = self.invoke()
        self.assertEqual(result['status'], 'CPU_FIXTURE_WIRING_ONLY')
        self.assertEqual(self.mock['verify_deployment'].call_count, 6)
        self.assertEqual(self.mock['verify_package'].call_count, 6)
        self.mock['create'].assert_called_once_with(self.package, self.outer)
        info = read(self.run / 'ENTRY.json')
        self.assertEqual(info['deadline_epoch'], info['started_epoch'] + self.job['budget']['max_job_seconds'])
        self.from_boundary.assert_called_once_with(self.boundary, self.job['job_id'],
            self.run / 'provider_journal', info['deadline_epoch'])
        self.assertEqual(self.mock['ProviderBlockHooks'].call_args.kwargs['started_epoch'], info['started_epoch'])
        self.assertIs(self.mock['ProviderBlockHooks'].call_args.kwargs['publisher'], self.publisher)
        args, kwargs = self.mock['run_job'].call_args
        self.assertEqual(tuple(args[0]['successor_scope']['execution_case_keys']), REMAINING_KEYS)
        self.assertIs(args[3], self.fake_hooks)
        self.assertEqual(kwargs['started_epoch'], info['started_epoch'])
        self.assertEqual(sha(self.run / 'STAGING.json'), self.job['staging_sha256'])
        self.assertFalse((self.run / 'JOB_STARTED.json').exists())  # mocked execution, no exposure

    def test_existing_run_refused_without_replay(self):
        self.run.mkdir()
        with self.assertRaisesRegex(FileExistsError, 'no replay'): self.invoke()
        self.mock['create'].assert_not_called()

    def test_old_six_cell_parent_cannot_enter(self):
        import json
        self.job_path.write_text(json.dumps(build(registration_=self.reg)), encoding='utf8')
        self.refused_before_boundary('successor_scope', KeyError)

    def test_staging_hash_mismatch(self):
        self.staging_path.write_text('{}')
        self.refused_before_boundary('staging mapping')

    def test_actual_interpreter_mismatch(self):
        self.staging['python_sha256'] = '0' * 64
        self.save(staging=True)
        self.refused_before_boundary('interpreter')

    def test_source_closure_drift_before_boundary(self):
        self.mock['verify_sources'].side_effect = ValueError('source binding differs')
        self.refused_before_boundary('source binding')

    def test_wrong_endpoint_and_config_digest(self):
        self.staging['endpoint'] = 'OTHER_ENDPOINT'
        self.save(staging=True)
        self.refused_before_boundary('endpoint/config')

    def test_wrong_provider_owner(self):
        self.outer['runtime']['b1_provider']['owner_thread'] = 'OTHER_OWNER'
        self.refused_before_boundary('task/owner')

    def test_local_receipt_binding_cannot_enter(self):
        self.staging['provider_persisted'] = False
        self.save(staging=True)
        self.refused_before_boundary('Local/fixture')

    def test_missing_access_projection(self):
        (self.exchange / 'private/access.json').unlink()
        self.refused_before_boundary('access projection')

    def test_missing_model_and_checkpoint_drift(self):
        self.staging['models'].pop(block_job.MODELS[0])
        self.save(staging=True)
        self.refused_before_boundary('Six exact')

    def test_checkpoint_provenance_must_match(self):
        path = Path(self.staging['models'][block_job.MODELS[0]]) / 'TRAINING_CONTRACT.json'
        path.write_text('{"checkpoint_sha256":"wrong"}')
        self.refused_before_boundary('recovery checkpoint')

    def test_environment_mismatch_before_boundary(self):
        self.mock['verify_environment'].side_effect = ValueError('OSMesa unavailable fixture')
        self.refused_before_boundary('OSMesa unavailable')

    def test_finite_grace_required(self):
        self.staging['termination_grace_seconds'] = float('inf')
        # JSON serialization still permitted in this fixture: entry rejects it.
        self.save(staging=True)
        self.refused_before_boundary('Finite termination')

    def test_actual_disk_floor_before_boundary(self):
        with patch.object(entry.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            self.refused_before_boundary('storage floor', OSError)

    def test_config_byte_change_requires_a_new_frozen_staging(self):
        import json
        (self.exchange / 'JOB_CONFIG.json').write_text(json.dumps(dict(self.config, extra='changed')))
        self.refused_before_boundary('endpoint/config')

    def test_preflight_time_charged_to_original_whole_job_deadline(self):
        with patch.object(entry.time, 'time', side_effect=[1000, 100000]):
            self.refused_before_boundary('Original whole-job deadline', TimeoutError)

    def test_run_cannot_be_nested_in_frozen_input(self):
        self.run = self.package / 'new_run'
        self.refused_before_boundary('frozen deployment')


class SourceBindingsTests(unittest.TestCase):
    def test_real_source_map_extends_original_and_inherited_helpers(self):
        actual = entry.source_bindings()
        original = entry.production_hooks.source_bindings()
        self.assertTrue(set(original) <= set(actual))
        self.assertTrue(all(actual[key] == value for key, value in original.items()))
        prefix = entry.__package__.rsplit('.', 1)[0]
        for suffix in ('provider_persistence010.entry', 'provider_persistence010.hooks',
                       'provider_persistence010.publisher', 'successor_scope010.scope',
                       'job_prepare004.entry_block', 'job_prepare004.block_job'):
            key = prefix + '.' + suffix
            self.assertEqual(actual[key], sha(entry.import_module(key).__file__))

    def test_source_must_exist_in_manifest_declaration_and_actual_packet_bytes(self):
        with tempfile.TemporaryDirectory(prefix='.source-fixture-', dir=Path(__file__).parent) as temp:
            package = Path(temp).resolve()
            key, digest = entry.__name__, sha(entry.__file__)
            relative = key.replace('.', '/') + '.py'
            target = package / relative
            target.parent.mkdir(parents=True)
            shutil.copyfile(entry.__file__, target)
            outer = dict(assets=[dict(relative_path=relative, sha256=digest)],
                         runtime=dict(b1_integration_source_sha256={relative: digest}))
            with patch.object(entry, 'source_bindings', return_value={key: digest}):
                entry.verify_sources(package, outer, {key: digest})
                for changed in ('declaration', 'packet'):
                    invalid = deepcopy(outer)
                    if changed == 'declaration': invalid['runtime']['b1_integration_source_sha256'] = {}
                    else: target.write_text('changed fixture bytes')
                    with self.assertRaisesRegex(ValueError, 'omits actual lifecycle'):
                        entry.verify_sources(package, invalid, {key: digest})


if __name__ == '__main__':
    unittest.main(verbosity=2)
