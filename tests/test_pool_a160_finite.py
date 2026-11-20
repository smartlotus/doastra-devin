"""Small meaningful boundaries; no cloud allocation or simulation."""
from pathlib import Path
import importlib.util
import tempfile
import unittest
import json
import hashlib
import sys
import types
import shutil
import io
from contextlib import nullcontext, redirect_stdout
from unittest.mock import patch
from research.pusht_pool_a160_20261021_v1.common import selection, copy_verified


class FinitePoolTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.audits = [], {}
        for i in range(160):
            root = 2036105000+i
            condition = 'home' if i%2 == 0 else 'target_x_p030'
            self.rows.append(dict(root=root, ordinal=i, condition=condition,
                delta=[0., 0.] if i%2 == 0 else [.03, 0.], key=str(root)+'|'+condition,
                stratum='historical' if i < 128 else 'prospective',
                status='QUALIFIED' if i < 96 else 'NOT_RUN',
                source_contract='synthetic_fixture' if i < 128 else 'synthetic_new'))
            if i < 96:
                self.audits[str(root)] = dict(label_qualified=True, original_status='QUALIFIED',
                    raw_hashes_verified=True, source_contract='synthetic_fixture', initial_fingerprint=str(i))
        self.contract = dict(parent_contract_id='synthetic_fixture', contract_id='synthetic_new',
            historical_units=[{k: r[k] for k in ('root', 'ordinal', 'condition', 'delta', 'key')} for r in self.rows[:128]],
            collection_units=[{k: r[k] for k in ('root', 'ordinal', 'condition', 'delta', 'key')} for r in self.rows[128:]])

    def test_nested_order_and_base24(self):
        selected = selection(self.rows, self.audits, self.contract)
        self.assertEqual(len(selected['large_roots']), 96)
        self.assertEqual(selected['small_roots'],
            [2036105000+i for i in list(range(0, 24, 2))+list(range(1, 24, 2))])

    def test_missing_raw_admission_rejected(self):
        del self.audits[str(self.rows[0]['root'])]
        with self.assertRaises(ValueError):
            selection(self.rows, self.audits, self.contract)

    def test_reordered_registry_rejected(self):
        with self.assertRaises(ValueError):
            selection(self.rows[::-1], self.audits, self.contract)

    def test_duplicate_physical_initial_rejected(self):
        self.audits[str(self.rows[1]['root'])]['initial_fingerprint'] = '0'
        with self.assertRaises(ValueError):
            selection(self.rows, self.audits, self.contract)

    def test_wrong_parent_source_rejected(self):
        self.rows[0]['source_contract'] = 'wrong-parent'
        with self.assertRaises(ValueError):
            selection(self.rows, self.audits, self.contract)

    def test_changed_condition_rejected(self):
        self.rows[0]['condition'] = 'target_x_p030'
        with self.assertRaises(ValueError):
            selection(self.rows, self.audits, self.contract)

    def test_forbidden_native_api_blocked_and_bindings_restored(self):
        from research.pusht_pool_a160_20261021_v1.compatibility_scope import MeasuredScope
        events = []
        backend = types.SimpleNamespace(**{name: lambda *args, _name=name: events.append(_name)
            for name in MeasuredScope.forbidden+MeasuredScope.positive})
        before = backend.mj_step
        with MeasuredScope(backend) as scope:
            backend.mj_setState()
            with self.assertRaises(ValueError):
                backend.mj_step()
        self.assertEqual(events, ['mj_setState'])
        self.assertEqual(scope.counts['mj_step'], 1)
        self.assertIs(backend.mj_step, before)

    def test_wrong_raw_hash_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            (p/'source').write_bytes(b'original immutable fixture')
            with self.assertRaises(ValueError):
                copy_verified(p/'source', p/'cache', dict(bytes=26, sha256='bad'))
            self.assertEqual((p/'source').read_bytes(), b'original immutable fixture')

    def test_cost_and_full_unit_lease_guards(self):
        source = Path(__file__).resolve().parents[1]/'scripts/colab_cli_20261020/pool_a_control.py'
        spec = importlib.util.spec_from_file_location('controller_fixture', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        c = dict(conservative_global_cu_decrease=1., unit_wall_s=1800, contract_id='fixture')
        allocation = dict(balance_before=100., lease_deadline=14400.)
        self.assertFalse(module.budget_receipt(c, allocation, 99., .16, 100)['continue_work'])
        self.assertFalse(module.budget_receipt(c, allocation, 100., .16, 14000)['allow_native'])

    def test_created_vm_status_error_releases_exact_owner_once_without_worker(self):
        project = Path(__file__).resolve().parents[1]
        source = project/'scripts/colab_cli_20261020/pool_a_control.py'
        spec = importlib.util.spec_from_file_location('allocation_fixture', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(dir=project/'.runtime') as temp:
            p = Path(temp)
            for name in ('plan', 'report', 'local', 'private'):
                (p/name).mkdir()
            contract = dict(contract_id='synthetic_contract', total_lease_s=14400, conservative_global_cu_decrease=1.)
            (p/'plan/CONTRACT.json').write_text(json.dumps(contract))
            (p/'report/WEB_ADMISSION.json').write_text(json.dumps(dict(
                status='ACCEPTED_FOR_BOUNDED_EXECUTION', contract_id=contract['contract_id'],
                local_controller_sha256=hashlib.sha256(source.read_bytes()).hexdigest())))
            (p/'private/sessions.json').write_text('{}')
            calls = []
            def fake_cli(*args, **kwargs):
                calls.append(args)
                if args[0] == 'sessions':
                    return '[other] other-owned-cpu | Hardware: CPU'
                if args[0] == 'usage':
                    return 'Current balance: 100.0 compute units\nUsage rate: 0.00/hr'
                if args[0] == 'new':
                    (p/'private/sessions.json').write_text(json.dumps({module.SESSION: dict(
                        name=module.SESSION, endpoint='synthetic-new-own', accelerator='NONE')}))
                    return 'Session READY'
                if args[0] == 'status':
                    raise RuntimeError('synthetic post-allocation status network failure')
                if args[0] == 'stop':
                    self.assertEqual(args, ('stop', '-s', module.SESSION))
                    (p/'private/sessions.json').write_text('{}')
                    return 'Session terminated'
                self.fail('Unexpected operation:'+str(args))
            with patch.object(module, 'PLAN', p/'plan'), patch.object(module, 'REPORT', p/'report'), \
                 patch.object(module, 'LOCAL', p/'local'), patch.object(module, 'PRIVATE', p/'private'), \
                 patch.object(module, 'deployment_paths', return_value={}), \
                 patch.object(module, 'cli', side_effect=fake_cli), patch.object(module, 'serve') as serve:
                with self.assertRaises(RuntimeError):
                    module.allocate()
                serve.assert_not_called()
            receipt = json.loads((p/'report/ALLOCATION_CLEANUP.json').read_text())
            self.assertEqual(receipt['status'], 'RELEASE_CONFIRMED')
            self.assertEqual(receipt['endpoint'], 'synthetic-new-own')
            self.assertFalse(receipt['worker_dispatched'])
            self.assertEqual(sum(x[0] == 'new' for x in calls), 1)
            self.assertEqual(sum(x[0] == 'stop' for x in calls), 1)

    def test_deployment_paths_normalize_before_allocation_and_reject_missing(self):
        project = Path(__file__).resolve().parents[1]
        source = project/'scripts/colab_cli_20261020/pool_a_control.py'
        spec = importlib.util.spec_from_file_location('path_fixture', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(dir=project/'.runtime') as temp:
            root = Path(temp)
            (root/'cache').mkdir()
            (root/'cache/payload.tar').write_bytes(b'fixture')
            with patch.object(module, 'ROOT', root):
                self.assertEqual(module.project_path('cache\\payload.tar'), 'cache/payload.tar')
                with self.assertRaises(FileNotFoundError):
                    module.project_path('cache\\missing.tar')
                with self.assertRaises(ValueError):
                    module.project_path('../outside-workspace.tar')

    def test_compatibility_failure_preserves_all160_and_opens_no_new_root(self):
        """Synthetic audit outputs exercise orchestration, not raw-data validity."""
        import time
        project = Path(__file__).resolve().parents[1]
        descriptor = json.loads((project/'reports/pusht_pool_a160_20261021_v1/PACKAGE.json').read_text(encoding='utf8'))
        bundle = project/descriptor.get('package_dir', '.runtime/pusht_pool_a160_20261021_v1/package')
        self.assertTrue(bundle.is_dir(), 'Build the frozen source-only package first')
        sys.path.insert(0, str(bundle))
        try:
            import pool_a160.worker as worker
            from pool_a160.common import guard as real_guard, read as real_read
            frozen = real_read(bundle/'ROUND2_CONTRACT.json')
            old = real_read(bundle/'metadata/OLD_RECONCILIATION.json')
            with tempfile.TemporaryDirectory(dir=project/'.runtime') as temp:
                folder = Path(temp)
                package = folder/'package'
                metadata = package/'metadata'
                receipts = metadata/'old_receipts'
                source = folder/'old_source'
                receipts.mkdir(parents=True)
                source.mkdir()
                (package/'pool_a160').mkdir()
                shutil.copyfile(bundle/'pool_a160/admission_audit.py', package/'pool_a160/admission_audit.py')
                (metadata/'OLD_RECONCILIATION.json').write_text(json.dumps(old))
                rows = {}
                for path in (bundle/'metadata/old_receipts').glob('root_*.json'):
                    d = real_read(path)
                    if path.name.endswith('.COMMITTED.json'):
                        row = d['row']
                        rows[row['root']] = row
                        content = ('synthetic archive for root '+str(row['root'])).encode()
                        d = dict(d, bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
                        (source/d['archive']).write_bytes(content)
                    payload = json.dumps(d)
                    (receipts/path.name).write_text(payload)
                    (source/path.name).write_text(payload)
                c = dict(frozen, old_durable=str(source))
                deadline = time.time()+7200
                def fixture_read(path):
                    if str(path) == '/content/pusht_pool_a160_control.json':
                        return dict(contract_id=c['contract_id'], valid_until=deadline,
                                    continue_work=True, allow_native=True)
                    return real_read(path)
                def fixture_audit(path, root, contract):
                    row = rows[root]
                    return dict(root=root, source_contract=contract, original_status=row['status'],
                        label_qualified=row['label_qualified'], raw_hashes_verified=True,
                        native_fields=22, status={'QUALIFIED': 'QUALIFIED_RAW_ADMISSION_PASS',
                            'LABEL_FAIL': 'LABEL_FAIL_RAW_OUTCOME_CONFIRMED_NOT_TRAINABLE',
                            'RESOURCE_CENSORED': 'RESOURCE_CENSORED_PREFIX_AUDITED_NOT_TRAINABLE'}[row['status']],
                        initial_fingerprint='synthetic-'+str(root))
                class Boot:
                    def read_text(self):
                        return 'synthetic-test-boot'
                def fixture_path(value):
                    return Boot() if str(value) == '/proc/sys/kernel/random/boot_id' else Path(value)
                durable = folder/'new_durable'
                with patch.object(worker, 'verify_package', return_value=c), \
                     patch.object(worker, 'sys', types.SimpleNamespace(platform='linux')), \
                     patch.object(worker, 'Path', side_effect=fixture_path), \
                     patch.object(worker, 'read', side_effect=fixture_read), \
                     patch.object(worker, 'Deadline', side_effect=lambda *_: nullcontext()), \
                     patch.object(worker, 'guard', side_effect=lambda end, directory: real_guard(end, directory, 0)), \
                     patch.object(worker, 'audit', side_effect=fixture_audit), \
                     patch.object(worker, 'compatibility', side_effect=ValueError('synthetic compatibility gate failure')) as compatibility, \
                     patch.object(worker, 'one_unit') as native:
                    with redirect_stdout(io.StringIO()):
                        result = worker.run(package, folder/'work', durable, deadline)
                    native.assert_not_called()
                    compatibility.assert_called_once()
                self.assertEqual(result, 'STOPPED_NOT_ADMITTED')
                final = real_read(durable/'RESULT.json')
                self.assertEqual(final['registered'], 160)
                self.assertEqual(final['stage'], 'SOURCE_COMPATIBILITY')
                self.assertEqual(final['error']['message'], 'synthetic compatibility gate failure')
                self.assertEqual(len(final['units']), 160)
                self.assertEqual(final['outcomes'], dict(QUALIFIED=99, LABEL_FAIL=8,
                    RESOURCE_CENSORED=5, UNKNOWN=1, NOT_RUN=47))
                self.assertFalse(list(durable.glob('root_*.OPENED.json')))
                self.assertEqual(len(list(source.glob('root_*.COMMITTED.json'))), 112)
        finally:
            sys.path.remove(str(bundle))


if __name__ == '__main__':
    unittest.main()
