"""CPU contract/prepare tests; no provider, credentials, model or VM work."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import freeze, prepare, run_vm
from ..job_prepare004 import block_job
from ..job_prepare004.entry_block import immutable, read, sha
from ..job_prepare004.test_block_job import build, registration
from ..successor_scope010.scope import build_successor, verify_successor, UNKNOWN_KEY, REMAINING_KEYS


class LocalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='.launch-fixture-', dir=Path(__file__).parent)
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()


class BudgetTests(LocalTests):
    def test_exact_bounds_include_closeout_and_original_job(self):
        value = run_vm.budget_evidence()
        self.assertEqual((value['entry_minimum_seconds'], value['diagnostics_plus_native_reserves_seconds'],
                          value['diagnostics_plus_all_cell_walls_seconds']), (3250, 3650, 6650))
        self.assertEqual(value['whole_job_seconds'], 9900)
        self.assertFalse(value['compatible'])
        self.assertFalse(value['setup_seconds_included'])

    def test_cap_cannot_expand_or_be_nonfinite(self):
        for cap in (2401, 9900, 0, -1, True, float('inf'), float('nan')):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                run_vm.budget_evidence(kernel_seconds=cap)

    def test_valid_lower_cap_still_refuses_without_output(self):
        with self.assertRaisesRegex(TimeoutError, 'immutable9900|immutable 9900'):
            run_vm.assert_launchable(kernel_seconds=1200)
        self.assertEqual(list(self.base.iterdir()), [])

    def test_real_standalone_wrapper_refuses_before_any_job_started(self):
        output = self.base / 'REFUSAL.json'
        proc = subprocess.run([sys.executable, '-B', str(Path(run_vm.__file__).resolve()),
            '--result', str(output)], capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 2, proc.stderr)
        value = read(output)
        self.assertEqual(value['status'], 'REFUSED_INCOMPATIBLE_WHOLE_JOB_BEFORE_SETUP')
        self.assertEqual(value['provider_calls'], 0)
        self.assertFalse(value['credential_read'])
        self.assertFalse(value['job_started'])
        self.assertEqual(list(self.base.iterdir()), [output])
        self.assertEqual(value['wrapper_sha256'], sha(run_vm.__file__))

    def test_existing_refusal_is_not_overwritten(self):
        output = self.base / 'REFUSAL.json'
        output.write_text('preserve exact prior evidence', encoding='utf8')
        with self.assertRaises(FileExistsError):
            run_vm.main(['--result', str(output)])
        self.assertEqual(output.read_text(encoding='utf8'), 'preserve exact prior evidence')

    def test_changed_original_job_budget_and_old_six_cell_scope_refused(self):
        parent = build(registration_=registration())
        with self.assertRaisesRegex(ValueError, 'five-cell'):
            run_vm.budget_evidence(parent)
        parent['matrix_blueprint']['budget'].update(max_new_cases=5, max_new_native_seconds=1250)
        self.assertFalse(run_vm.budget_evidence(parent)['compatible'])
        parent['budget']['max_job_seconds'] = 2400
        with self.assertRaisesRegex(ValueError, 'silently changed'):
            run_vm.budget_evidence(parent)


class RebindTests(LocalTests):
    def setUp(self):
        super().setUp()
        self.reg = registration()
        self.parent = build(registration_=self.reg)
        self.terminal = self.base / '009_TERMINAL.json'
        immutable(self.terminal, dict(job_id=self.parent['job_id'],
            case_keys=list(block_job.block_case_keys()),
            native_outcomes=[dict(case_id=UNKNOWN_KEY, state='ATTEMPT_RESERVED_NO_REPLAY',
                status='TECHNICAL_UNKNOWN', reason='MISSING_WORKER_TERMINAL', reserved_native_seconds=250)],
            receipts=dict(cases={key: dict(started=key == UNKNOWN_KEY, finished=False, durable=False)
                                  for key in block_job.block_case_keys()})))
        self.child = build_successor(self.parent, self.reg, self.terminal,
            production_sources={'CPU_FIXTURE_NEW_SOURCE': 'CPU_FIXTURE_NEW_SHA'},
            staging_sha256='CPU_FIXTURE_STAGING', cost_evidence_sha256='CPU_FIXTURE_COST')

    def test_real_successor_verifier_and_resealed_execution_binding(self):
        before = deepcopy(self.child)
        result = freeze.rebind_execution(self.child, self.reg,
                    {'contract_id': 'CPU_NEW_OUTER'}, 'CPU_NEW_MANIFEST')
        self.assertEqual(self.child, before)
        self.assertEqual(verify_successor(result, self.reg), list(REMAINING_KEYS))
        self.assertEqual(len(result['matrix_blueprint']['cases']), 360)
        self.assertNotEqual(result['job_id'], self.child['job_id'])
        self.assertEqual(result['matrix_blueprint']['execution_deployment'],
                         dict(contract_id='CPU_NEW_OUTER', manifest_sha256='CPU_NEW_MANIFEST'))
        self.assertEqual(result['matrix_blueprint']['models'], self.parent['matrix_blueprint']['models'])
        self.assertEqual(result['matrix_blueprint']['checkpoint_sha256'], self.parent['matrix_blueprint']['checkpoint_sha256'])
        self.assertEqual(result['matrix_blueprint']['budget']['historical_native_seconds'],
                         block_job.MATRIX_BUDGET['historical_native_seconds'] + 250)

    def test_old_binding_refused_even_on_a_valid_successor(self):
        binding = self.child['matrix_blueprint']['execution_deployment']
        with self.assertRaisesRegex(ValueError, 'Old execution'):
            freeze.rebind_execution(self.child, self.reg, {'contract_id': binding['contract_id']},
                                    binding['manifest_sha256'])

    def test_old_six_cell_parent_cannot_rebind(self):
        with self.assertRaises(KeyError):
            freeze.rebind_execution(self.parent, self.reg, {'contract_id': 'CPU_NEW_OUTER'}, 'CPU_NEW_MANIFEST')

    def test_retained_unknown_cannot_be_reopened_by_rebinding(self):
        self.child['matrix_blueprint']['cases'][UNKNOWN_KEY]['disposition'] = 'NOT_RUN_ADMITTED'
        matrix = self.child['matrix_blueprint']
        matrix['contract_id'] = block_job.digest({k: v for k, v in matrix.items() if k != 'contract_id'})
        self.child['job_id'] = block_job.digest({k: v for k, v in self.child.items() if k != 'job_id'})
        with self.assertRaisesRegex(ValueError, 'cannot be reopened'):
            freeze.rebind_execution(self.child, self.reg, {'contract_id': 'CPU_NEW_OUTER'}, 'CPU_NEW_MANIFEST')

    def test_wrong_manifest_refused_before_loading_deployment(self):
        deployment = self.base / 'deployment'
        deployment.mkdir()
        immutable(deployment / 'manifest.json', {'CPU_FIXTURE_ONLY': True})
        with self.assertRaisesRegex(ValueError, 'manifest differs'):
            freeze.rebound_successor(self.parent, self.reg, self.terminal, deployment,
                expected_manifest_sha256='0' * 64, staging_sha256='CPU_STAGING', cost_evidence_sha256='CPU_COST')

    def test_nonprepared_host_cannot_freeze_any_staging(self):
        with patch.object(freeze.sys, 'platform', 'win32'), self.assertRaisesRegex(ValueError, 'Actual prepared'):
            freeze.freeze_prepared_vm(*([str(self.base / 'ABSENT')] * 8),
                expected_index_sha256='CPU_INDEX', expected_manifest_sha256='CPU_MANIFEST')
        self.assertEqual(list(self.base.iterdir()), [self.terminal])


class PrepareTests(LocalTests):
    def config(self):
        return dict(task_id='CPU_TASK', owner_thread='CPU_OWNER', endpoint='cpu-fixture/launch010-fixture')

    def test_public_actual_task_owner_endpoint_binding_and_local_refusal(self):
        config = self.config()
        provider = {key: config[key] for key in ('task_id', 'owner_thread')}
        self.assertEqual(freeze.public_exchange(config, provider), config['endpoint'])
        for changes in ({'endpoint': 'LOCAL:fixture'}, {'provider_kind': 'NONE'},
                        {'provider_persisted': False}, {'fixture_only': True}, {'owner_thread': 'wrong'},
                        {'deviation': 'D5_LOCAL_RECEIPTS_ONLY'}, {'access_token': 'CPU_NOT_A_TOKEN'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                freeze.public_exchange(dict(config, **changes), provider)

    def test_private_cpu_notebook_has_no_inputs_network_gpu_or_submission(self):
        inventory = self.base / 'INVENTORY.json'
        immutable(inventory, dict(status='PUBLIC_PREPARATION_INVENTORY_NOT_VM_OR_JOB_FREEZE'))
        destination = self.base / 'notebook'
        result = prepare.notebook(destination, endpoint=self.config()['endpoint'], inventory_path=inventory)
        metadata = read(destination / 'kernel-metadata.json')
        self.assertTrue(metadata['is_private'])
        self.assertFalse(metadata['enable_gpu'])
        self.assertFalse(metadata['enable_internet'])
        self.assertEqual(metadata['dataset_sources'], [])
        self.assertEqual(metadata['title'], metadata['id'].split('/')[1])
        self.assertFalse(result['submitted'])
        code = read(destination / 'refusal.ipynb')['cells'][0]['source']
        compile(code, 'CPU-refusal-notebook', 'exec')
        self.assertIn('runpy.run_path', code)
        self.assertEqual(result['wrapper_sha256'], hashlib.sha256(Path(run_vm.__file__).read_text(encoding='utf8').encode()).hexdigest())
        self.assertEqual(result['inventory_sha256'], sha(inventory))
        with self.assertRaises(FileExistsError):
            prepare.notebook(destination, endpoint=self.config()['endpoint'], inventory_path=inventory)

    def test_missing_identity_or_wrong_inventory_refused_before_directory(self):
        inventory = self.base / 'wrong_inventory.json'
        immutable(inventory, dict(status='CPU_WRONG'))
        destination = self.base / 'notebook'
        with self.assertRaisesRegex(ValueError, 'root-assigned'):
            prepare.notebook(destination, endpoint='LOCAL:fixture', inventory_path=inventory)
        with self.assertRaisesRegex(ValueError, 'preparation inventory'):
            prepare.notebook(destination, endpoint=self.config()['endpoint'], inventory_path=inventory)
        self.assertFalse(destination.exists())


if __name__ == '__main__':
    unittest.main()
