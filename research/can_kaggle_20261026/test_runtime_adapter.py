import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import runtime_adapter as a


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet, _, _ = a.inspect()
        cls.parent = a.read(a.ROOT / cls.packet['parent_frozen_contract']['path'])
        cls.output = Path(tempfile.mkdtemp(prefix='runtime_tests003_', dir=a.ROOT / 'reports/can_kaggle_20261026'))
        cls.probe = dict(system='Linux', python=[3, 13, 16], machine='x86_64', libc=['glibc', '2.39'])
        cls.policy = a.module(a.ROOT / 'research/kaggle_adapter_20261024/resource_policy.py').build_policy(
            'can-local-fixture-not-submitted', purpose='Synthetic local adapter only', lease_seconds=600,
            shutdown_reserve_seconds=60, max_total_wall_seconds=600)

    def fresh(self, name):
        c = copy.deepcopy(self.parent)
        c['runtime_revision'] = 'SYNTHETIC_CAN_KAGGLE_WIRING_ONLY'
        c['resource_grant_sha256'] = '0' * 64
        now = time.time()
        for key, offset in [('restore_deadline_epoch', 100), ('stop_new_native_epoch', 100),
                            ('sync_deadline_epoch', 200), ('release_trigger_epoch', 200), ('hard_deadline_epoch', 250)]:
            c[key] = now + offset
        return a.materialize(self.output / name, c)

    def execute(self, base, runner, admission=lambda **kwargs: True):
        with patch.object(a, 'probe_python', return_value=self.probe):
            return a.run_admitted(base, '/fixture/python', self.output / 'absent-private-access.json',
                                  self.policy, public_admission=admission, runner=runner)

    def test_exact_platform(self):
        self.assertEqual(a.environment_errors(self.probe), [])
        for field, value in [('python', [3, 13, 15]), ('libc', ['glibc', '2.38'])]:
            changed = dict(self.probe); changed[field] = value
            self.assertTrue(a.environment_errors(changed))

    def test_history_keeps_unknown_and_closed(self):
        h = a.history()
        self.assertFalse(h['old_routes_runnable'])
        self.assertEqual(h['original_generic_counter'], 'UNKNOWN_NO_CLOSED_RECEIPT')
        self.assertEqual(h['training_qualification_remaining_updates'], 0)

    def test_reject_old_contract_and_budget_change(self):
        with self.assertRaises(ValueError): a.runtime_contract(self.parent, self.packet, self.parent)
        c = copy.deepcopy(self.parent); c['call_caps']['physics'] += 1
        with self.assertRaises(ValueError): a.runtime_contract(self.parent, self.packet, c)

    def test_materialize_original_closure(self):
        base = self.fresh('closure')
        argv, env = a.invocation(base, '/fixture/python', self.output / 'absent-private-access.json')
        self.assertEqual(argv[-1], str(base))
        self.assertEqual(argv[-2], str(base / 'source' / a.SUPERVISOR))
        self.assertEqual(env['PYTHONPATH'], str(base / 'source'))
        self.assertTrue((base / 'SOURCE_PACKAGE.tar.gz').is_file())
        for rel, digest in self.packet['source_files'].items():
            self.assertEqual(a.sha(base / 'source' / rel), digest)

    def test_missing_public_admission_never_runs(self):
        base = self.fresh('missing_admission')
        with self.assertRaisesRegex(RuntimeError, 'SHARED_KAGGLE'):
            a.run_admitted(base, sys.executable, '/absent-access', self.policy)
        self.assertFalse((base / 'DISPATCH_RESERVED.json').exists())

    def test_denied_public_admission_never_runs(self):
        base = self.fresh('denied_admission')
        with self.assertRaisesRegex(RuntimeError, 'DID_NOT_ADMIT'):
            self.execute(base, lambda *args, **kwargs: self.fail('must not dispatch'),
                         admission=lambda **kwargs: False)
        self.assertFalse((base / 'DISPATCH_RESERVED.json').exists())

    def test_stop_targets_exact_contract_and_blocks(self):
        base = self.fresh('stop')
        with self.assertRaises(ValueError): a.request_stop(base, 'wrong')
        result = a.request_stop(base, a.sha(base / 'NATIVE_CONTRACT.json'))
        self.assertFalse(result['kill_sent'])
        with self.assertRaisesRegex(RuntimeError, 'STOP_OR_CLOSED'):
            self.execute(base, lambda *args, **kwargs: self.fail('must not dispatch'))

    def test_dispatch_wiring_closed_result_and_duplicate(self):
        base = self.fresh('success_fixture')
        def fixture_runner(argv, **kwargs):
            self.assertEqual(argv[-2], str(base / 'source' / a.SUPERVISOR))
            self.assertTrue(kwargs['start_new_session'])
            self.assertEqual(kwargs['env']['CAN_NATIVE_CONTRACT_SHA256'], a.sha(base / 'NATIVE_CONTRACT.json'))
            (base / 'OWNER_EXIT.json').write_text(json.dumps(dict(no_more_native=True, unfinished_children=[], final_sync=True)))
            (base / 'PERSISTENCE_RESULT.json').write_text(json.dumps(dict(status='PROVIDER_FULL_READBACK_COMPLETE')))
            return subprocess.CompletedProcess(argv, 0)
        result = self.execute(base, fixture_runner)
        self.assertTrue(result['persistence_confirmed'])
        self.assertFalse(result['scientific_acceptance'])
        self.assertFalse(result['provider_release_confirmed'])
        with self.assertRaises(RuntimeError): self.execute(base, fixture_runner)
        self.assertEqual(a.request_stop(base, a.sha(base / 'NATIVE_CONTRACT.json'))['status'], 'ALREADY_CLOSED_NO_MUTATION')
        self.assertFalse((base / 'STOP').exists())

    def test_failure_is_unknown_no_retry(self):
        base = self.fresh('failure_fixture')
        def failed(*args, **kwargs): raise OSError('synthetic failure')
        with self.assertRaises(OSError): self.execute(base, failed)
        receipt = a.read(base / 'ADAPTER_FAILURE.json')
        self.assertEqual(receipt['native_state'], 'UNKNOWN')
        with self.assertRaises(FileExistsError): self.execute(base, failed)

    def test_expired_boundaries_reject(self):
        base = self.fresh('expired_fixture')
        c = a.read(base / 'NATIVE_CONTRACT.json'); c['restore_deadline_epoch'] = 1
        (base / 'NATIVE_CONTRACT.json').write_text(json.dumps(c))
        with self.assertRaisesRegex(ValueError, 'boundaries'):
            self.execute(base, lambda *args, **kwargs: self.fail('must not dispatch'))


if __name__ == '__main__': unittest.main()
