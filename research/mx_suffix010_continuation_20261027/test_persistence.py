import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from .persistence import CasePersistence, sha, write_once, receipt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/mx_suffix010_continuation_20261027'


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=OUT)
        self.run = Path(self.temp.name)
        self.ev = self.run / 'evaluation'
        ledger = self.ev / 'native_ledger'
        ledger.mkdir(parents=True)
        self.unit = 'fixture-C0-1-home'
        self.proposal = {'units': [self.unit], 'endpoint': 'fixture@not-admitted'}
        write_once(self.run / 'IDENTITY.json', {'endpoint': 'fixture@not-admitted'})
        write_once(ledger / 'INHERITED_DERIVED_BASELINE.json', {'proposal': self.proposal,
                   'original009_ledger_restored': False, 'unknown_raw_state': ['009 journal']})
        write_once(ledger / 'IDENTITY.json', {'scope': 'fixture'})
        write_once(ledger / 'NATIVE_BUDGET.json', {'charged': 1, 'pending': {'live_physics': 50}})
        (ledger / 'TRANSACTIONS.jsonl').write_text('{"pending":true}\n')
        write_once(self.ev / (self.unit + '.OPENED.json'), {'id': self.unit})
        (self.ev / (self.unit + '.npz')).write_bytes(b'fixture-only')
        self.result = self.ev / (self.unit + '.RESULT.json')
        write_once(self.result, {'unit': {'id': self.unit}, 'status': 'UNKNOWN',
                   'trajectory_sha256': sha(self.ev / (self.unit + '.npz'))})
        self.calls = []

    def tearDown(self):
        self.temp.cleanup()

    def publish(self, path, label):
        self.calls.append(label)
        return {'tier': 'PROVIDER_API_FULL_BYTE_SHA256_READBACK', 'sha256': sha(path),
                'file_id': 'fixture-not-a-provider-object', 'bytes': Path(path).stat().st_size}

    def test_receipt_requires_exact_object_identity_and_length(self):
        for change in ({'file_id': None}, {'file_id': ''}, {'bytes': -1}, {'bytes': True}):
            with self.subTest(change=change):
                def invalid(path, label):
                    value = self.publish(path, label)
                    value.update(change)
                    return value
                with self.assertRaises(ValueError):
                    receipt(invalid, self.result, self.unit + '-RESULT')

    def adapter(self, publish=None, storage=lambda n: None):
        return CasePersistence(self.ev, self.proposal, publish or self.publish, storage)

    def test_full_capsule_preserves_pending_unknown_stop_and_no_replay(self):
        (self.run / 'STOP').write_text('fixture stop')
        adapter = self.adapter()
        adapter(self.result, self.unit + '-RESULT')
        generation = self.run / 'suffix_case_capsules/case_00'
        self.assertTrue((generation / 'COMMITTED.json').exists())
        with tarfile.open(generation / 'EVIDENCE.tar') as saved:
            raw = json.load(saved.extractfile('evaluation/native_ledger/NATIVE_BUDGET.json'))
            self.assertEqual(raw['pending'], {'live_physics': 50})
            self.assertIn('STOP', saved.getnames())
            self.assertIn('evaluation/native_ledger/TRANSACTIONS.jsonl', saved.getnames())
        with self.assertRaises(ValueError): adapter(self.result, self.unit + '-RESULT')
        with self.assertRaises(FileExistsError): self.adapter()

    def test_bad_readback_never_commits_or_advances(self):
        def failed(path, label):
            if label.endswith('-EVIDENCE-CAPSULE'): return {'sha256': 'bad'}
            return self.publish(path, label)
        adapter = self.adapter(failed)
        with self.assertRaises(ValueError): adapter(self.result, self.unit + '-RESULT')
        self.assertEqual(adapter.index, 0)
        self.assertFalse((adapter.folder / 'case_00/COMMITTED.json').exists())
        with self.assertRaises(FileExistsError): adapter(self.result, self.unit + '-RESULT')

    def test_capacity_failure_before_provider_or_archive(self):
        def full(n): raise OSError('fixture disk full')
        adapter = self.adapter(storage=full)
        with self.assertRaises(OSError): adapter(self.result, self.unit + '-RESULT')
        self.assertEqual(self.calls, [])
        self.assertFalse((adapter.folder / 'case_00/EVIDENCE.tar').exists())

    def test_wrong_order_and_baseline_rejected(self):
        adapter = self.adapter()
        with self.assertRaises(ValueError): adapter(self.result, 'old-RESULT')
        path = self.ev / 'native_ledger/INHERITED_DERIVED_BASELINE.json'
        path.write_text(json.dumps({'proposal': self.proposal, 'original009_ledger_restored': True}))
        with self.assertRaises(ValueError): adapter(self.result, self.unit + '-RESULT')
        self.assertEqual(self.calls, [])

    def test_callback_write_drift_refused(self):
        def mutate(path, label):
            value = self.publish(path, label)
            Path(path).write_bytes(b'changed')
            return value
        adapter = self.adapter(mutate)
        with self.assertRaises(ValueError): adapter(self.result, self.unit + '-RESULT')
        self.assertEqual(adapter.index, 0)

    def test_real_suffix_ledger_pending_transaction_is_sealed(self):
        from research.act_time_mix_20261021.formal_v1.native import Ledger
        from research.mx_kaggle_20261026.private_exchange001.launch010_suffix001.accounting import ledger_factory
        a = json.loads((ROOT / 'reports/mx_kaggle_20261026/private_exchange001/launch010_evidence_gap001/ROOT_ASSESSMENT.json').read_bytes())
        proposal = dict(endpoint='fixture@real-ledger-only', units=a['prospective_units'],
            contract_sha256=a['contract_sha256'], new_native_caps=a['full18_worst_case_new_charges'],
            raw_ledger_gap_preserved=True, inherited_native_charged_derived=a['native_charged_derived'],
            inherited_elapsed_upper_s=a['conservative_cumulative_eval_elapsed_upper_s'], wall_seconds=120)
        ev = self.run / 'real-ledger-run/evaluation'
        ev.mkdir(parents=True)
        unit = proposal['units'][0]
        ledger = ledger_factory(Ledger, a, proposal)(ev / 'native_ledger', 'fixture', lambda n: None)
        ledger.begin_unit(unit)
        ledger.reserve(live_controls=1, live_physics=50)
        write_once(ev.parent / 'IDENTITY.json', {'endpoint': proposal['endpoint']})
        write_once(ev / (unit + '.OPENED.json'), {'id': unit})
        (ev / (unit + '.npz')).write_bytes(b'fixture-only-no-native')
        result = ev / (unit + '.RESULT.json')
        write_once(result, {'unit': {'id': unit}, 'status': 'UNKNOWN', 'trajectory_sha256': sha(ev / (unit + '.npz'))})
        adapter = CasePersistence(ev, proposal, self.publish, lambda n: None)
        adapter(result, unit + '-RESULT')
        with tarfile.open(adapter.folder / 'case_00/EVIDENCE.tar') as archive:
            raw = json.load(archive.extractfile('evaluation/native_ledger/NATIVE_BUDGET.json'))
            self.assertIsNotNone(raw['pending'])
            self.assertEqual(raw['charged']['live_controls'], 1)
            baseline = json.load(archive.extractfile('evaluation/native_ledger/INHERITED_DERIVED_BASELINE.json'))
            self.assertEqual(baseline['assessment']['native_charged_derived']['live_controls'], 2427)
            self.assertIsNone(baseline['assessment']['actual009_elapsed_s'])


if __name__ == '__main__': unittest.main()
