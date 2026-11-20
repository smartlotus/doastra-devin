"""CPU-only regression against the full actual recovered inheritance."""
import copy
import tempfile
import unittest
from pathlib import Path
from . import adapter as a
from . import evidence as e

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / e.REPORT / 'recovery351'
INHERITANCE = REPORT / 'INHERITANCE002.json'


def fixture(evidence):
    """Explicitly CPU-only; these numerical fixtures never authorize a runtime."""
    return dict(status='FROZEN_RECOVERY351', cpu_only=True,
                authorization_ref='CPU_TEST_FIXTURE_NOT_EXPERIMENT_AUTHORIZATION',
                continuation_id='act384-suffix-cpu-test351', inheritance=evidence.ref,
                original_contract_sha256=e.digest(evidence.value['contract']),
                original_decision_sha256=e.digest(evidence.value['decision']),
                unknown=list(e.UNKNOWN), eligible=list(e.ELIGIBLE), denominator=384,
                historical_costs=copy.deepcopy(evidence.value['historical_costs']),
                qualification=dict(policy='NEW_DEPLOYMENT_FOUR_QUERY_ORIGINAL_FIXTURE',
                    already_spent_queries=12, new_query_cap=4, native_fixture_seconds=180),
                budget=dict(wall_seconds=60, controls=351000, physics_steps=17550000, neural_queries=58617),
                old_run_reopened=False, confirmatory_statistics_allowed=False)


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence = e.Evidence(ROOT, e.reference(ROOT, INHERITANCE))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=REPORT, prefix='cpu-')
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / 'evaluation'
        self.scope = fixture(self.evidence)

    def ledger(self):
        return a.RecoveryLedger(self.folder, self.evidence.value['contract'],
                                scope=self.scope, evidence=self.evidence)

    def test_actual31_and351_and_no_fake_commit(self):
        ledger = self.ledger()
        self.assertEqual(ledger.summary()['counts'], dict(SUCCESS=12, FAILURE=19,
            INVALID_INITIAL=0, UNKNOWN_OPEN_NO_REPLAY=2, NOT_RUN=351))
        self.assertEqual(len(ledger.inherited_rows()), 31)
        self.assertEqual(list(ledger.units), e.ELIGIBLE)
        self.assertEqual(ledger.next_unit()['id'], '2036103204/home/96_7101')
        self.assertEqual(list(self.folder.rglob('COMMIT.json')), [])

    def test_both_unknown_and_all31_cannot_open_or_commit(self):
        ledger = self.ledger()
        for unit in e.UNKNOWN + [r['unit'] for r in self.evidence.value['inherited']]:
            with self.assertRaises(ValueError): ledger.open(unit)
            with self.assertRaises(ValueError): ledger.commit(unit, 'FAILURE', {}, [])

    def test_new_open_stops_and_persists_across_reentry(self):
        ledger = self.ledger()
        ledger.open(e.ELIGIBLE[0])
        with self.assertRaises(ValueError): ledger.next_unit()
        with self.assertRaises(ValueError): self.ledger().next_unit()
        with self.assertRaises(ValueError): ledger.open(e.ELIGIBLE[1])

    def test_stop_prevents_open(self):
        ledger = self.ledger()
        (self.folder.parent / 'STOP').write_bytes(b'CPU only\n')
        self.assertIsNone(ledger.next_unit())
        with self.assertRaises(ValueError): ledger.open(e.ELIGIBLE[0])
        self.assertFalse((self.folder / 'episodes').exists())

    def test_full_case_budget_required(self):
        self.scope['budget']['neural_queries'] = 166
        ledger = self.ledger()
        with self.assertRaises(ValueError): ledger.open(e.ELIGIBLE[0])
        self.assertFalse((self.folder / 'episodes').exists())

    def test_changed_scope_cannot_reenter(self):
        self.ledger()
        self.scope['budget']['wall_seconds'] = 61
        with self.assertRaises(ValueError): self.ledger()

    def test_duplicate_foreign_and_changed_order_refused(self):
        for mutation in ('duplicate', 'foreign', 'order'):
            value = copy.deepcopy(self.evidence.value)
            if mutation == 'duplicate': value['inherited'][8] = value['inherited'][7]
            if mutation == 'foreign': value['inherited'][8]['unit'] = 'foreign/unit'
            if mutation == 'order': value['eligible'][0:2] = reversed(value['eligible'][0:2])
            with self.assertRaises(ValueError): e.validate_shape(value)

    def test_actual_bytes_tampering_refused(self):
        original = ROOT / e.REPORT / 'provider_readback001/0/ORIGINAL.bin'
        copied = Path(self.tmp.name) / 'OPEN.bin'
        copied.write_bytes(original.read_bytes())
        ref = e.reference(ROOT, copied)
        copied.write_bytes(copied.read_bytes() + b' ')
        with self.assertRaises(ValueError): e.checked(ROOT, ref)

    def test_no_historical_directory_fabrication(self):
        path = self.folder / 'episodes' / e.digest(e.UNKNOWN[1])
        path.mkdir(parents=True)
        with self.assertRaises(ValueError): self.ledger()

    def test_qualification_boot_and_continuation_bound(self):
        contract, decision = self.evidence.value['contract'], self.evidence.value['decision']
        deployment = dict(notebook_uuid='11111111-1111-4111-8111-111111111111',
                          boot_id='22222222-2222-4222-8222-222222222222')
        self.scope['deployment_identity'] = deployment
        receipt = dict(deployment_identity=deployment, contract_sha256=e.digest(contract),
            decision_sha256=e.digest(decision), provider=dict(generation='eval384-qualification-' +
                e.digest([contract, decision, self.scope['continuation_id'], deployment])))
        a.validate_qualification_identity(self.scope, contract, decision, deployment, receipt)
        changed = dict(deployment, boot_id='33333333-3333-4333-8333-333333333333')
        with self.assertRaises(ValueError):
            a.validate_qualification_identity(self.scope, contract, decision, changed, receipt)
        self.scope['continuation_id'] += '-changed'
        with self.assertRaises(ValueError):
            a.validate_qualification_identity(self.scope, contract, decision, deployment, receipt)

    def test_cpu_scope_cannot_admit(self):
        with self.assertRaisesRegex(ValueError, 'CPU fixture'):
            a.admission(ROOT, self.scope, self.evidence, deployment_identity={}, actual_notebook_uuid='')

    def test_scoped_closure_never_implies_global_writer_or_deletion_audit(self):
        closure = dict(status='ROOT_ACCEPTED_ACT004_CLOSED_EXPOSURE_BOUNDARY',
            claim_scope='ACT004_INSPECTED_SOURCE_AND_SURVIVING_OBJECT_LINEAGE',
            inheritance_sha256=self.evidence.ref['sha256'], original_writer_closed=True,
            no_other_known_writer_in_inspected_lineage=True,
            no_known_unreconciled_deletion_in_inspected_lineage=True, sequential_source_bound=True)
        a.validate_closure(closure, self.evidence.ref['sha256'])
        del closure['claim_scope']
        closure.update(no_other_writer=True, no_unreconciled_deletion=True)
        with self.assertRaisesRegex(ValueError, 'scoped Root'):
            a.validate_closure(closure, self.evidence.ref['sha256'])

    def test_runtime_scope_cannot_skip_admission(self):
        self.scope['cpu_only'] = False
        with self.assertRaisesRegex(ValueError, 'Runtime admission'):
            self.ledger()
        self.assertFalse(self.folder.exists())

    def test_preload_returns_original_evaluate_factory(self):
        ledger, factory = a.preload(ROOT, self.scope, self.folder)
        self.assertEqual(factory(self.folder, self.evidence.value['contract']).summary(), ledger.summary())
        with self.assertRaises(ValueError): factory(self.folder.parent / 'foreign', self.evidence.value['contract'])


if __name__ == '__main__':
    unittest.main()
