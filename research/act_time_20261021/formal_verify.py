"""Small CPU-only regression tests of real file readers and interrupted units."""
import copy
import tempfile
from pathlib import Path
import unittest
from .formal_prepare import prepare
from .formal_contract import read, validate, units
from .formal_ledger import Ledger, durable_new


class Recovery(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name);self.root=Path(__file__).resolve().parents[2]
        self.contract=prepare(self.root,self.folder/'proposal.json')

    def test_reader_refuses_unbound(self):
        with self.assertRaisesRegex(ValueError,'UNBOUND'):
            validate(read(self.folder/'proposal.json'),self.root)

    def test_exact_36_denominator(self):
        ledger=Ledger(self.folder/'run',self.contract)
        self.assertEqual(ledger.summary()['counts']['NOT_RUN'],36)
        self.assertEqual(len({u['root'] for u in units(self.contract)}),6)

    def test_open_survives_restart_and_cannot_replay(self):
        ledger=Ledger(self.folder/'run',self.contract);unit=ledger.next_unit()['id'];ledger.open(unit)
        resumed=Ledger(self.folder/'run',self.contract)
        self.assertEqual(resumed.summary()['counts']['UNKNOWN_OPEN_NO_REPLAY'],1)
        self.assertEqual(resumed.summary()['counts']['NOT_RUN'],35)
        with self.assertRaisesRegex(ValueError,'Unresolved OPEN'):resumed.next_unit()
        with self.assertRaisesRegex(ValueError,'no replay'):resumed.open(unit)

    def test_completed_failure_retained_and_corruption_rejected(self):
        ledger=Ledger(self.folder/'run',self.contract);unit=ledger.next_unit()['id'];ledger.open(unit)
        path=ledger.directory(unit)/'evidence.json';durable_new(path,dict(success=False))
        ledger.commit(unit,'FAILURE',dict(success=False),['evidence.json'])
        resumed=Ledger(self.folder/'run',self.contract)
        self.assertEqual(resumed.summary()['denominator'],36)
        self.assertEqual(resumed.summary()['counts']['FAILURE'],1)
        self.assertNotEqual(resumed.next_unit()['id'],unit)
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError,'evidence differs'):resumed.summary()

    def test_resume_refuses_scope_drift(self):
        Ledger(self.folder/'run',self.contract);changed=copy.deepcopy(self.contract)
        changed['development_roots'][0]+=100
        with self.assertRaisesRegex(ValueError,'Resume contract differs'):
            Ledger(self.folder/'run',changed)

    def test_reader_rejects_root_substitution(self):
        c=copy.deepcopy(self.contract);c['development_roots'][0]+=100;c['unit_order']=units(c)
        with self.assertRaisesRegex(ValueError,'scope.*differ'):validate(c,self.root,require_bound=False)

    def test_empty_audit_does_not_invent_results(self):
        from .formal_audit import audit
        result=audit(self.folder/'run',self.contract)
        self.assertFalse(result['scientific_complete'])
        self.assertEqual(result['independent_sample_size'],6)
        self.assertEqual(len(result['common_pairmask']),12)
        self.assertFalse(any(r['common_valid_pair'] for r in result['common_pairmask']))

    def test_native_budget_refuses_excess_before_call(self):
        from .formal_native import Calls
        events=[];calls=Calls(lambda k,v:events.append((k,v)))
        calls.reserve(live_controls=1000,live_physics=50000)
        with self.assertRaisesRegex(ValueError,'pre-call cap'):calls.reserve(live_controls=1)
        self.assertEqual(calls.charged['live_controls'],1000)
        self.assertEqual(calls.confirmed['live_controls'],0)

    def test_host_rejects_missing_and_duplicate_denominators(self):
        from .formal_host import verify_final
        rows=[dict(u,status='FAILURE') for u in units(self.contract)]
        audit=dict(denominator=36,independent_sample_size=6,rows=rows,scientific_complete=True,
                   counts=dict(SUCCESS=0,FAILURE=36,INVALID_INITIAL=0,UNKNOWN_OPEN_NO_REPLAY=0,NOT_RUN=0))
        final=dict(status='FORMAL36_COMPLETE',actual_optimizer_updates=0,audit=audit,
                   qualification=dict(status='FORMAL_NATIVE_CALLER_PREFIX_PASS'),
                   artifact=dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'))
        exit_receipt=dict(exit_code=0,stdout_closed=True)
        self.assertEqual(verify_final(final,exit_receipt,self.contract,{})['actual_optimizer_updates'],0)
        final['audit']['rows'][1]=dict(final['audit']['rows'][0])
        with self.assertRaisesRegex(ValueError,'duplicated'):verify_final(final,exit_receipt,self.contract,{})


if __name__=='__main__':unittest.main()
