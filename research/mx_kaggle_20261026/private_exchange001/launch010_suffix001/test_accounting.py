import copy
import json
from pathlib import Path
import tempfile
import unittest
from research.act_time_mix_20261021.formal_v1.native import Ledger
from research.mx_kaggle_20261026.private_exchange001.launch010_suffix001.accounting import ledger_factory

ROOT=Path(__file__).resolve().parents[4]
A=json.loads((ROOT/'reports/mx_kaggle_20261026/private_exchange001/launch010_evidence_gap001/ROOT_ASSESSMENT.json').read_bytes())


def proposal():
    return dict(endpoint='fixture-only@suffix-test',units=A['prospective_units'],
        contract_sha256=A['contract_sha256'],new_native_caps=A['full18_worst_case_new_charges'],
        raw_ledger_gap_preserved=True,inherited_native_charged_derived=A['native_charged_derived'],
        inherited_elapsed_upper_s=A['conservative_cumulative_eval_elapsed_upper_s'],wall_seconds=120)


class AccountingTests(unittest.TestCase):
    def test_real_original_ledger_new_only_and_pending_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            ledger=ledger_factory(Ledger,A,proposal())(Path(td)/'ledger','fixture',lambda n:None)
            self.assertTrue(all(v==0 for v in ledger.used.values()))
            ledger.begin_unit(A['prospective_units'][0])
            ledger.reserve(live_controls=1,live_physics=50)
            result=ledger.cumulative_evidence()
            self.assertEqual(result['cumulative_native_charged_derived']['live_controls'],2428)
            self.assertIsNotNone(result['pending'])
            self.assertFalse(result['original009_ledger_restored'])
            self.assertIsNone(result['original009_elapsed_s'])
            raw=json.loads((Path(td)/'ledger/NATIVE_BUDGET.json').read_bytes())
            self.assertEqual(raw['charged']['live_controls'],1)

    def test_replay_and_existing_ledger_refused(self):
        cls=ledger_factory(Ledger,A,proposal())
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'ledger';ledger=cls(path,'fixture',lambda n:None)
            with self.assertRaises(ValueError):ledger.begin_unit(A['completed_units'][-1])
            with self.assertRaises(ValueError):cls(path,'fixture',lambda n:None)

    def test_cost_reset_cap_increase_and_old_identity_refused(self):
        for field,value in [('inherited_elapsed_upper_s',0),('endpoint',A['old_endpoint']),('wall_seconds',float('inf'))]:
            p=proposal();p[field]=value
            with self.assertRaises(ValueError):ledger_factory(Ledger,A,p)
        p=copy.deepcopy(proposal());p['new_native_caps']['live_controls']=A['native_residual_derived']['live_controls']+1
        with self.assertRaises(ValueError):ledger_factory(Ledger,A,p)


if __name__=='__main__':unittest.main()
