import json
from pathlib import Path
import unittest
from .replay import Ledger,enforce_plan,differences

ROOT=Path(__file__).resolve().parents[3]

class Tests(unittest.TestCase):
    def test_native_cap_keeps_new_and_prior_separate(self):
        ledger=Ledger();ledger.reserve(live_controls=942,live_physics=47100)
        with self.assertRaises(RuntimeError):ledger.reserve(live_controls=1)
        self.assertEqual(128+ledger.counts['live_controls'],1070)
    def test_draft_cannot_launch(self):
        with self.assertRaisesRegex(ValueError,'SUCCESSOR_NOT_FROZEN'):enforce_plan({'status':'DRAFT'})
    def test_actual_prefix_disjoint_complete_suffix(self):
        prefix=ROOT/'reports/project_status_20261028/act_contact_observe057/observe001/output/contact052/CONTACTS.jsonl'
        accepted=[(x['case'],x['t']) for x in map(json.loads,prefix.read_text(encoding='utf8').splitlines())]
        self.assertEqual(accepted,[(0,i) for i in range(127)])
        selected=[];all_rows=[]
        for case in [0,3,4,2,5,1]:
            p=ROOT/f'reports/project_status_20261028/act_feedback_deploy039/actual047/measurement/case{case:02}/STEPS.jsonl'
            rows=p.read_text(encoding='utf8').splitlines()
            all_rows.extend((case,i) for i in range(len(rows)))
            selected.extend((case,i) for i in range(127 if case==0 else 0,len(rows)))
        self.assertEqual(len(selected),942)
        self.assertFalse(set(accepted)&set(selected))
        self.assertEqual(set(accepted+selected),set(all_rows))
    def test_mismatch_retains_actual_and_expected(self):
        a={'block_xy':[0.,0.],'target_xy':[0.,0.],'dxy':0.,'integration':[1.]}
        b=dict(a,integration=[2.]);d=differences(a,b)
        self.assertEqual(d['actual'],a);self.assertEqual(d['expected'],b)

if __name__=='__main__':unittest.main()
