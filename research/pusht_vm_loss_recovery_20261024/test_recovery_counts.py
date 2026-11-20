import json
from pathlib import Path
import tempfile
import unittest
from .cloud_recovery import counts


class CountsTests(unittest.TestCase):
    def setUp(self):
        folder=Path(__file__).resolve().parents[2]/'.runtime/vm_loss_tests';folder.mkdir(parents=True,exist_ok=True)
        temp=tempfile.TemporaryDirectory(dir=folder);self.addCleanup(temp.cleanup);self.base=Path(temp.name)

    def put(self,name,value):
        path=self.base/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf8')

    def test_completed_science_and_physical_recovery_work_remain_distinct(self):
        self.put('ORIGINAL_FIRST_MODEL_VERIFIED.json',dict(step=5000))
        self.put('runs/qualification/QUALIFICATION.json',dict(actual_optimizer_updates=3))
        for model in ('96_7101','24_7102','96_7102'):
            value=dict(event='COMPLETE_FIXED_FINAL',step=5000)
            if model=='96_7101':value['new_optimizer_updates']=4750
            self.put('runs/'+model+'/STATUS.json',value)
        result=counts(self.base)
        self.assertEqual(result['proven_formal_updates'],20000)
        self.assertEqual(result['new_formal_optimizer_updates'],14750)
        self.assertEqual(result['proven_engineering_updates'],3)
        self.assertTrue(result['historical_uncommitted_compute_unknown'])
        self.assertFalse(result['uncommitted_compute_unknown'])

    def test_unclosed_current_child_remains_unknown(self):
        self.put('children/current/INTENT.json',{})
        self.assertTrue(counts(self.base)['uncommitted_compute_unknown'])

    def test_first_model_not_counted_before_provider_verification(self):
        self.assertEqual(counts(self.base)['proven_formal_updates'],0)
