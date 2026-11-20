"""Check scientific cadence and no warmstart across original remaining models."""
import copy
from pathlib import Path
import unittest
from research.pusht_formal_act_20261024.portable_unit.manifest import read
from .segment_schedule import build,ORDER


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[2]
        cls.contract=read(root/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
        cls.prefix=read(root/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')

    def test_every_original_validation_and_initial_provider_boundary(self):
        schedule=build(self.contract,self.prefix)
        self.assertEqual(sum(r['optimizer_updates'] for r in schedule['units']),40000)
        for model in ORDER:
            rows=[r for r in schedule['units'] if r['model']==model]
            self.assertEqual([r['end_step'] for r in rows],list(range(0,10001,1000)))
            self.assertEqual(rows[0]['kind'],'INITIALIZE_VALIDATE_SAVE')
            self.assertIsNone(rows[0]['restore_from'])
            for a,b in zip(rows,rows[1:]):
                self.assertEqual(b['restore_from'],a['id'])
                self.assertEqual(b['start_step'],a['end_step'])
                self.assertEqual(b['required_history_before'],a['required_history_after'])

    def test_fresh_model_never_warmstarts_previous_model(self):
        units=build(self.contract,self.prefix)['units']
        for index in (11,22,33):
            self.assertIsNone(units[index]['predecessor'])
            self.assertIsNone(units[index]['restore_from'])
            self.assertTrue(units[index]['fresh_initialization'])
            self.assertEqual(units[index]['optimizer_updates'],0)

    def test_changed_scope_and_completed_work_are_rejected(self):
        for key,value in [('remaining_models',list(reversed(ORDER))),
                          ('remaining_formal_updates',50000),('new_run_optimizer_updates',1)]:
            prefix=copy.deepcopy(self.prefix);prefix[key]=value
            with self.assertRaises(ValueError):build(self.contract,prefix)
        contract=copy.deepcopy(self.contract);contract['experiment']['seeds']=[1]
        with self.assertRaises(ValueError):build(contract,self.prefix)


if __name__=='__main__':unittest.main()
