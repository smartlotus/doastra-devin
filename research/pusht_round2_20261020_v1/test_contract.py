"""CPU-only regressions for reservation integrity and fixed dose selection."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from .support import NativeBudget, read, caps
from .worker import select


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary_root=Path(__file__).resolve().parents[2]/'.runtime/pusht_round2_20261020_v1/cpu_tests'
        self.temporary_root.mkdir(parents=True,exist_ok=True)
        self.capacity=patch('research.pusht_round2_20261020_v1.support.shutil.disk_usage',
                            return_value=SimpleNamespace(free=200*1024**3))
        self.capacity.start();self.addCleanup(self.capacity.stop)

    def test_complete_native_reconciliation(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as directory:
            b=NativeBudget(Path(directory)/'unit',{},30,[])
            b.begin_unit('new-root');b.charge('model_constructors')
            b.reserve(live_controls=1,live_physics=50)
            b.confirm_call('live_controls');b.confirm_call('live_physics',50)
            b.completed_physics['live']=50
            b.commit(dict(live_controls=1,live_physics=50))
            self.assertEqual(b.audit()['fields'],22)

    def test_incomplete_call_remains_charged_pending(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as directory:
            b=NativeBudget(Path(directory)/'unit',{},30,[])
            b.reserve(live_controls=1,live_physics=50)
            b.confirm_call('live_physics',3)
            with self.assertRaises(ValueError):b.commit(dict(live_controls=1,live_physics=50))
            persisted=read(b.run/'NATIVE_BUDGET.json')
            self.assertEqual(persisted['charged']['live_physics'],50)
            self.assertIsNotNone(persisted['pending'])
            with self.assertRaises(FileExistsError):NativeBudget(b.run,{},30,[])

    def test_exact_nested_condition_balanced_selection(self):
        rows=[dict(root=i,initial_fingerprint=str(i),status='QUALIFIED',source_contract='same',
                   condition='home' if i%2==0 else 'target_x_p030') for i in range(128)]
        rows[0]['status']='UNKNOWN'
        selected=select(rows)
        self.assertEqual(len(selected['large_roots']),96)
        self.assertEqual(len(selected['small_roots']),24)
        self.assertTrue(set(selected['small_roots'])<=set(selected['large_roots']))
        self.assertNotIn(0,selected['large_roots'])
        self.assertEqual(selected['small_roots'][:12],list(range(2,26,2)))

    def test_missing_condition_is_not_silently_reduced(self):
        self.assertIsNone(select([dict(root=i,status='QUALIFIED',condition='home') for i in range(96)]))
        self.assertEqual(caps()['optimizer_updates'],0)
        self.assertEqual(caps()['trial_physics'],1250000)


if __name__=='__main__':unittest.main()
