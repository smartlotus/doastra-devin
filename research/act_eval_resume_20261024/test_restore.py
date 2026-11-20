import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from .restore import restore,validate_plan
from research.pusht_formal_eval_20261024.ledger import read

ROOT=Path(__file__).resolve().parents[2]


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.target=Path(self.tmp.name)/'evaluation'
        self.plan=read(ROOT/'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json')
        self.reader=Mock()

    def test_real_plan_accepts_only_frozen_completed_prefix(self):
        validate_plan(ROOT,self.plan)
        bad=copy.deepcopy(self.plan);bad['completed_units']=bad['completed_units'][1:]
        with self.assertRaisesRegex(ValueError,'prefix'):validate_plan(ROOT,bad)

    def test_missing_completed_unit_cannot_trigger_model_or_download(self):
        self.plan['completed_units'].pop()
        with self.assertRaises(ValueError):restore(ROOT,self.plan,self.target,self.reader)
        self.reader.verify_bytes.assert_not_called();self.assertFalse(self.target.exists())

    def test_existing_evaluation_never_overwritten(self):
        self.target.mkdir();marker=self.target/'existing';marker.write_bytes(b'preserve')
        with self.assertRaises(FileExistsError):restore(ROOT,self.plan,self.target,self.reader)
        self.assertEqual(marker.read_bytes(),b'preserve');self.reader.verify_bytes.assert_not_called()

    def test_unverified_archive_cannot_publish_evaluation(self):
        def damaged(file_id,sha,size,output):output.write(b'bad');return size
        self.reader.verify_bytes.side_effect=damaged
        with self.assertRaisesRegex(ValueError,'archive bytes'):restore(ROOT,self.plan,self.target,self.reader)
        self.assertFalse(self.target.exists())
        self.assertTrue(self.target.with_name('evaluation.restore-pending').exists())

    def test_interrupted_restore_is_not_silently_reentered(self):
        self.target.with_name('evaluation.restore-pending').mkdir()
        with self.assertRaises(FileExistsError):restore(ROOT,self.plan,self.target,self.reader)
        self.reader.verify_bytes.assert_not_called()
