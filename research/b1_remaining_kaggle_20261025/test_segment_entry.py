import unittest
from unittest.mock import patch
from .segment_entry import main


class EntryTests(unittest.TestCase):
    def test_missing_args_are_rejected_before_worker(self):
        with self.assertRaises(SystemExit):
            main([])

    @patch('research.b1_remaining_kaggle_20261025.segment_entry.execute')
    @patch('research.b1_remaining_kaggle_20261025.segment_entry.read')
    def test_entry_binds_exact_unit_and_runtime(self, read, execute):
        read.side_effect=[{'id':'u','fresh_initialization':True},]
        execute.return_value={'status':'UNIT_LOCAL_COMPLETE_PENDING_PROVIDER'}
        self.assertEqual(main(['--dataset','d','--output','o','--unit','u',
                               '--runtime-revision','a'*64,'--seconds','2400','--reserve','30']),0)
        kwargs=execute.call_args.kwargs
        self.assertEqual(kwargs['runtime_revision_sha256'],'a'*64)
        self.assertEqual(kwargs['seconds'],2400);self.assertIsNone(kwargs['predecessor'])


if __name__=='__main__':unittest.main()
