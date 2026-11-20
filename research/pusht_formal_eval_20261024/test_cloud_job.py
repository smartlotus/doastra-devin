import unittest
from unittest.mock import patch
from . import test_ledger
from .ledger import Ledger,durable_new,read
from .cloud_job import main


class CloudJobTests(unittest.TestCase):
    def setUp(self):
        fixture=test_ledger.LedgerTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        self.base=fixture.folder.parent/'cloud';self.base.mkdir();self.contract=fixture.contract
        durable_new(self.base/'JOB_CONFIG.json',dict(task_id='fixture',endpoint='fixture',notebook_uuid='fixture',source_packet_sha256='a'*64))
        durable_new(self.base/'CONFIG.json',dict(output='work'))
        Ledger(self.base/'work/evaluation',self.contract)
        self.owner=dict(pid=99,creation_epoch=1)
    def fake_dispatch(self,*args,**kwargs):
        durable_new(self.base/'WORKER_EXIT.json',dict(child=self.owner,exit_code=0,stdout_closed=True))
        durable_new(self.base/'work/loads'/('a'*32)/'RESULT.json',dict(status='PAUSED_BEFORE_WORK'))
        return self.owner,0
    def test_current_clean_pause_reconciles_384_not_run(self):
        with patch('research.pusht_formal_eval_20261024.cloud_job.dispatch',side_effect=self.fake_dispatch):result=main(self.base)
        self.assertEqual(result['status'],'PAUSED_AT_EPISODE_BOUNDARY')
        self.assertEqual(result['counts']['NOT_RUN'],384)
    def test_stale_worker_result_does_not_prove_new_exit(self):
        durable_new(self.base/'work/loads'/('b'*32)/'RESULT.json',dict(status='COMPLETE_FIXED384'))
        with patch('research.pusht_formal_eval_20261024.cloud_job.dispatch',return_value=(self.owner,0)):result=main(self.base)
        self.assertEqual(result['status'],'FAILED_OR_UNKNOWN');self.assertIsNone(result['counts'])
    def test_nonzero_exit_never_marks_complete(self):
        with patch('research.pusht_formal_eval_20261024.cloud_job.dispatch',return_value=(self.owner,7)):result=main(self.base)
        self.assertEqual(result['status'],'FAILED_OR_UNKNOWN')


if __name__=='__main__':unittest.main()
