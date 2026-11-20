import unittest
from .failure_closeout import audit


class FailureTests(unittest.TestCase):
    def setUp(self):
        self.context=dict(notebook_uuid='fixture-uuid',endpoint='fixture-endpoint')
        self.child=dict(pid=123,start_ticks=456,boot_id='fixture-boot')
        self.outer=dict(context=self.context,child=self.child,process_group=123)
        self.ended=dict(self.outer,exit_code=1,stdout_closed=True)
        self.error=dict(context=self.context,bootstrap=self.child,status='BOOTSTRAP_FAILED_BEFORE_LAUNCHER')
        self.probe=dict(self.outer,boot_id='fixture-boot',group_empty=True,same_uuid_get_confirmed=True)

    def check(self):
        return audit(self.context,self.outer,self.ended,self.error,self.probe)

    def test_closed_failure_is_not_scientific_success(self):
        result=self.check()
        self.assertEqual(result['model_calls'],0)
        self.assertFalse(result['actual_release_confirmed'])

    def test_no_release_from_exit_alone_or_wrong_boot(self):
        for key,value in [('group_empty',False),('same_uuid_get_confirmed',False),('boot_id','other')]:
            original=self.probe[key];self.probe[key]=value
            with self.assertRaises(ValueError):self.check()
            self.probe[key]=original

    def test_late_failure_or_success_exit_not_cold_failure(self):
        self.error['status']='WORKER_FAILED'
        with self.assertRaises(ValueError):self.check()
        self.error['status']='BOOTSTRAP_FAILED_BEFORE_LAUNCHER';self.ended['exit_code']=0
        with self.assertRaises(ValueError):self.check()
