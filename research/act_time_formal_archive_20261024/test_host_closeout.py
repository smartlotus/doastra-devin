import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from research.act_time_20261021.formal_ledger import durable_new
from . import host


class ExactCloseoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.run=Path(self.tmp.name)/'run';self.run.mkdir();self.private=Path(self.tmp.name)/'private';self.private.mkdir()
        self.execution=dict(endpoint='fixture',notebook_uuid='uuid',boot_id='boot')
        self.child=dict(pid=55,start_ticks=123,boot_id='boot')
        for name,value in [('COMPUTE_DISPATCH_INTENT.json',{}),('EXECUTION.json',self.execution),
                           ('BINDING.json',dict(endpoint='fixture',notebook_uuid='uuid')),
                           ('OUTER_CHILD.json',dict(execution=self.execution,child=self.child,process_group=55)),
                           ('OUTER_EXIT.json',dict(execution=self.execution,child=self.child,exit_code=0,stdout_closed=True)),
                           ('RAW_ACCEPTANCE.json',dict(execution=self.execution))]:
            durable_new(self.run/name,value)
        self.calls=[]
        class Runtime:
            def execute_code(inner,code,timeout):
                self.calls.append(('probe',code));return [{'output_type':'stream','text':'ACT_SUFFIX_ORIGINAL_BOOT_GROUP_EMPTY\n'}]
            def stop(inner):self.calls.append(('stop',))
        self.runtime=Runtime();self.adapters=SimpleNamespace(client=object(),closeout_runtime=lambda session:self.runtime)
        def original_proxy(api,owned,b,make):
            self.calls.append(('same_uuid_get',owned['notebook_uuid']));make('fresh_session')
        p=patch.object(host,'original_proxy',side_effect=original_proxy);p.start();self.addCleanup(p.stop)

    def test_fresh_same_uuid_precedes_positive_group_probe(self):
        self.assertTrue(host.confirm_closed({},self.run,self.private,self.adapters))
        self.assertEqual(self.calls[0],('same_uuid_get','uuid'))
        self.assertIn("'boot'",self.calls[1][1]);self.assertIn('==55',self.calls[1][1])
        self.assertEqual(self.calls[-1],('stop',))

    def test_unknown_scientific_failure_retains_original_vm(self):
        (self.run/'RAW_ACCEPTANCE.json').unlink()
        durable_new(self.run/'CLOUD_FAILURE.json',dict(self.execution,scientific_dispatch_attempted=True))
        self.assertFalse(host.confirm_closed({},self.run,self.private,self.adapters));self.assertEqual(self.calls,[])

    def test_missing_positive_marker_cannot_release(self):
        self.runtime.execute_code=lambda *args,**kwargs:[]
        with self.assertRaisesRegex(ValueError,'positively'):host.confirm_closed({},self.run,self.private,self.adapters)

    def test_changed_original_boot_refuses_before_kernel(self):
        p=self.run/'OUTER_CHILD.json';value=host.read(p);value['child']['boot_id']='other'
        import json
        p.write_text(json.dumps(value))
        with self.assertRaises(ValueError):host.confirm_closed({},self.run,self.private,self.adapters)
        self.assertEqual(self.calls,[])

    def test_no_child_requires_outer_supervisor_group_to_be_empty(self):
        (self.run/'OUTER_CHILD.json').unlink();(self.run/'OUTER_EXIT.json').unlink()
        (self.run/'RAW_ACCEPTANCE.json').unlink()
        durable_new(self.run/'OUTER_INTENT.json',dict(execution=self.execution,owner=self.child))
        durable_new(self.run/'OUTER_NOT_DISPATCHED.json',dict(execution=self.execution,
            child_created=False,status='STOP_BEFORE_CHILD'))
        self.assertTrue(host.confirm_closed({},self.run,self.private,self.adapters))
        self.assertEqual(self.calls[0],('same_uuid_get','uuid'));self.assertIn('==55',self.calls[1][1])
