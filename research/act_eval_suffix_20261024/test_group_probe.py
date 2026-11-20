import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from .group_probe import confirm_failure,recheck_failure,MARKER,command
from research.pusht_formal_eval_20261024.ledger import durable_new,read


class GroupProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.run=Path(self.tmp.name)/'run';self.run.mkdir()
        self.private=Path(self.tmp.name)/'private';self.private.mkdir()
        self.context=dict(task_id='suffix',endpoint='endpoint',notebook_uuid='uuid',source_packet_sha256='sha')
        self.child=dict(pid=123,start_ticks=456,boot_id='boot')
        self.binding=dict(scope='suffix',source_packet_sha256='sha')
        for name,value in {
            'OUTER_CHILD.json':dict(context=self.context,child=self.child,process_group=123),
            'OUTER_EXIT.json':dict(context=self.context,child=self.child,exit_code=1,stdout_closed=True),
            'BOOTSTRAP_ERROR.json':dict(context=self.context,bootstrap=self.child,status='BOOTSTRAP_FAILED_BEFORE_LAUNCHER'),
            'BINDING.json':dict(endpoint='endpoint',notebook_uuid='uuid'),
            'COMPUTE_DISPATCH_INTENT.json':dict(context=self.context),
        }.items():durable_new(self.run/name,value)

    def test_positive_marker_then_fresh_exact_proof(self):
        code=command(self.child);compile(code,'probe','exec')
        self.assertIn('os.getpgid',code)
        runtime=SimpleNamespace(execute_code=lambda *a,**k:[dict(output_type='stream',text=MARKER+'\n')])
        confirm_failure(runtime,self.context,self.run,self.private)
        self.assertTrue(recheck_failure(self.run,self.binding))
        epoch=read(self.run/'FAILURE_GROUP_PROBE.json')['observed_epoch']
        with patch('research.act_eval_suffix_20261024.group_probe.time.time',return_value=epoch+121):
            with self.assertRaises(ValueError):recheck_failure(self.run,self.binding)

    def test_missing_or_embedded_marker_does_not_allow_release(self):
        runtime=SimpleNamespace(execute_code=lambda *a,**k:[dict(output_type='stream',text='not '+MARKER)])
        with self.assertRaises(ValueError):confirm_failure(runtime,self.context,self.run,self.private)
        self.assertFalse((self.run/'FAILED_BOOTSTRAP_SAFE.json').exists())

    def test_wrong_bootstrap_identity_never_probes_kernel(self):
        p=self.run/'BOOTSTRAP_ERROR.json';value=read(p);value['bootstrap']=dict(self.child,pid=999)
        import json
        p.write_text(json.dumps(value))
        runtime=SimpleNamespace(execute_code=lambda *a,**k:self.fail('must not probe'))
        with self.assertRaises(ValueError):confirm_failure(runtime,self.context,self.run,self.private)
