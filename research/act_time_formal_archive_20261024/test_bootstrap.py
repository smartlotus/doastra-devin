import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import patch,Mock
from research.act_time_20261021.formal_ledger import durable_new
from . import bootstrap as module


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.input=self.base/'input.json';durable_new(self.input,{})
        self.plan=dict(contract={},namespace={},transport={},bounded_io={},expected_restored_contract={'sha256':'fixture'},
                       access_exchange={'required_validity_seconds':1200})
        self.execution=dict(notebook_uuid='fixture',initial_access_sha256='fixture')
        self.calls=[]
        self.store=Mock();self.store.put.return_value=dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',parent_id='fixture')
        self.boundary=Mock()
        transport=SimpleNamespace(ShortAuth=Mock(),DriveAPI=Mock(),Store=Mock(return_value=self.store))
        for name,kwargs in (
            ('preflight',{'return_value':{'contract':self.input}}),('sources',{'return_value':None}),('validate_vm',{'return_value':None}),
            ('asset',{'return_value':self.input}),('identity',{'return_value':{'namespace_parent_id':'fixture'}}),
            ('Boundary',{'return_value':self.boundary}),
            ('load',{'side_effect':[transport,SimpleNamespace(bounded=lambda seconds:nullcontext())]})):
            p=patch.object(module,name,**kwargs);p.start();self.addCleanup(p.stop)

    def test_failed_provider_probe_never_restores_or_binds(self):
        self.store.put.return_value={'tier':'UNCONFIRMED'}
        with patch.object(module,'prepare') as prepare,patch.object(module,'bind') as bind:
            with self.assertRaises(ValueError):module.execute(self.base,self.plan,self.execution)
            prepare.assert_not_called();bind.assert_not_called()
        self.assertFalse((self.base/'BOOTSTRAP_READY.json').exists())

    def test_failed_restore_cannot_handoff_or_dispatch(self):
        with patch.object(module,'prepare',side_effect=RuntimeError('fixture')),patch.object(module,'bind') as bind:
            with self.assertRaises(RuntimeError):module.execute(self.base,self.plan,self.execution)
            bind.assert_not_called();self.boundary.handoff.assert_not_called()
        self.assertFalse((self.base/'BOOTSTRAP_READY.json').exists())

    def test_success_hands_off_before_binding_and_only_marks_ready(self):
        self.boundary.handoff.side_effect=lambda:self.calls.append('handoff')
        def bind(*args):
            self.calls.append('bind');durable_new(self.base/'SCIENTIFIC_JOB.json',{'fixture':True});return {'fixture':True}
        with patch.object(module,'prepare',return_value={'python':'/fixture/python','environment':{}}),patch.object(module,'bind',side_effect=bind):
            result=module.execute(self.base,self.plan,self.execution)
        self.assertEqual(self.calls,['handoff','bind']);self.assertEqual(result,{'fixture':True})
        self.assertTrue((self.base/'BOOTSTRAP_READY.json').is_file())
