import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from . import cold_prepare as module


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.plan={'scientific_owner_thread':'historical'}
        p=self.root/'fixture.json';p.write_text('{}')
        self.paths={k:p for k in ('contract','environment_metadata','environment_archive_metadata','dataset_provider')}
        pre=patch.object(module,'preflight',return_value=self.paths);pre.start();self.addCleanup(pre.stop)
        self.plan.update(training_environment={},native_environment={})

    def test_environment_then_exact_assets_without_worker_dispatch(self):
        calls=[]
        def env(*args):calls.append('environment');return self.root/'venv/python',{'status':'fixture'}
        def assets(*args):calls.append('assets');return {'contract_path':'CONTRACT_RESTORED.json','contract_sha256':'fixture'}
        with patch.object(module,'restore_environment',side_effect=env),patch.object(module,'restore_assets',side_effect=assets):
            r=module.prepare(self.root,self.plan,None,None,None,lambda:None)
            self.assertEqual(calls,['environment','assets'])
            self.assertEqual(r['scientific_owner_thread'],'historical')
            self.assertEqual(r['execution_owner_thread'],module.EXECUTOR)
            self.assertEqual(r['native_calls'],0)
            with self.assertRaises(FileExistsError):module.prepare(self.root,self.plan,None,None,None,lambda:None)

    def test_failed_environment_never_marks_assets_ready(self):
        with patch.object(module,'restore_environment',side_effect=RuntimeError('fixture')),patch.object(module,'restore_assets') as assets:
            with self.assertRaises(RuntimeError):module.prepare(self.root,self.plan,None,None,None,lambda:None)
            assets.assert_not_called()
        self.assertFalse((self.root/'COLD_READY.json').exists())

    def test_stop_after_environment_does_not_start_asset_download(self):
        calls=[]
        def stop():
            calls.append(1)
            if len(calls)==2:raise RuntimeError('STOP')
        with patch.object(module,'restore_environment',return_value=('python',{})),patch.object(module,'restore_assets') as assets:
            with self.assertRaises(RuntimeError):module.prepare(self.root,self.plan,None,None,None,stop)
            assets.assert_not_called()
