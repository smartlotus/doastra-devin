"""Cold orchestration boundaries; environment installation is not simulated as acceptance."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from . import bootstrap
from .ledger import durable_new
from .models import sha


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime')
        self.addCleanup(tmp.cleanup);self.base=Path(tmp.name).resolve()
        self.own=self.base/'bootstrap.py';self.own.write_bytes(Path(bootstrap.__file__).read_bytes())
        def asset(name,value):
            p=self.base/name;durable_new(p,value)
            return dict(path=name,bytes=p.stat().st_size,sha256=sha(p))
        self.asset=asset
        blank=asset('blank.json',{})
        self.config=dict(source_sha256={'bootstrap.py':sha(self.own)},models={})
        self.config.update({k:blank for k in ('training','runtime_manifest','contract','qualification','native_manifest')})
        inputs={}
        for model in ('24_7101','96_7101','24_7102','96_7102'):
            provider=asset(model+'/provider.json',{})
            manifest=asset(model+'/manifest.json',dict(model_id=model,status='FINAL_5000_PROVIDER_VERIFIED',provider_ref_sha256=provider['sha256']))
            inputs[model]=dict(model_manifest=manifest,model_provider_ref=provider)
            self.config['models'][model]=dict(inputs[model],data_manifest=blank,config=blank,backbone=blank)
        self.plan=dict(status='FROZEN_EVAL_BOOTSTRAP',config=asset('CONFIG.json',self.config),
            environment_metadata=blank,environment_archive_metadata=blank,model_inputs=inputs,
            downloads=[],training_environment={},native_environment={})

    def call(self,env,get=None,stop=lambda:None):
        with patch.object(bootstrap,'__file__',str(self.own)):
            return bootstrap.prepare(self.base,self.plan,get or Mock(),stop,env)

    def test_missing_final_metadata_blocks_environment_get(self):
        (self.base/'96_7102/manifest.json').unlink();env=Mock()
        with self.assertRaises(FileNotFoundError):self.call(env)
        env.assert_not_called();self.assertFalse((self.base/'BOOTSTRAP.claim').exists())

    def test_stop_precedes_environment_install(self):
        env=Mock()
        with self.assertRaisesRegex(RuntimeError,'STOP'):
            self.call(env,stop=Mock(side_effect=RuntimeError('STOP')))
        env.assert_not_called()

    def test_returned_venv_used_only_after_validation(self):
        python=self.base/'joint_environment/venv/bin/python';env=Mock(return_value=(python,{}))
        def restored(base,directory,manifest,provider,shared,training,model_id,get):
            return self.config['models'][model_id]
        with patch('research.pusht_formal_eval_20261024.restore_model.restore',side_effect=restored) as models,patch.object(bootstrap,'validate') as validate:
            self.assertEqual(self.call(env),python)
            self.assertEqual(models.call_count,4);validate.assert_called_once_with(self.base,self.config)
        self.assertTrue((self.base/'BOOTSTRAP_READY.json').exists())

    def test_invalid_restored_bindings_never_mark_ready(self):
        env=Mock(return_value=(self.base/'venv/bin/python',{}))
        with patch('research.pusht_formal_eval_20261024.restore_model.restore',return_value={}):
            with self.assertRaisesRegex(ValueError,'Restored model differs'):self.call(env)
        self.assertFalse((self.base/'BOOTSTRAP_READY.json').exists())

    def test_prelauncher_failure_has_separate_context_bound_evidence(self):
        from .ledger import read
        self.asset('JOB_CONFIG.json',dict(task_id='test',endpoint='test',notebook_uuid='test',source_packet_sha256='a'*64))
        with patch.object(bootstrap,'execute',side_effect=RuntimeError('local fixture')):
            with self.assertRaises(RuntimeError):bootstrap.main(self.base,self.base/'plan.json')
        result=read(self.base/'BOOTSTRAP_ERROR.json')
        self.assertEqual(result['context']['task_id'],'test')
        self.assertFalse(result['process_exit_verified'])
        self.assertFalse((self.base/'FINAL.json').exists())
