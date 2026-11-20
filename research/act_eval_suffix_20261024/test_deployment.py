import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from . import deployment
from .test_continuation import ROOT
from research.pusht_formal_eval_20261024.ledger import durable_new,file_sha,read


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name);hashes={}
        for name in deployment.MODULES:
            relative='research/act_eval_suffix_20261024/'+name+'.py'
            path=self.base/relative;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes((ROOT/relative).read_bytes());hashes[relative]=file_sha(path)
        self.config=dict(status='FROZEN_EVAL_DEPLOYMENT',source_sha256=hashes)
        durable_new(self.base/'CONFIG.json',self.config)
        durable_new(self.base/'BOOTSTRAP_PLAN.json',dict(config=dict(path='CONFIG.json',bytes=(self.base/'CONFIG.json').stat().st_size,sha256=file_sha(self.base/'CONFIG.json'))))
        durable_new(self.base/'JOB_CONFIG.json',dict(notebook_uuid='11111111-1111-4111-8111-111111111111'))
        self.identity=dict(notebook_uuid='11111111-1111-4111-8111-111111111111',boot_id='22222222-2222-4222-8222-222222222222')

    def test_separate_deployed_config_preserves_original_and_is_one_shot(self):
        original=(self.base/'CONFIG.json').read_bytes()
        with patch.object(deployment,'identity',return_value=self.identity):
            value=deployment.bind(self.base);deployment.validate(self.base,value)
            with self.assertRaises(FileExistsError):deployment.bind(self.base)
        self.assertEqual((self.base/'CONFIG.json').read_bytes(),original)

    def test_changed_vm_or_runtime_job_rejected(self):
        with patch.object(deployment,'identity',return_value=self.identity):value=deployment.bind(self.base)
        with patch.object(deployment,'identity',return_value=dict(self.identity,boot_id='33333333-3333-4333-8333-333333333333')):
            with self.assertRaises(ValueError):deployment.validate(self.base,value)
        (self.base/'JOB_CONFIG.json').write_text(json.dumps(dict(notebook_uuid=self.identity['notebook_uuid'],changed=True)))
        with patch.object(deployment,'identity',return_value=self.identity):
            with self.assertRaises(ValueError):deployment.validate(self.base,value)

    def test_changed_executing_module_rejected_before_binding(self):
        (self.base/'research/act_eval_suffix_20261024/cloud_job.py').write_text('changed')
        with patch.object(deployment,'identity',return_value=self.identity):
            with self.assertRaises(ValueError):deployment.bind(self.base)
        self.assertFalse((self.base/'CONFIG_DEPLOYED.json').exists())

    def test_interrupted_binding_does_not_overwrite_deployed_file(self):
        durable_new(self.base/'CONFIG_DEPLOYED.json',{'partial':'preserve'})
        with patch.object(deployment,'identity',return_value=self.identity):
            with self.assertRaises(FileExistsError):deployment.bind(self.base)
        self.assertEqual(read(self.base/'CONFIG_DEPLOYED.json'),{'partial':'preserve'})
