import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

from . import cloud_prepare as module


class PipelineTests(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[2]/'.runtime/mx_kaggle_20261025'
        self.temp=tempfile.TemporaryDirectory(dir=root);self.work=Path(self.temp.name)
        self.packet=self.work/'sealed';self.packet.mkdir();self.package=self.work/'package';self.package.mkdir()
        self.mounts={k:str(self.work/k) for k in module.MOUNTS};self.plan_sha='1'*64
        (self.package/'MX_ENVIRONMENT.json').write_text(json.dumps({'files':{'MX_TRAINING_TAR_LAYOUT.json':{'sha256':'2'*64}}}))
        (self.package/'MX_CONTRACT.json').write_text(json.dumps({'data_provider':{'path':'provider.json'}}))
        (self.package/'provider.json').write_text(json.dumps({'artifact':{'bytes':10,'sha256':'3'*64}}))
        self.restored=dict(python='/locked/venv/bin/python',child_environment={'MUJOCO_GL':'osmesa','PYOPENGL_PLATFORM':'osmesa'})
        self.events=[];self.stopped=False
        self.patches=[patch.object(module,'copy_packet',side_effect=self.copied),
            patch.object(module.expanded_archive,'rebuild',side_effect=lambda *a:self.events.append('rebuild')),
            patch.object(module.environment,'restore',side_effect=self.restore),
            patch('research.pusht_act_pool_20261021.portable_unit.manifest.stage',side_effect=self.stage),
            patch.object(module.subprocess,'run',side_effect=self.command)]
        for p in self.patches:p.start()

    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()

    def copied(self,*args):self.events.append('copy');return self.package
    def restore(self,*args,**kwargs):
        self.events.append('restore');self.assertEqual(kwargs['expected_plan_sha'],self.plan_sha)
        return self.restored
    def stage(self,archive,digest,destination,**kw):
        self.events.append('stage');self.assertEqual(archive,self.mounts['data_archive'])
        self.assertEqual(digest,'3'*64);destination.mkdir()
    def command(self,argv,**kw):
        self.events.append('reader')
        self.assertEqual(argv[:4],['/locked/venv/bin/python','-B','-m','research.mx_kaggle_20261025.mounted_inputs'])
        self.assertEqual(kw['cwd'],self.package);self.assertEqual(kw['env']['PYTHONPATH'],str(self.package))
        self.assertEqual(kw['env']['MUJOCO_GL'],'osmesa')
        self.assertEqual(argv[argv.index('--plan-sha')+1],self.plan_sha)
        (self.package/'MX_MOUNTED_READY.json').write_text(json.dumps(dict(
            status='MX_MOUNTED_INPUTS_READY_NO_MODEL_OR_NATIVE_EXECUTION',environment_plan_sha256=self.plan_sha,
            contract_sha256=module.environment.CONTRACT_SHA)))
        return Mock(returncode=0)
    def stop(self):
        if self.stopped:raise RuntimeError('STOP')

    def test_locked_reader_follows_all_input_phases(self):
        result=module.pipeline(self.packet,self.plan_sha,self.work,self.mounts,self.stop)
        self.assertEqual(self.events,['copy','rebuild','restore','stage','reader'])
        self.assertFalse(result['formal_execution_admitted']);self.assertFalse(result['provider_release_verified'])
        self.assertTrue((self.work/'PREPARED_INPUTS.json').exists())

    def test_stop_after_reconstruction_prevents_installation(self):
        def rebuilt(*args):self.events.append('rebuild');self.stopped=True
        with patch.object(module.expanded_archive,'rebuild',side_effect=rebuilt):
            with self.assertRaisesRegex(RuntimeError,'STOP'):module.pipeline(self.packet,self.plan_sha,self.work,self.mounts,self.stop)
        self.assertEqual(self.events,['copy','rebuild']);self.assertFalse((self.work/'PREPARED_INPUTS.json').exists())

    def test_reader_failure_keeps_unaccepted_stage(self):
        with patch.object(module.subprocess,'run',return_value=Mock(returncode=2)):
            with self.assertRaises(RuntimeError):module.pipeline(self.packet,self.plan_sha,self.work,self.mounts,self.stop)
        self.assertTrue((self.work/'dataset_stage').exists());self.assertFalse((self.work/'PREPARED_INPUTS.json').exists())

    def test_late_stop_rejects_reader_success(self):
        def late(argv,**kw):
            result=self.command(argv,**kw);self.stopped=True;return result
        with patch.object(module.subprocess,'run',side_effect=late):
            with self.assertRaisesRegex(RuntimeError,'STOP'):module.pipeline(self.packet,self.plan_sha,self.work,self.mounts,self.stop)
        self.assertTrue((self.package/'MX_MOUNTED_READY.json').exists())
        self.assertFalse((self.work/'PREPARED_INPUTS.json').exists())

    def test_missing_mount_rejected_before_copy(self):
        mounts=dict(self.mounts);del mounts['descriptor']
        with self.assertRaises(ValueError):module.pipeline(self.packet,self.plan_sha,self.work,mounts,self.stop)
        self.assertEqual(self.events,[])


if __name__=='__main__':unittest.main()
