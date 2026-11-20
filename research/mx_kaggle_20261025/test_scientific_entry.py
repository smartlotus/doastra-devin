import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import scientific_entry as module


class EntryTests(unittest.TestCase):
    def setUp(self):
        base=Path(__file__).resolve().parents[2]/'.runtime/mx_kaggle_20261025'
        self.temp=tempfile.TemporaryDirectory(dir=base);self.work=Path(self.temp.name).resolve()
        self.package=self.work/'package';self.package.mkdir();(self.work/'control').mkdir()
        self.python=self.work/'joint_environment/venv/bin/python';self.plan='1'*64
        self.ready={'status':'ready fixture'}
        self.prepared=dict(status='MX_CLOUD_PREPARATION_READY_PREFIX_REQUIRED',
            environment_plan_sha256=self.plan,package=str(self.package),inputs=self.ready,
            environment=dict(status='MX_JOINT_ENVIRONMENT_RESTORED_NATIVE_PREFIX_REQUIRED',
                contract_sha256=module.environment.CONTRACT_SHA,python=str(self.python),
                child_environment=module.environment.CHILD_ENV))
        self.execution=dict(status='PREPARATION_EXITED',returncode=0,group_closed=True)
        self.final=dict(status='MX_CLOUD_INPUTS_PREPARED',prepared=self.prepared,execution=self.execution)
        self.save('CLOUD_PREPARATION_FINAL.json',self.final);self.save('PREPARED_INPUTS.json',self.prepared)
        self.save('control/EXIT.json',self.execution);self.save('control/GROUP_CLOSED.json',{'live_group_members':[]})
        self.save('package/MX_MOUNTED_READY.json',self.ready)
        self.save('package/MX_ENVIRONMENT.json',{'files':{module.SELF:{'sha256':module.environment.sha(Path(module.__file__))}}})
        self.config=dict(package_root=str(self.package),contract_path='MX_CONTRACT.json',
            contract_sha256=module.environment.CONTRACT_SHA,run_root=str(self.work/'run'))
        self.save('JOB_CONFIG.json',self.config);self.config_path=self.work/'JOB_CONFIG.json'
        self.config_sha=module.environment.sha(self.config_path)
        self.args=(self.work,self.plan,self.config_path,self.config_sha)
        self.verify=patch.object(module.environment,'verify_packet');self.verify.start()

    def tearDown(self):self.verify.stop();self.temp.cleanup()
    def save(self,name,value):(self.work/name).write_text(json.dumps(value),encoding='utf8')

    def test_command_keeps_locked_python_and_child_environment(self):
        result=module.command(*self.args)
        self.assertEqual(result['argv'][0],str(self.python));self.assertEqual(result['cwd'],str(self.package))
        self.assertEqual(result['env']['MUJOCO_GL'],'osmesa')
        self.assertEqual(result['argv'][-1],self.config_sha)

    def test_incomplete_or_wrong_plan_cannot_build_command(self):
        for key,value in [('status','MX_CLOUD_INPUTS_INCOMPLETE'),('prepared',dict(self.prepared,package='wrong'))]:
            with self.subTest(key=key):
                bad=dict(self.final);bad[key]=value;self.save('CLOUD_PREPARATION_FINAL.json',bad)
                with self.assertRaises(ValueError):module.command(*self.args)
        self.save('CLOUD_PREPARATION_FINAL.json',self.final)
        with self.assertRaises(ValueError):module.command(self.work,'2'*64,self.config_path,self.config_sha)

    def test_raw_closeout_and_config_changes_are_rejected(self):
        self.save('control/GROUP_CLOSED.json',{'live_group_members':[123]})
        with self.assertRaises(ValueError):module.command(*self.args)
        self.save('control/GROUP_CLOSED.json',{'live_group_members':[]})
        self.save('JOB_CONFIG.json',dict(self.config,run_root='changed'))
        with self.assertRaises(ValueError):module.command(*self.args)

    def test_stop_at_either_boundary_prevents_entry(self):
        (self.work/'run').mkdir()
        for path in (self.work/'STOP',self.work/'run/STOP'):
            path.touch()
            with self.assertRaisesRegex(RuntimeError,'STOP'):module.command(*self.args)
            path.unlink()

    def test_system_python_cannot_invoke_job(self):
        with patch.object(module.environment,'require_runtime'),patch.object(module.mounted_inputs,'bind') as bind:
            with self.assertRaisesRegex(ValueError,'locked venv'):module.execute(*self.args)
            bind.assert_not_called()

    def test_canonical_binding_precedes_unmodified_original_job(self):
        from research.act_time_mix_20261021.formal_v1 import job
        events=[];result={'status':'PAUSED_AT_EPISODE_BOUNDARY'}
        def bound(*args):events.append(('bind',args))
        def called(config):events.append(('job',config));return result
        with patch.object(module.environment,'require_runtime'),patch.object(module.sys,'executable',str(self.python)),\
                patch.object(module.sys,'prefix',str(self.python.parent.parent)),\
                patch.dict(module.os.environ,module.environment.CHILD_ENV),\
                patch.object(module.mounted_inputs,'bind',side_effect=bound),\
                patch.object(job,'__file__',str(self.package/module.JOB)),patch.object(job,'execute',side_effect=called):
            self.assertIs(module.execute(*self.args),result)
        self.assertEqual([x[0] for x in events],['bind','job'])
        self.assertEqual(events[0][1],(self.package,self.plan));self.assertEqual(events[1][1],self.config_path)


if __name__=='__main__':unittest.main()
