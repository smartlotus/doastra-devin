import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from . import cloud_entry as module
from research.act_time_20261021.formal_contract import file_sha,read
from research.act_time_20261021.formal_ledger import durable_new


class ScientificDispatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name);self.execution=dict(endpoint='fixture',notebook_uuid='fixture',execution_owner_thread='executor')
        durable_new(self.base/'EXECUTION.json',self.execution)
        durable_new(self.base/'COLD_PLAN.json',dict(scientific_owner_thread='historical',expected_restored_contract={'sha256':'a'*64}))
        for name in ('validate_vm','identity'):
            p=patch.object(module,name,return_value={'pid':123});p.start();self.addCleanup(p.stop)

    def ready(self):
        venv=self.base/'joint_environment/venv'
        (venv/'bin').mkdir(parents=True)
        (venv/'bin/python').write_text('fixture')
        (venv/'pyvenv.cfg').write_text('fixture')
        durable_new(self.base/'SCIENTIFIC_JOB.json',{'fixture':True})
        durable_new(self.base/'BOOTSTRAP_READY.json',dict(execution=self.execution,
            job_sha256=file_sha(self.base/'SCIENTIFIC_JOB.json'),python=str(venv/'bin/python'),
            environment=dict(status='JOINT_OFFLINE_ENVIRONMENT_RESTORED_NOT_NATIVE_QUALIFIED',versions={'nested':'receipt'})))
        return dict(output=str(self.base/'formal_run'))

    def test_other_interpreter_rejected_before_dispatch(self):
        job=self.ready()
        with patch.object(module,'execute',return_value=job),patch.object(module,'restored_python',wraps=module.restored_python),patch.object(module,'dispatch') as started:
            ready=read(self.base/'BOOTSTRAP_READY.json');ready['python']='/usr/bin/python3'
            import json
            (self.base/'BOOTSTRAP_READY.json').write_text(json.dumps(ready))
            with self.assertRaisesRegex(ValueError,'entrypoint'):module.run(self.base)
            started.assert_not_called()
        self.assertFalse(read(self.base/'CLOUD_FAILURE.json')['scientific_dispatch_attempted'])

    def test_missing_venv_configuration_rejected(self):
        self.ready()
        (self.base/'joint_environment/venv/pyvenv.cfg').unlink()
        with self.assertRaisesRegex(ValueError,'missing'):
            module.restored_python(self.base,self.base/'joint_environment/venv/bin/python')

    def test_failed_cold_restore_never_dispatches_science(self):
        with patch.object(module,'execute',side_effect=ValueError('fixture')),patch.object(module,'dispatch') as dispatch:
            with self.assertRaises(ValueError):module.run(self.base)
            dispatch.assert_not_called()
        self.assertFalse(read(self.base/'CLOUD_FAILURE.json')['scientific_dispatch_attempted'])

    def test_closed_child_without_final_is_unknown_and_not_success(self):
        job=self.ready()
        def dispatch(argv,cwd,env,base,output):
            self.assertEqual(argv[0],str(self.base/'joint_environment/venv/bin/python'))
            self.assertTrue(all(isinstance(v,str) for v in env.values()))
            self.assertIn('research.act_time_20261021.formal_job',argv)
            durable_new(base/'WORKER_EXIT.json',dict(child={'pid':123},exit_code=2,stdout_closed=True))
            return {'pid':123},2
        with patch.object(module,'execute',return_value=job),patch.object(module,'dispatch',side_effect=dispatch) as started:
            self.assertEqual(module.run(self.base),2);self.assertEqual(started.call_count,1)
        result=read(self.base/'CLOUD_FINAL.json')
        self.assertEqual(result['status'],'SCIENTIFIC_EXIT_WITHOUT_FINAL')
        self.assertEqual(result['owner_thread'],'historical')
        self.assertEqual(result['contract_sha256'],'a'*64)

    def test_ambiguous_dispatch_preserves_failure_without_retry(self):
        job=self.ready()
        with patch.object(module,'execute',return_value=job),patch.object(module,'dispatch',side_effect=RuntimeError('uncertain')) as started:
            with self.assertRaises(RuntimeError):module.run(self.base)
            self.assertEqual(started.call_count,1)
        result=read(self.base/'CLOUD_FAILURE.json')
        self.assertTrue(result['scientific_dispatch_attempted']);self.assertFalse(result['automatic_replay'])

    def test_foreign_final_is_rejected_instead_of_relabelled(self):
        job=self.ready()
        durable_new(self.base/'formal_run/attempts/attempt001/FINAL.json',dict(status='FORMAL36_COMPLETE',
            endpoint='foreign',notebook_uuid='fixture',contract_sha256='a'*64))
        with patch.object(module,'execute',return_value=job),patch.object(module,'dispatch',return_value=({'pid':123},0)):
            with self.assertRaisesRegex(ValueError,'another run'):module.run(self.base)
        self.assertFalse((self.base/'CLOUD_FINAL.json').exists())

    def test_normal_scientific_pause_closes_outer_without_claiming_complete(self):
        job=self.ready()
        durable_new(self.base/'formal_run/attempts/attempt001/FINAL.json',dict(status='PAUSED_AT_UNIT_BOUNDARY',
            endpoint='fixture',notebook_uuid='fixture',contract_sha256='a'*64,actual_optimizer_updates=0))
        durable_new(self.base/'WORKER_EXIT.json',dict(child={'pid':123},exit_code=0,stdout_closed=True))
        with patch.object(module,'execute',return_value=job),patch.object(module,'dispatch',return_value=({'pid':123},0)):
            self.assertEqual(module.run(self.base),0)
        self.assertEqual(read(self.base/'CLOUD_FINAL.json')['status'],'PAUSED_AT_UNIT_BOUNDARY')
        self.assertFalse((self.base/'CLOUD_FAILURE.json').exists())
