import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest

from . import bounded, execute, environment


class ExecuteTests(unittest.TestCase):
    def test_incompatible_runtime_does_not_create_operation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);work=root/'work'
            with patch.object(execute,'sources'),patch.object(environment,'require_runtime',side_effect=ValueError('ABI')):
                with self.assertRaisesRegex(ValueError,'ABI'):
                    execute.execute(root/'packet','a'*64,work,'training.tar','native.tar')
            self.assertFalse(work.exists())

    def test_failed_supervisor_cannot_admit_a_leftover_environment_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);work=root/'work'
            def failed(argv,control,**kwargs):
                bounded.record(work/'ENVIRONMENT_RESULT.json',{'status':'untrusted partial'})
                self.assertEqual(kwargs['seconds'],15)
                self.assertEqual(kwargs['stop'],work/'STOP')
                self.assertEqual(kwargs['env']['MUJOCO_GL'],'osmesa')
                return dict(status='PREPARATION_FAILED_OR_STOPPED',returncode=0,group_closed=True)
            with patch.object(execute,'sources'),patch.object(environment,'require_runtime'),patch.object(bounded,'run',side_effect=failed):
                result=execute.execute(root/'packet','a'*64,work,'training.tar','native.tar',seconds=15)
            self.assertEqual(result['status'],'MX_ENVIRONMENT_INCOMPLETE')
            self.assertIsNone(result['environment'])
            self.assertFalse(result['provider_release_verified'])

    def test_bound_success_keeps_scientific_admission_false_and_venv_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);work=root/'work'
            def success(argv,control,**kwargs):
                bounded.record(work/'ENVIRONMENT_RESULT.json',dict(
                    status='MX_JOINT_ENVIRONMENT_RESTORED_NATIVE_PREFIX_REQUIRED',
                    contract_sha256=environment.CONTRACT_SHA,
                    python=str(work/'joint_environment/venv/bin/python')))
                return dict(status='PREPARATION_EXITED',returncode=0,group_closed=True)
            with patch.object(execute,'sources'),patch.object(environment,'require_runtime'),patch.object(bounded,'run',side_effect=success):
                result=execute.execute(root/'packet','a'*64,work,'training.tar','native.tar')
            self.assertEqual(result['status'],'MX_ENVIRONMENT_PREPARED')
            self.assertFalse(result['formal_execution_admitted'])
            self.assertFalse(result['provider_release_verified'])

    def test_invalid_budget_does_not_create_operation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);work=root/'work'
            with patch.object(execute,'sources'),patch.object(environment,'require_runtime'):
                with self.assertRaises(ValueError):
                    execute.execute(root/'packet','a'*64,work,'training.tar','native.tar',seconds=1801)
            self.assertFalse(work.exists())

    @unittest.skipUnless(os.name=='posix','Actual Linux session identity check')
    def test_worker_refuses_foreign_session_before_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'control').mkdir()
            (root/'RUN_CONFIG.json').write_text('{}')
            owner=dict(pid=99999999,group=99999999,session=99999999,start_ticks=1)
            (root/'control/OWNER.json').write_text(json.dumps(owner))
            with self.assertRaisesRegex(ValueError,'retained owned session'):
                execute.worker(root)


if __name__=='__main__':unittest.main()
