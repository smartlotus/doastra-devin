from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from . import cloud_entry as entry
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,atomic

ROOT=Path(__file__).resolve().parents[2]


class EntryTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name);self.source=self.base/'source'
        self.code=self.source/'research/b1_formal30_20261024/cloud_entry.py';self.code.parent.mkdir(parents=True)
        self.code.write_bytes(Path(entry.__file__).read_bytes())
        index=self.base/'SOURCE_INDEX.json';atomic(index,dict(sources={self.code.relative_to(self.source).as_posix():dict(sha256=sha(self.code))}))
        self.job=self.base/'JOB_CONFIG.json'
        atomic(self.job,dict(task_id=entry.TASK,owner_thread=entry.OWNER,endpoint='fixture',notebook_uuid='fixture',
                            source_index_sha256=sha(index),execution_specification={'fixture':True}))
        self.python=self.base/'venv/bin/python';self.python.parent.mkdir(parents=True)
        self.python.write_bytes(b'fixture executable')
        (self.base/'venv/pyvenv.cfg').write_text('fixture configuration')

    def test_wrong_job_identity_cannot_start_cold_work(self):
        with patch.object(entry,'prepare') as prepare:
            with self.assertRaisesRegex(ValueError,'host-bound'):entry.run(self.base,'0'*64)
            prepare.assert_not_called()

    def test_exec_uses_deployment_interpreter_and_clears_bootstrap_import_path(self):
        package=self.base/'deployment';package.mkdir();python=self.base/'venv/bin/python'
        result=dict(status='COLD_INPUTS_VALIDATED_QUALIFICATION_REQUIRED',deployment=str(package),python=str(python),
            deployment_contract_id='fixture',release_eligible=False)
        atomic(self.base/'COLD_PREPARED.json',result)
        with patch.object(entry,'__file__',str(self.code)),patch.object(entry,'prepare',return_value=result), \
             patch.object(entry.os,'execve') as execute,patch.object(entry.os,'chdir'),patch.dict(os.environ,{},clear=False):
            entry.run(self.base,sha(self.job))
        executable,argv,env=execute.call_args.args
        self.assertEqual(executable,str(python));self.assertEqual(env['PYTHONPATH'],str(package))
        self.assertEqual(env['B1_EXCHANGE_BASE'],str(self.base))
        self.assertIn('research.b1_formal30_20261024.student_sequence',argv)
        handoff=read(self.base/'TRAINING_INTERPRETER_HANDOFF.json')
        self.assertFalse(handoff['release_eligible']);self.assertEqual(handoff['status'],'EXEC_INTENT_NOT_TRAINING_COMPLETION')

    def test_stop_after_cold_preparation_prevents_training_handoff(self):
        def prepare(*args):
            (self.base/'STOP').touch();return {}
        with patch.object(entry,'__file__',str(self.code)),patch.object(entry,'prepare',side_effect=prepare), \
             patch.object(entry.os,'execve') as execute,patch.dict(os.environ,{},clear=False):
            with self.assertRaises(entry.ScopedStop):entry.run(self.base,sha(self.job))
            execute.assert_not_called()
        self.assertFalse((self.base/'TRAINING_INTERPRETER_HANDOFF.json').exists())

    def test_venv_symlink_keeps_venv_path_in_exec(self):
        self.python.unlink()
        try:self.python.symlink_to(sys.executable)
        except OSError as error:self.skipTest('Local symlink unavailable: '+type(error).__name__)
        self.assertNotEqual(self.python.resolve(),self.python)
        self.test_exec_uses_deployment_interpreter_and_clears_bootstrap_import_path()
