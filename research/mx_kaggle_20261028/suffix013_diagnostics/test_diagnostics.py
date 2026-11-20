"""Meaningful local subprocess failures; no provider/credential/model execution."""
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import diagnostics as d,vm_runner as v

OUT=Path(__file__).resolve().parents[3]/'reports/project_status_20261028/mx_suffix013_diagnostics'


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=OUT);self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def process(self,code,*args):
        return subprocess.run([sys.executable,'-B','-c',code,*map(str,args)],capture_output=True,text=True,
                              timeout=20,cwd=Path(__file__).resolve().parents[3])

    def test_real_prepare_subprocess_primary_runtimeerror_survives_absent_pipeline(self):
        home=self.root/'home';home.mkdir();cfg=self.root/'CONFIG.json'
        d.write(cfg,dict(home=str(home),mounts={},phase_seconds=dict(preparation=1,postsetup=1,
                         stage=1,freeze=1,validate=1,supervisor=1)))
        code=r'''
import json,sys,subprocess
from pathlib import Path
from unittest.mock import patch
from research.mx_kaggle_20261028.suffix013_diagnostics import vm_runner as v
from research.mx_kaggle_20261025 import cloud_prepare
config=Path(sys.argv[1]);real_run=subprocess.run
child="""
import sys
from pathlib import Path
from unittest.mock import patch
from research.mx_kaggle_20261028.suffix013_diagnostics import vm_runner as v
def fail(*args):raise RuntimeError('Bearer ya29.FIXTURE_SECRET do not serialize')
sys.argv=['vm_runner.py','--after-setup',sys.argv[1],'--sha256',v.sha(sys.argv[1])]
with patch.object(v,'check_profile',side_effect=lambda x:x),patch.object(v,'verify_code'),patch.object(v,'postsetup_access',side_effect=fail),patch.object(v,'load'):
    raise SystemExit(v.main())
"""
def child_run(argv,**kwargs):
    result=real_run([sys.executable,'-B','-c',child,str(config)],capture_output=True,text=True,timeout=10)
    assert result.returncode==2,result.stderr
    assert 'FIXTURE_SECRET' not in result.stdout+result.stderr
    return result
with patch.object(v,'check_profile',side_effect=lambda x:x),patch.object(v,'verify_code'),patch.object(cloud_prepare,'execute',return_value={'status':'MX_CLOUD_INPUTS_PREPARED'}),patch.object(v.subprocess,'run',side_effect=child_run):
    result=v.prepare(config,v.sha(config))
print(json.dumps(result))
'''
        process=self.process(code,cfg);self.assertEqual(0,process.returncode,process.stderr)
        result=json.loads(process.stdout)
        self.assertEqual('RuntimeError',result['primary_failure']['error_class'])
        self.assertEqual('POSTSETUP',result['primary_failure']['phase'])
        self.assertFalse(result['pipeline_result_present']);self.assertEqual(2,result['continuation_returncode'])
        self.assertNotIn('FileNotFoundError',process.stdout);self.assertNotIn('FIXTURE_SECRET',process.stdout)
        exited=d.read(home/'diagnostics/prepare/03_CONTINUATION/EXIT.json')
        self.assertEqual('COMMAND_FAILED',exited['state']);self.assertEqual(2,exited['returncode'])
        self.assertFalse((home/'PIPELINE_RESULT.json').exists())

    def test_real_adapter_child_captures_original_missing_path_errno(self):
        home=self.root/'home';source=self.root/'source';source.mkdir()
        adapter=source/'adapter.py'
        adapter.write_text('from pathlib import Path\ndef main():\n    Path('+repr(str(home/'stage/SUPERVISOR_INPUTS.json'))+').read_bytes()\n')
        process=subprocess.run([sys.executable,'-B',str(Path(d.__file__)),'--adapter',str(adapter),
              '--sha256',d.digest(adapter),'--home',str(home),'--source',str(source),'--phase','STAGE','--','stage'],
              capture_output=True,text=True,timeout=10)
        self.assertEqual(2,process.returncode,process.stderr)
        failure=d.first_failure(home)
        self.assertEqual('FileNotFoundError',failure['error_class']);self.assertEqual(errno.ENOENT,failure['errno'])
        self.assertEqual('HOME/stage/SUPERVISOR_INPUTS.json',failure['path'])
        self.assertTrue(any(frame['path']=='SOURCE/adapter.py' for frame in failure['frames']))
        folder=home/'diagnostics/stage_child/01_STAGE'
        self.assertEqual({'ENTERED.json','EXECUTED.json','EXIT.json'}, {p.name for p in folder.iterdir()})

    def test_safe_paths_error_attributes_and_messages_never_escape(self):
        paths=d.Paths(self.root,self.root/'source')
        for name in ('https://secret.invalid/path?access_token=FIXTURE_SECRET',
                     str(self.root/'unknown-FIXTURE_SECRET.json'),str(self.root/'private/access_token.json')):
            try:raise FileNotFoundError(errno.ENOENT,'Bearer ya29.FIXTURE_SECRET',name)
            except FileNotFoundError as exc:value=d.error(exc,paths)
            self.assertEqual('REDACTED_UNREGISTERED',value['path'])
            self.assertNotIn('FIXTURE_SECRET',json.dumps(value))
            self.assertNotIn('Bearer',json.dumps(value));self.assertEqual(errno.ENOENT,value['errno'])
        try:raise FileNotFoundError(errno.ENOENT,'no message',str(self.root/'PIPELINE_RESULT.json'))
        except FileNotFoundError as exc:value=d.error(exc,paths)
        self.assertEqual('HOME/PIPELINE_RESULT.json',value['path'])

    def test_real_script_validate_error_and_success_exit_are_distinct(self):
        for mode in ('success','failure'):
            home=self.root/mode
            script=home/'preparation/package/research/mx_suffix010_continuation_20261027/job_supervisor.py'
            script.parent.mkdir(parents=True)
            script.write_text('raise SystemExit(0)\n' if mode=='success' else
                              'from pathlib import Path\nPath('+repr(str(home/'freeze/FREEZE.json'))+').read_bytes()\n')
            process=subprocess.run([sys.executable,'-B',str(Path(d.__file__)),'--script',str(script),
                '--sha256',d.digest(script),'--home',str(home),'--source',str(self.root/'source'),
                '--phase','VALIDATE','--','validate'],capture_output=True,text=True,timeout=10)
            self.assertEqual(0 if mode=='success' else 2,process.returncode,process.stderr)
            phase=home/'diagnostics/validate_child/01_VALIDATE'
            self.assertEqual('SUCCEEDED' if mode=='success' else 'FAILED',d.read(phase/'EXIT.json')['state'])
            if mode=='failure':
                failure=d.first_failure(home)
                self.assertEqual('FileNotFoundError',failure['error_class'])
                self.assertEqual('HOME/freeze/FREEZE.json',failure['path'])
                self.assertTrue(any(x['path'].endswith('job_supervisor.py') for x in failure['frames']))

    def test_empty_success_and_empty_failure_logs_have_explicit_receipts(self):
        home=self.root/'home';j=d.Journal(home,self.root/'source','after_setup')
        with j.step('STAGE') as result:result['returncode']=0
        with self.assertRaises(RuntimeError):
            with j.step('FREEZE'):raise RuntimeError('secret body')
        for root in ('stage_driver.control','freeze_driver.control'):
            folder=home/root;folder.mkdir();(folder/'CHILD.log').write_text('Traceback with Bearer SECRET\n')
        (home/'bootstrap/1').mkdir(parents=True);d.write(home/'bootstrap/1/EXIT.json',dict(returncode=0))
        (home/'bootstrap/17').mkdir();d.write(home/'bootstrap/17/EXIT.json',dict(returncode=9))
        d.write(home/'owned_pipeline/EXECUTED.json',dict(returncode=2,error_type=None))
        evidence=d.collect(home,v.safe_tail);rows=evidence['receipts'];logs=evidence['logs']
        self.assertEqual('PRESENT_FILTERED_EMPTY',logs['stage_driver.control/CHILD.log']['state'])
        self.assertEqual('PRESENT_FILTERED_EMPTY',logs['freeze_driver.control/CHILD.log']['state'])
        self.assertEqual('MISSING',logs['validate.control/CHILD.log']['state'])
        self.assertEqual('SUCCEEDED',rows['diagnostics/after_setup/01_STAGE/EXIT.json']['summary']['state'])
        self.assertEqual('FAILED',rows['diagnostics/after_setup/02_FREEZE/EXIT.json']['summary']['state'])
        self.assertEqual(2,rows['owned_pipeline/EXECUTED.json']['summary']['returncode'])
        self.assertEqual('PRESENT',rows['bootstrap/1/EXIT.json']['state'])
        self.assertNotIn('bootstrap/17/EXIT.json',rows)
        self.assertEqual('MISSING',rows['POSTSETUP.json']['state'])
        self.assertNotIn('SECRET',json.dumps(evidence));self.assertNotIn('secret body',json.dumps(evidence))
        credential=home/'private/access.json';credential.parent.mkdir();credential.write_text('FIXTURE_SECRET')
        original_digest=d.digest
        def never_credential(path):
            self.assertNotEqual(credential,Path(path),'Collector read credential body')
            return original_digest(path)
        with patch.object(d,'digest',side_effect=never_credential):again=d.collect(home,v.safe_tail)
        self.assertNotIn('private/access.json',again['receipts'])

    def test_immutable_receipts_and_success_result_missing_not_silently_accepted(self):
        home=self.root/'home';j=d.Journal(home,self.root/'source','prepare')
        with self.assertRaises(FileNotFoundError):d.child_result(home,j,0)
        original=(home/'diagnostics/prepare/PRIMARY.json').read_bytes()
        with self.assertRaises(FileExistsError):d.Journal(home,self.root/'source','prepare')
        with self.assertRaises(FileExistsError):d.write(home/'diagnostics/prepare/PRIMARY.json',dict(bad=True))
        self.assertEqual(original,(home/'diagnostics/prepare/PRIMARY.json').read_bytes())


if __name__=='__main__':unittest.main()
