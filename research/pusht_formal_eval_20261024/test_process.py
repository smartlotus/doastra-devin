from pathlib import Path
import os
import sys
import tempfile
import unittest
from .process import dispatch
from .ledger import read


class ProcessTests(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[2]/'.runtime/eval_process_tests';root.mkdir(exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=root);self.addCleanup(temporary.cleanup)
        self.base=Path(temporary.name);self.output=self.base/'work'
    def run_child(self,script,**kwargs):
        path=self.base/'child.py';path.write_text(script,encoding='utf8')
        return dispatch([sys.executable,'-B',str(path)],self.base,dict(os.environ),self.base,self.output,interval=.02,**kwargs)
    def test_real_child_exit_recorded_and_duplicate_dispatch_refused(self):
        owner,code=self.run_child('import time\ntime.sleep(.05)\n')
        self.assertEqual(code,0);self.assertEqual(read(self.base/'WORKER_EXIT.json')['child'],owner)
        with self.assertRaises(FileExistsError):dispatch([sys.executable,'-c','raise Exception()'],self.base,dict(os.environ),self.base,self.output)
    def test_real_child_safe_stop_forwarded_without_kill(self):
        script='from pathlib import Path\nimport time\nb=Path.cwd();(b/"STOP").touch()\nend=time.monotonic()+3\nwhile not (b/"work/STOP").exists():\n if time.monotonic()>end:raise RuntimeError("STOP missing")\n time.sleep(.01)\n'
        _,code=self.run_child(script);self.assertEqual(code,0);self.assertTrue((self.output/'STOP').exists())
    def test_observer_failure_records_actual_child_exit(self):
        def fail(owner):raise ValueError('fixture observer failed')
        with self.assertRaises(ValueError):self.run_child('import time\ntime.sleep(.1)\n',observe=fail)
        self.assertTrue((self.output/'STOP').exists())
        self.assertEqual(read(self.base/'WORKER_EXIT.json')['exit_code'],0)
    def test_stop_before_dispatch_creates_no_process_intent(self):
        (self.base/'STOP').touch()
        with self.assertRaises(RuntimeError):self.run_child('raise RuntimeError("must not run")')
        self.assertFalse((self.base/'worker_process').exists())


if __name__=='__main__':unittest.main()
