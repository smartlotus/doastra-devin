"""Linux child-only tracing qualification; no simulator, VM or model calls."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]


@unittest.skipUnless(sys.platform=='linux','Fatal-signal exit semantics qualified under Linux only')
class FaultTraceTests(unittest.TestCase):
    def test_real_child_sigsegv_retains_enter_and_python_trace(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            code="""import os,signal,resource,sys
from extensions.can_r2.fault_trace import FaultTrace
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
t=FaultTrace(sys.argv[1])
t.call('isolated_fixture_sigsegv',lambda:os.kill(os.getpid(),signal.SIGSEGV))
"""
            p=subprocess.run([sys.executable,'-B','-c',code,folder],cwd=ROOT,capture_output=True,timeout=10)
            self.assertEqual(p.returncode,-11)
            rows=[json.loads(x) for x in (Path(folder)/'PHASE_TRACE.jsonl').read_text().splitlines()]
            self.assertEqual([x['status'] for x in rows],['ENTER'])
            self.assertEqual(rows[0]['phase'],'isolated_fixture_sigsegv')
            stack=(Path(folder)/'FATAL_PYTHON_STACK.txt').read_text()
            self.assertIn('Segmentation fault',stack)
            self.assertIn('fault_trace.py',stack)

    def test_python_exception_is_distinct_from_normal_return(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            code="""import sys
from extensions.can_r2.fault_trace import FaultTrace
t=FaultTrace(sys.argv[1]);assert t.call('normal',lambda:23)==23
def fail():raise ValueError('controlled fixture')
try:t.call('known_python_exception',fail)
except ValueError:pass
t.close()
"""
            p=subprocess.run([sys.executable,'-B','-c',code,folder],cwd=ROOT,capture_output=True,timeout=10)
            self.assertEqual(p.returncode,0,p.stderr)
            rows=[json.loads(x) for x in (Path(folder)/'PHASE_TRACE.jsonl').read_text().splitlines()]
            self.assertEqual([x['status'] for x in rows],['ENTER','RETURN','ENTER','PYTHON_EXCEPTION'])
            self.assertEqual(rows[-1]['error_type'],'ValueError')


if __name__=='__main__':unittest.main(verbosity=2)
