import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from . import supervise as mod

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT/'reports/can_kaggle_20261026/continuation014'


@unittest.skipUnless(sys.platform == 'linux', 'Actual Linux process/symlink semantics required')
class WrapperTests(unittest.TestCase):
    def test_archive_full_tree_external_library_and_internal_link(self):
        with tempfile.TemporaryDirectory(dir=REPORT) as folder:
            root=Path(folder); output=root/'can_runtime012'; evidence=root/'evidence'
            (output/'restore/work/venv').mkdir(parents=True); evidence.mkdir()
            (output/'restore/work/venv/state.bin').write_bytes(bytes(range(256))*4096)
            mounted=root/'mounted.so'; mounted.write_bytes(b'original-library')
            (output/'external.so').symlink_to(mounted)
            (output/'internal.bin').symlink_to(output/'restore/work/venv/state.bin')
            (evidence/'raw.log').write_text('original stdout')
            receipt=mod.archive_tree(output,evidence,{str(mounted):dict(bytes=mounted.stat().st_size,sha256=mod.sha(mounted))},time.monotonic()+30)
            self.assertTrue(receipt['installed_environment_present'])
            with tarfile.open(evidence/'RECOVERY.tar') as archive:
                self.assertEqual(archive.extractfile('can_runtime012/external.so').read(),b'original-library')
                self.assertTrue(archive.getmember('can_runtime012/internal.bin').issym())
                self.assertEqual(archive.extractfile('can_runtime012/restore/work/venv/state.bin').read(),(output/'restore/work/venv/state.bin').read_bytes())

    def test_unbound_external_link_rejected(self):
        with tempfile.TemporaryDirectory(dir=REPORT) as folder:
            root=Path(folder); output=root/'output'; evidence=root/'evidence'
            output.mkdir(); evidence.mkdir(); (root/'outside').write_text('unbound')
            (output/'link').symlink_to(root/'outside')
            with self.assertRaises(ValueError):
                mod.archive_tree(output,evidence,{},time.monotonic()+30)
            self.assertFalse((evidence/'RECOVERY.tar').exists())

    def test_finalize_timeout_never_publishes_archive(self):
        with tempfile.TemporaryDirectory(dir=REPORT) as folder:
            root=Path(folder); output=root/'output'; evidence=root/'evidence'
            output.mkdir(); evidence.mkdir(); (output/'data').write_bytes(b'full-state')
            with self.assertRaises(TimeoutError):
                mod.archive_tree(output,evidence,{},time.monotonic()-1)
            self.assertFalse((evidence/'RECOVERY.tar').exists())
            self.assertTrue((evidence/'RECOVERY.tar.partial').exists())

    def exercise_supervisor(self, stop):
        with tempfile.TemporaryDirectory(dir=REPORT) as folder:
            root=Path(folder); output=root/'output'; evidence=root/'evidence'; evidence.mkdir()
            worker=root/'fixture_worker.py'
            worker.write_text('import subprocess,sys,time\nfrom pathlib import Path\np=Path(sys.argv[1]);(p/"restore").mkdir(parents=True)\n'
                'child=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"],start_new_session=True)\n'
                '(p/"grandchild.json").write_text(str(child.pid))\nwhile True: time.sleep(.1)\n')
            harness=('import sys,time,json\nfrom pathlib import Path\n'
                'from research.can_kaggle_20261026.continuation014.supervise import supervise\n'
                'root=Path(sys.argv[1]); now=time.monotonic()\n'
                'print(json.dumps(supervise([sys.executable,str(root/"fixture_worker.py"),str(root/"output")],'
                'root/"output",root/"evidence",now+float(sys.argv[2]),now+15,lambda:False)))\n')
            unrelated=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])
            supervisor=subprocess.Popen([sys.executable,'-B','-c',harness,str(root),'10' if stop else '1.5'],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            try:
                deadline=time.monotonic()+10
                while not (output/'grandchild.json').exists():
                    if time.monotonic()>deadline: self.fail('fixture child never started')
                    time.sleep(.05)
                pid=int((output/'grandchild.json').read_text())
                if stop: (output/'STOP').write_text('scoped request')
                out,err=supervisor.communicate(timeout=20)
                self.assertEqual(supervisor.returncode,0,err)
                receipt=json.loads(out)
                self.assertEqual(receipt['reason'],'STOP_REQUESTED' if stop else 'WORK_DEADLINE_FINALIZE_RESERVE')
                self.assertTrue((output/'restore/STOP').exists())
                self.assertIsNone(mod.proc(pid))
                self.assertIsNone(unrelated.poll())
                self.assertTrue(receipt['owned_exit_confirmed'])
            finally:
                if supervisor.poll() is None: supervisor.kill(); supervisor.wait()
                unrelated.terminate(); unrelated.wait()

    def test_scoped_stop_nested_setsid_and_unrelated_process(self):
        self.exercise_supervisor(True)

    def test_work_deadline_retains_finalize_time(self):
        self.exercise_supervisor(False)


if __name__=='__main__': unittest.main()
