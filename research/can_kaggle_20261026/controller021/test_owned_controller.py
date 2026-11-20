import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from . import owned_controller as mod

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT/'reports/can_kaggle_20261026/controller021'

@unittest.skipUnless(sys.platform == 'linux', 'Actual Linux processes required')
class ControllerTests(unittest.TestCase):
    def fresh(self):
        return Path(tempfile.mkdtemp(prefix='case_', dir=REPORT))

    def test_full_lifecycle_refuses_without_start(self):
        base = self.fresh()
        with self.assertRaisesRegex(RuntimeError, 'CAN_LIFECYCLE_NOT_CONNECTED'):
            mod.run_owned(argv=[sys.executable],base=base,env={},
                deadline_epoch=time.time()+1,no_progress_seconds=605,
                collect_and_finalize=True)
        self.assertEqual(list(base.iterdir()), [])

    def test_expired_and_stopped_refuse_before_child(self):
        base = self.fresh()
        with self.assertRaises(TimeoutError):
            mod.run_process(argv=[sys.executable],base=base,env={},
                deadline_epoch=time.time()-1,exit_deadline_epoch=time.time()+5)
        (base/'STOP').write_text('test scoped STOP')
        with self.assertRaisesRegex(RuntimeError, 'Stopped'):
            mod.run_process(argv=[sys.executable],base=base,env={},
                deadline_epoch=time.time()+1,exit_deadline_epoch=time.time()+5)
        self.assertFalse((base/'owned_process021').exists())

    def exercise(self, mode):
        base = self.fresh()
        code = ('import json,os,subprocess,sys,time\nfrom pathlib import Path\n'
            'p=Path.cwd()\n'
            'child=subprocess.Popen([sys.executable,"-B","-c",'
            '"import time;time.sleep(15)"],start_new_session=True)\n'
            '(p/"seen.json").write_text(json.dumps(dict(cwd=str(p),'
            'value=os.environ["CAN_FIXTURE_VALUE"],pid=child.pid)))\n'
            'while True: time.sleep(.05)\n')
        harness = (
            'import json,os,sys,time\n'
            'from research.can_kaggle_20261026.controller021.owned_controller import run_process\n'
            'base,code,mode=sys.argv[1:]\n'
            'now=time.time()\n'
            'result=run_process(argv=[sys.executable,"-B","-c",code],base=base,'
            'env=dict(os.environ,CAN_FIXTURE_VALUE="bound021"),'
            'deadline_epoch=now+(1.2 if mode=="deadline" else 8),'
            'exit_deadline_epoch=now+12,'
            'no_progress_seconds=(.5 if mode=="idle" else 605))\n'
            'print(json.dumps(result))\n')
        unrelated = subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(20)'])
        owner = subprocess.Popen([sys.executable,'-B','-c',harness,str(base),code,mode],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            until = time.monotonic()+8
            while not (base/'seen.json').exists():
                if owner.poll() is not None or time.monotonic() >= until:
                    self.fail('fixture did not start: '+str(owner.communicate(timeout=2)))
                time.sleep(.02)
            seen = json.loads((base/'seen.json').read_text())
            self.assertEqual(seen['cwd'], str(base))
            self.assertEqual(seen['value'], 'bound021')
            if mode == 'stop':
                (base/'STOP').write_text('scoped test')
            out, err = owner.communicate(timeout=15)
            self.assertEqual(owner.returncode, 0, err)
            result = json.loads(out)
            expected = dict(stop='STOP_REQUESTED',deadline='WORK_DEADLINE_FINALIZE_RESERVE',idle='NO_PROGRESS')[mode]
            self.assertEqual(result['reason'], expected)
            self.assertTrue(result['owned_exit_confirmed'])
            self.assertIsNone(mod.proc(seen['pid']))
            self.assertIsNone(unrelated.poll())
            self.assertFalse(result['resource_release_verified'])
            self.assertFalse(result['persistence_verified'])
            self.assertFalse(result['scientific_admission'])
            (base/'TEST_RESULT.json').write_text(json.dumps(result,indent=2))
        finally:
            if owner.poll() is None:
                owner.terminate()
                try: owner.wait(timeout=15)
                except subprocess.TimeoutExpired: owner.kill();owner.wait()
            unrelated.terminate();unrelated.wait()

    def test_env_cwd_stop_setsid_and_unrelated_survives(self):
        self.exercise('stop')

    def test_epoch_deadline_setsid_exit(self):
        self.exercise('deadline')

    def test_idle_progress_deadline(self):
        self.exercise('idle')

if __name__ == '__main__':
    unittest.main()