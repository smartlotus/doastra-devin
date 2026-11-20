"""Real Linux sleep-only descendants, no provider/model/native imports."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import unittest
import uuid
from contextlib import nullcontext

from research.mx_kaggle_20261025 import bounded
from .job import owned_run

ROOT=Path(__file__).resolve().parents[4]
REPORT=ROOT/'reports/mx_kaggle_20261026/private_exchange001/launch004/linux_lifecycle'


@unittest.skipUnless(sys.platform=='linux','Real Linux /proc and subreaper required')
class OwnedTests(unittest.TestCase):
    def case(self,mode):
        home=REPORT/(mode+'-'+uuid.uuid4().hex);home.mkdir(parents=True)
        run=home/'run';run.mkdir();stop=run/'STOP'
        script=home/'sleeper.py'
        script.write_text('''import json,os,signal,subprocess,sys,time
from pathlib import Path
p=Path(sys.argv[1]);level=int(sys.argv[2]);mode=sys.argv[3]
if level<2:
 subprocess.Popen([sys.executable,__file__,str(p),str(level+1),mode],start_new_session=True)
else:
 (p/'leaf.json').write_text(json.dumps({'pid':os.getpid(),'session':os.getsid(0)}))
signal.signal(signal.SIGTERM,signal.SIG_IGN)
if mode=='orphan' and level<2:
 time.sleep(.3);sys.exit(0)
while True:
 if mode=='stop' and (p/'run/STOP').exists():
  time.sleep(.9) # Original supervisor publication survives outer drain allowance.
  (p/('drained-'+str(level))).write_text('safe-boundary');sys.exit(0)
 time.sleep(.02)
''')
        outsider=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
        prior=signal.getsignal(signal.SIGALRM)
        def interrupt(*_):raise TimeoutError('Test outer notebook alarm')
        timer=None
        deadline=time.monotonic()+18
        try:
            if mode=='stop':
                timer=threading.Timer(.8,lambda:stop.touch());timer.start()
            if mode=='term':
                timer=threading.Timer(.8,lambda:os.kill(os.getpid(),signal.SIGTERM));timer.start()
            if mode=='alarm':
                signal.signal(signal.SIGALRM,interrupt);signal.setitimer(signal.ITIMER_REAL,.8)
            with (nullcontext() if mode=='stop' else self.assertRaises((RuntimeError,TimeoutError,InterruptedError))):
                owned_run([sys.executable,str(script),str(home),'0',mode],home/'owner',
                    cwd=ROOT,env=dict(os.environ),deadline=deadline,stop=stop,
                    drain_seconds=.1,close_reserve=15)
            receipt=json.loads((home/'owner/GROUP_CLOSED.json').read_bytes())
            self.assertEqual(receipt['live_group_members'],[])
            self.assertEqual(receipt['deadline_monotonic'],deadline)
            leaf=json.loads((home/'leaf.json').read_bytes())
            self.assertNotEqual(leaf['session'],receipt['owner']['session'])
            proc=bounded.process(leaf['pid'])
            self.assertTrue(proc is None or proc['state']=='Z')
            self.assertIsNone(outsider.poll())
            if mode=='stop':
                self.assertTrue(all((home/('drained-'+str(i))).exists() for i in range(3)))
                self.assertFalse(receipt['forced'])
            if mode=='timeout':self.assertEqual(receipt['reason'],'deadline')
            if mode in ('alarm','term'):self.assertEqual(receipt['reason'],'exception')
        finally:
            signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,prior)
            if timer:timer.join()
            outsider.terminate();outsider.wait(timeout=5)

    def test_timeout_multisession(self):self.case('timeout')
    def test_alarm_multisession(self):self.case('alarm')
    def test_term_multisession(self):self.case('term')
    def test_orphan_multisession(self):self.case('orphan')
    def test_stop_drains_multisession(self):self.case('stop')


if __name__=='__main__':unittest.main()
