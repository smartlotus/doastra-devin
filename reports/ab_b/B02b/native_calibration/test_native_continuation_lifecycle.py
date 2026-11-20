"""Actual Windows dispatch/locking, wholly synthetic science and isolated paths."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import psutil
import native_continuation as queue


@unittest.skipUnless(os.name == "nt","Windows WMI lifecycle fixture")
class LifecycleFixture(unittest.TestCase):
    def test_dispatcher_exit_and_other_cpu_do_not_end_controller_and_lock_refuses_second_writer(self):
        with tempfile.TemporaryDirectory(dir=queue.ROOT/".runtime/ab_b_local_20261110",prefix="native-WMI-CPU-FIXTURE-") as temporary:
            folder = Path(temporary)
            control = folder/"control"
            runtime = folder/"fixture_runtime"
            control.mkdir()
            runtime.mkdir()
            worker = folder/"fixture_worker.py"
            worker.write_text("\n".join([
                "import sys,time",
                f"sys.path.insert(0,{str(queue.HERE)!r})",
                "import native_continuation as q",
                "from test_native_continuation import FakeOperations",
                "from pathlib import Path",
                f"q.CONTROL=Path({str(control)!r})",
                f"q.RUNTIME=Path({str(runtime)!r})",
                "q.entry.configure()",
                "q.recovery_proof=lambda:dict(CPU_FIXTURE_ONLY=True)",
                "ops=FakeOperations()",
                "ops.quotas.insert(0,dict(totalTimeAllowed='108000s',timeUsed='107900s',timeReserved='0s'))",
                "previous=ops.wait",
                "real_wait=q.Operations.wait",
                "def delayed(seconds,shard):",
                "    real_wait(ops,10,shard)",
                "    previous(seconds,shard)",
                "ops.wait=delayed",
                "q.Operations=lambda:ops",
                "q.run()",
            ]),encoding="utf8")
            request = dict(contract_id=queue.CONTRACT,sources=queue.pins(),deadline=queue.DEADLINE,recovery=dict(CPU_FIXTURE_ONLY=True),
                project_root=str(queue.ROOT),command_line=subprocess.list2cmdline([sys.executable,"-B",str(worker)]))
            queue.write(control/"REQUEST.json",request,exclusive=True)
            starter = folder/"starter.py"
            starter.write_text("\n".join([
                "import sys,json",
                f"sys.path.insert(0,{str(queue.HERE)!r})",
                "import native_continuation as q",
                f"print(json.dumps(q.dispatch_native({request!r})))",
            ]),encoding="utf8")
            launched = subprocess.run([sys.executable,"-B",str(starter)],capture_output=True,timeout=30)
            self.assertEqual(launched.returncode,0,launched.stdout+launched.stderr)
            until = time.monotonic()+8
            while not (control/"OWNER.json").exists() and time.monotonic()<until:
                time.sleep(.1)
            owner = json.loads((control/"OWNER.json").read_bytes())
            process = psutil.Process(owner["pid"])
            self.assertAlmostEqual(process.create_time(),owner["created"],places=2)
            self.assertFalse((control/"REPORT.json").exists())
            unrelated = subprocess.run([sys.executable,"-c","print(sum(range(10000)))"],capture_output=True,timeout=10)
            self.assertEqual(unrelated.returncode,0)
            self.assertTrue(process.is_running())
            contender = "\n".join([
                "import sys",
                f"sys.path.insert(0,{str(queue.HERE)!r})",
                "import native_continuation as q",
                "from pathlib import Path",
                "q.entry.configure()",
                "relay=q.entry.base.transport.relay_module(q.ROOT)",
                "try:",
                f"    with relay.writer(Path({str(runtime/'sequence_control')!r})): pass",
                "except relay.RelayError:",
                "    raise SystemExit(42)",
            ])
            refused = subprocess.run([sys.executable,"-B","-c",contender],capture_output=True,timeout=10)
            self.assertEqual(refused.returncode,42,refused.stderr)
            until = time.monotonic()+15
            while not (control/"REPORT.json").exists() and time.monotonic()<until:
                time.sleep(.1)
            result = json.loads((control/"REPORT.json").read_bytes())
            self.assertEqual(result["status"],"MATRIX_RECONCILED")
            self.assertEqual(result["scientific_result"]["status"],"CPU_FIXTURE_ONLY")
            process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
