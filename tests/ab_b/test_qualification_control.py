"""The supervisor must wait for a committed pause before opening a new process."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest


TASK_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK_ROOT / "research/ab_b"))
from cloud_qualification import supervise


WORKER = """
import hashlib, json, os, sys, time
from pathlib import Path
root=Path(sys.argv[1])
run=sys.argv[2]
phase=sys.argv[3]
marker=root/'STOP.json'
if phase=='start':
    boundary={'run_id':run,'case':1,'step':9}
    tmp=root/'ready.part'
    tmp.write_text(json.dumps(boundary))
    tmp.rename(root/'PAUSE_READY.json')
    for _ in range(200):
        if marker.exists(): break
        time.sleep(.025)
    request=json.loads(marker.read_text())
    checkpoint=b'complete pending queue and RNG state'
    (root/'PAUSED_NATIVE.npz').write_bytes(checkpoint)
    saved={'worker_pid':os.getpid(),'request':request,
           'checkpoint_sha256':hashlib.sha256(checkpoint).hexdigest()}
    (root/'PAUSED.json').write_text(json.dumps(saved))
    raise SystemExit(75)
assert not marker.exists()
assert (root/'STOP_CONSUMED.json').exists()
assert json.loads((root/'PAUSED.json').read_text())['worker_pid']!=os.getpid()
(root/'RESUMED').write_text(str(os.getpid()))
"""


class QualificationControlTest(unittest.TestCase):
    def test_external_stop_checkpoint_and_fresh_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = [sys.executable, "-B", "-c", WORKER, directory, "test-so100"]
            supervise(command, os.environ.copy(), root, "test-so100", time.monotonic() + 15)
            receipt = json.loads((root / "RESUME_PROCESS.json").read_bytes())
            self.assertEqual(receipt["resumed_pid"], int((root / "RESUMED").read_text()))
            self.assertNotEqual(receipt["previous_pid"], receipt["resumed_pid"])

    def test_foreign_boundary_refuses_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = [sys.executable, "-B", "-c", WORKER, directory, "foreign"]
            with self.assertRaisesRegex(ValueError, "safe boundary identity"):
                supervise(command, os.environ.copy(), root, "test-so100", time.monotonic() + 15)
            self.assertFalse((root / "STOP.json").exists())
            self.assertFalse((root / "RESUMED").exists())
