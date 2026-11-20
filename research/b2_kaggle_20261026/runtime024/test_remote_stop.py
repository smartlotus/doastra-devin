import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import remote_stop as stop
import prepare

REPORT = prepare.OUT


class API:
    def __init__(self, intent, op, *, foreign=False):
        self.raw = json.dumps(stop.binding(intent, 'b'*64 if foreign else op)).encode()
        h = hashlib.sha256(self.raw).hexdigest()
        self.row = dict(id='object', name=stop.generation(intent, op)+'-'+h, size=len(self.raw),
                        parents=[intent['namespace_parent_id']], appProperties=dict(sha256=h, doastra_line='b2'))
    def metadata(self, parent):
        return dict(mimeType='application/vnd.google-apps.folder', appProperties=dict(doastra_line='b2'))
    def request(self, *a, **k):
        class Response:
            def json(inner): return dict(files=[self.row])
            def close(inner): pass
        return Response()
    def verify_bytes(self, ident, h, size, output): output.write(self.raw); return len(self.raw)


class Tests(unittest.TestCase):
    def setUp(self):
        REPORT.mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=REPORT, prefix='fixture_')
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.intent = dict(ref=stop.REF, nonce='1'*32, namespace_parent_id='b2parent',
                           hold008_manifest_sha256=stop.SCIENCE_MANIFEST,
                           launch_config=dict(output=str(stop.OUTPUT)))
        self.op = 'a'*64

    def test_full_readback_scope(self):
        self.assertTrue(stop.poll(API(self.intent, self.op), self.intent, self.op))
        with self.assertRaisesRegex(ValueError, 'FOREIGN'):
            stop.poll(API(self.intent, self.op, foreign=True), self.intent, self.op)
        api = API(self.intent, self.op); api.row['appProperties']['doastra_line'] = 'can'
        with self.assertRaises(ValueError): stop.poll(api, self.intent, self.op)

    def test_missing_directories_not_created_and_actual_paths(self):
        private, output = self.base/'private', self.base/'output'
        self.assertEqual(stop.local_stop(private, output, 'STOP'), [])
        self.assertFalse(private.exists()); self.assertFalse(output.exists())
        private.mkdir(); output.mkdir()
        self.assertEqual(len(stop.local_stop(private, output, 'STOP')), 2)
        self.assertTrue((private/'STOP').is_file()); self.assertTrue((output/'STOP').is_file())

    def test_real_child_remote_stop_and_unrelated_child(self):
        private, output = self.base/'private', self.base/'output'
        private.mkdir(); output.mkdir()
        count = self.base/'polled'
        poll = [sys.executable, '-B', '-c', "from pathlib import Path;import sys;p=Path(sys.argv[1]);old=p.exists();p.touch();sys.exit(10 if old else 0)", str(count)]
        child = [sys.executable, '-B', '-c', "from pathlib import Path;import sys,time;p=Path(sys.argv[1]);\nwhile not p.exists():time.sleep(.01)", str(output/'STOP')]
        unrelated = stop.subprocess.Popen([sys.executable, '-B', '-c', 'import time;time.sleep(15)'])
        try:
            rc = stop.supervise(child, poll, private, output, self.base/'evidence', interval=.01, total_seconds=5)
            self.assertEqual(rc, 10)
            self.assertIsNone(unrelated.poll())
            self.assertEqual(stop.read(self.base/'evidence/STOP_REASON.json')['reason'], 'REMOTE_STOP')
        finally: unrelated.terminate(); unrelated.wait(timeout=3)

    def test_control_timeout_prevents_child(self):
        target = self.base/'child-started'
        rc = stop.supervise([sys.executable, '-B', '-c', f"open({str(target)!r},'w').close()"],
            [sys.executable, '-B', '-c', 'import time;time.sleep(10)'], self.base/'private', self.base/'output',
            self.base/'evidence', poll_seconds=.1, total_seconds=1)
        self.assertEqual(rc, 10); self.assertFalse(target.exists())
        self.assertEqual(stop.read(self.base/'evidence/STOP_REASON.json')['reason'], 'CONTROL_LOST')

    def test_control_failure_during_child_writes_stop(self):
        private, output = self.base/'private', self.base/'output'; private.mkdir(); output.mkdir()
        counter = self.base/'polled'
        poll = [sys.executable, '-B', '-c', "from pathlib import Path;import sys;p=Path(sys.argv[1]);old=p.exists();p.touch();sys.exit(20 if old else 0)", str(counter)]
        child = [sys.executable, '-B', '-c', "from pathlib import Path;import sys,time;p=Path(sys.argv[1]);\nwhile not p.exists():time.sleep(.01)", str(private/'STOP')]
        self.assertEqual(stop.supervise(child, poll, private, output, self.base/'evidence', interval=.01, total_seconds=5), 10)
        self.assertTrue((output/'STOP').exists())

    def test_overlay_keeps_original_args_and_outer_budget(self):
        source = "child=subprocess.Popen([sys.executable,'-B',str(bundle/'entry.py')]+['--intent-digest','original'],start_new_session=True)\nrc=child.wait(timeout=2385)\n"
        notebook = dict(cells=[dict(source=source.splitlines(True))])
        modified = ''.join(prepare.overlay(notebook, self.op)['cells'][0]['source'])
        self.assertIn("'--intent-digest','original'", modified)
        self.assertIn('timeout=2385', modified)
        self.assertIn(self.op, modified)
        self.assertEqual(''.join(notebook['cells'][0]['source']), source)

    @unittest.skipUnless(sys.platform == 'linux', 'Linux production STOP symlink')
    def test_actual_science_stop_symlink(self):
        private, output = self.base/'private', self.base/'output'
        private.mkdir(); output.mkdir()
        science = output/'project/reports/b2_kaggle_20261026/hold006/native_run'
        science.mkdir(parents=True)
        (output/'STOP').symlink_to(science/'STOP')
        stop.local_stop(private, output, 'REMOTE_STOP')
        self.assertTrue((science/'STOP').is_file())
        self.assertTrue((output/'STOP').is_symlink())


if __name__ == '__main__': unittest.main()
