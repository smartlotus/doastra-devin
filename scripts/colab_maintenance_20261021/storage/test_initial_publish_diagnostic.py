"""Real local files/child processes; remote Contents and cloud identity untested."""
import base64
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest

from initial_publish_diagnostic import (capture_once, publish_initial,
    require_sync_decision, PublicationFailure)

ROOT = Path(__file__).resolve().parents[3]


class LocalFileContents:
    """Explicit filesystem fixture, not a provider or real endpoint qualification."""
    def __init__(self, root): self.root, self.uploads = root.resolve(), 0
    def upload(self, source, destination):
        path = Path(destination).resolve(); path.relative_to(self.root)
        shutil.copyfile(source, path); self.uploads += 1
    def _request(self, method, path, **kwargs):
        assert method == 'GET'
        path = Path(path).resolve(); path.relative_to(self.root)
        return dict(format='base64', content=base64.b64encode(path.read_bytes()).decode())


class InitialDiagnostics(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT/'reports/colab_maintenance_20261021/storage/.private')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.private = self.root/'private'; self.private.mkdir(mode=0o700)
        self.remote = self.root/'local_filesystem_boundary'; (self.remote/'.private').mkdir(parents=True)
        self.access = self.private/'input.json'; self.access.write_text('{"fixture":"no real credential"}')
        self.audit = self.root/'PUBLIC_AUDIT.json'
        self.cli = self.root/'local_cli_fixture.py'
        self.cli.write_text('import sys,runpy\nassert sys.argv[1]=="exec"\n'
                            'runpy.run_path(sys.argv[sys.argv.index("-f")+1],run_name="__main__")\n')
        self.client = LocalFileContents(self.remote)

    def publish(self):
        return publish_initial(self.client, self.access, endpoint='LOCAL_FIXTURE',
            expected_endpoint='LOCAL_FIXTURE', deadline_epoch=time.time()+60,
            remote_base=str(self.remote), private=self.private,
            audit_path=self.audit, cli_path=self.cli, alias='LOCAL_FIXTURE', project_root=ROOT)

    def test_actual_cold_file_child_rename_readback(self):
        result = self.publish()
        self.assertTrue(result['verified_readback'])
        self.assertFalse(result['worker_active_verified'])
        self.assertFalse(result['provider_probe_verified'])
        self.assertEqual((self.remote/'.private/access.json').read_bytes(), self.access.read_bytes())
        audit = json.loads(self.audit.read_text())
        self.assertEqual(audit['status'], 'INITIAL_SLOT_READBACK_ONLY')
        self.assertEqual(audit['child']['returncode'], 0)
        self.assertTrue(all(x['elapsed_seconds'] >= 0 for x in audit['events']))
        with self.assertRaises(PublicationFailure): self.publish()
        self.assertEqual(self.client.uploads, 1)

    def test_real_failed_child_preserved_private_and_stage_retained(self):
        self.cli.write_text('print("FIXTURE_SECRET_DO_NOT_PUBLISH",flush=True)\nraise SystemExit(7)\n')
        with self.assertRaises(PublicationFailure): self.publish()
        raw = self.audit.read_text(); audit = json.loads(raw)
        self.assertEqual(audit['stage'], 'PROMOTION_CHILD')
        self.assertEqual(audit['child']['returncode'], 7)
        self.assertNotIn('FIXTURE_SECRET_DO_NOT_PUBLISH', raw)
        self.assertIn('FIXTURE_SECRET_DO_NOT_PUBLISH', (self.private/'child.stdout').read_text())
        self.assertFalse((self.remote/'.private/access.json').exists())
        self.assertEqual(self.client.uploads, 1)

    def test_real_timeout_partial_bytes_unknown_no_replay(self):
        script = self.root/'timeout.py'
        script.write_text('import time\nprint("FIXTURE_PARTIAL_SECRET",flush=True)\ntime.sleep(2)\n')
        # Native Linux shell avoids timing the C: Python startup under WSL load.
        # exec replaces the shell, so timeout does not leave a sleeping child.
        argv = (['/bin/sh','-c','printf FIXTURE_PARTIAL_SECRET; exec sleep 2']
                if sys.platform=='linux' else [sys.executable,'-B',str(script)])
        result = capture_once(argv, cwd=ROOT, private=self.private, timeout=.8)
        self.assertEqual(result['status'], 'CHILD_TIMEOUT')
        self.assertEqual(result['remote_execution'], 'UNKNOWN_NO_REPLAY')
        self.assertNotIn('FIXTURE_PARTIAL_SECRET', json.dumps(result))
        self.assertIn('FIXTURE_PARTIAL_SECRET', (self.private/'child.stdout').read_text())
        with self.assertRaises(FileExistsError):
            capture_once(argv, cwd=ROOT, private=self.private, timeout=.8)

    def test_original_t1_failure_is_reported_before_candidate_scan(self):
        decision = dict(sync_allowed=False, published_readback=False,
            reason='CREDENTIAL_RENEWAL_OR_PUBLISH_FAILED', error_type='PublicationFailure',
            access_token='FIXTURE_SECRET_NOT_A_DECISION_FIELD')
        target = self.root/'T1_DECISION.json'
        with self.assertRaises(PublicationFailure): require_sync_decision(decision, target)
        value = json.loads(target.read_text())
        self.assertEqual(value['decision']['reason'], decision['reason'])
        self.assertNotIn('access_token', value['decision'])
        self.assertNotIn('FIXTURE_SECRET', target.read_text())


if __name__ == '__main__': unittest.main()
