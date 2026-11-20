"""Exercise cloud orchestration and archive semantics without native work."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[4]


class CloudRuntimeTests(unittest.TestCase):
    def fixture(self, base, *, incomplete=False, tamper=False):
        work, inputs, scene = [base/name for name in ('working', 'input', 'scene')]
        for folder in (work, inputs, scene):
            folder.mkdir()
        raw = b'synthetic-original-source'
        (inputs/'SOURCE.tar').write_bytes(raw)
        spec_module = importlib.util.spec_from_file_location('test_recovery_cloud_runtime', HERE/'cloud_runtime.py')
        runtime = importlib.util.module_from_spec(spec_module)
        with patch.dict(sys.modules, resource=SimpleNamespace()):
            spec_module.loader.exec_module(runtime)
        def mapped(value):
            return {'/kaggle/working': work, '/kaggle/input': inputs,
                    '/dev/nvidia0': base/'no_gpu'}.get(str(value), Path(value))
        mapped.cwd = lambda: work
        runtime.Path = mapped
        runtime.signal = SimpleNamespace(SIGALRM=1, signal=lambda *_: None, alarm=lambda *_: None)
        text = {'unused.py': 'pass\n'}
        spec = dict(environment=dict(min_free_bytes=0, so100_files={}),
            sources_sha256={k: sha256(v.encode()).hexdigest() for k, v in text.items()},
            recovery_source=dict(compute=dict(kernel_id=0, version=1),
                archive=dict(name='SOURCE.tar', bytes=len(raw), sha256=sha256(raw).hexdigest())),
            shards=[dict(active_seconds=900, archive_cap_bytes=1024*1024)])
        spec['contract_id'] = sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        spec['latest_compute_start_utc'] = (datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
        calls = []
        def setup(environment, scratch):
            fake.command(['synthetic-install'], {}, 1200)
            return Path('synthetic-python'), {}, scene, None, None
        fake = SimpleNamespace(command=lambda *args: calls.append(args), setup=setup)
        def worker(*args, **kwargs):
            output = work/'RECOVERED_TEACHER_OBSERVATIONS'
            value = dict(status='INCOMPLETE' if incomplete else 'COMPLETE', counts={'controls': 5},
                         returned_counts={'controls': 6}, attempted_counts={'controls': 6},
                         pending={'returned': True} if incomplete else None,
                         failure={'type': 'InvalidEvidence'} if incomplete else None)
            for name in ('RECOVERY_RESULT.json', 'LEDGER.json'):
                (output/name).write_text(json.dumps(value))
            (output/'NATIVE_RUNTIME.json').write_text(json.dumps({'model_instances': 0}))
        if tamper:
            text['unused.py'] += '# changed\n'
        with patch.dict(sys.modules, a02_cloud_runtime=fake), patch.object(runtime.subprocess, 'run', worker):
            runtime.notebook_main(spec, text)
        result = json.loads((work/'AB_B_B02A_RESULT.json').read_bytes())
        return result, work, calls

    def test_complete_single_writer_and_full_member_manifest(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH, prefix='recovery-parent-test-') as folder:
            result, work, calls = self.fixture(Path(folder))
            self.assertEqual(result['status'], 'COMPLETE')
            self.assertIsNone(result['failure'])
            self.assertEqual(result['attempted_counts'], {'controls': 6})
            self.assertLess(calls[0][2], 900)
            self.assertGreater(calls[0][2], 880)
            archive = work/'AB_B_B02A_NATIVE.tar'
            self.assertEqual(result['archive']['sha256'], sha256(archive.read_bytes()).hexdigest())
            with tarfile.open(archive) as tar:
                members = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}
            self.assertEqual(set(members), {row['path'] for row in result['archive']['members']})
            for row in result['archive']['members']:
                self.assertEqual(row['sha256'], sha256(members[row['path']]).hexdigest())
            self.assertEqual(json.loads(members['RECOVERY_RESULT.json'])['status'], 'COMPLETE')
            self.assertFalse(result['training_data_admitted'])

    def test_mismatch_retains_returned_and_attempted_cost(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH, prefix='recovery-parent-test-') as folder:
            result, _, _ = self.fixture(Path(folder), incomplete=True)
            self.assertEqual(result['status'], 'INCOMPLETE')
            self.assertEqual(result['counts'], {'controls': 5})
            self.assertEqual(result['returned_counts'], {'controls': 6})
            self.assertEqual(result['attempted_counts'], {'controls': 6})
            self.assertTrue(result['pending']['returned'])
            self.assertEqual(result['failure']['type'], 'InvalidEvidence')

    def test_tampered_code_stops_before_setup_and_is_archived(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH, prefix='recovery-parent-test-') as folder:
            result, _, calls = self.fixture(Path(folder), tamper=True)
            self.assertEqual(result['status'], 'INCOMPLETE')
            self.assertEqual(result['failure']['type'], 'ValueError')
            self.assertIn('code differs', result['failure']['message'])
            self.assertEqual(calls, [])
            self.assertEqual(result['counts'], {})


if __name__ == '__main__':
    unittest.main()
