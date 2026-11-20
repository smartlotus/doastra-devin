"""Synthetic tests of zero-native audit admission and archive packaging."""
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
import numpy as np

HERE = Path(__file__).resolve().parent


class AuditWorkerTests(unittest.TestCase):
    def fixture(self, base, fail=False, drift=False):
        module = importlib.util.spec_from_file_location('audit_parent_fixture', HERE/'audit_worker.py')
        worker = importlib.util.module_from_spec(module)
        module.loader.exec_module(worker)
        work, inputs = base/'working', base/'input'
        work.mkdir(); inputs.mkdir()
        def mapped(value):
            return {'/kaggle/working': work, '/kaggle/input': inputs,
                    '/dev/nvidia0': base/'no_gpu'}.get(str(value), Path(value))
        mapped.cwd = lambda: work
        worker.Path = mapped
        worker.signal = SimpleNamespace(SIGALRM=1, signal=lambda *_: None, alarm=lambda *_: None)
        def input_file(name, raw):
            (inputs/name).write_bytes(raw)
            return dict(name=name, bytes=len(raw), sha256=sha256(raw).hexdigest())
        text = {'audit_arrays.py': 'pass\n', 'serving.py': 'pass\n'}
        spec = dict(recovery_spec={'recovery_source': {'archive': input_file('original.tar', b'original')}},
            recovered_archive=input_file('recovered.tar', b'recovered'), recovery_compact=input_file('compact.json', b'{}'),
            recovery_compute=dict(kernel_id=1, version=1), limits=dict(controls=0, physics_steps=0, optimizer_updates=0),
            sources_sha256={k: sha256(v.encode()).hexdigest() for k, v in text.items()},
            shards=[dict(active_seconds=180, archive_cap_bytes=1024*1024)])
        spec['contract_id'] = sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        spec['latest_compute_start_utc'] = (datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
        calls = []
        def audit(*args):
            calls.append(args)
            if fail:
                raise ValueError('changed recovered history')
            return dict(status='ARRAYS_MATCH_ORIGINAL_INPUT_AND_ACTION_PROOFS', full_windows=354,
                        history_proofs_checked=354)
        if drift:
            text['audit_arrays.py'] += '# drift\n'
        with patch.dict(sys.modules, audit_arrays=SimpleNamespace(audit=audit), serving=SimpleNamespace(prepare_history=lambda: None)):
            worker.run(spec, text)
        return json.loads((work/'AB_B_B02A_RESULT.json').read_bytes()), work, calls

    def test_success_hashes_every_archived_compact_member(self):
        with tempfile.TemporaryDirectory(dir=HERE.parents[4], prefix='array-audit-parent-') as folder:
            result, work, calls = self.fixture(Path(folder))
            self.assertEqual(result['status'], 'COMPLETE')
            self.assertEqual(calls[0][:2], (b'original', b'recovered'))
            self.assertFalse(any(result['counts'].values()))
            self.assertFalse(result['training_data_admitted'])
            archive = work/'AB_B_B02A_NATIVE.tar'
            self.assertEqual(sha256(archive.read_bytes()).hexdigest(), result['archive']['sha256'])
            with tarfile.open(archive) as tar:
                members = {row.name: tar.extractfile(row).read() for row in tar.getmembers()}
            self.assertEqual(set(members), {'ARRAY_AUDIT.json', 'TERMINAL.json'})
            for row in result['archive']['members']:
                self.assertEqual(sha256(members[row['path']]).hexdigest(), row['sha256'])

    def test_failed_pixel_audit_is_incomplete_with_zero_new_native_cost(self):
        with tempfile.TemporaryDirectory(dir=HERE.parents[4], prefix='array-audit-parent-') as folder:
            result, work, calls = self.fixture(Path(folder), fail=True)
            self.assertEqual(result['status'], 'INCOMPLETE')
            self.assertEqual(result['failure']['message'], 'changed recovered history')
            self.assertFalse((work/'INDEPENDENT_ARRAY_AUDIT/ARRAY_AUDIT.json').exists())
            self.assertEqual(len(calls), 1)
            self.assertFalse(any(result['counts'].values()))

    def test_code_drift_prevents_array_audit(self):
        with tempfile.TemporaryDirectory(dir=HERE.parents[4], prefix='array-audit-parent-') as folder:
            result, _, calls = self.fixture(Path(folder), drift=True)
            self.assertEqual(result['status'], 'INCOMPLETE')
            self.assertEqual(calls, [])
            self.assertEqual(result['failure']['phase'], 'admission')


if __name__ == '__main__':
    unittest.main(verbosity=2)
