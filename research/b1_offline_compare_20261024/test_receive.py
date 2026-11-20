import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import unittest
from unittest.mock import patch
from . import test_compare as fixture
from .receive import audit_directory, seal_archive, receive_archive
from .worker import SCOPE_SHA
from research.b1_cloud_eval_20261021.adapter import read, sha


class ReceiveTests(fixture.CompareTests):
    def setUp(self):
        super().setUp()
        scope = read(fixture.INPUT / 'SCOPE.json')
        self.intent = self.output.parent / (self.output.name + '.INTENT.json')
        self.addCleanup(lambda: self.intent.unlink(missing_ok=True))
        self.intent.write_text(json.dumps(dict(scope_sha256=SCOPE_SHA, model_id=scope['allowed_model'],
            queries=16, native_calls=0, optimizer_updates=0, automatic_replay=False)))
        binding = {k: self.result[k] for k in ('root', 'frames', 'model_id', 'model_sha256', 'stats_sha256', 'contract_sha256')}
        (self.output / 'OPENED.json').write_text(json.dumps(binding))
        for i in range(16):
            (self.output / f'FRAME_{i:02d}_STARTED.json').write_text(json.dumps(dict(frame=i, model_sha256=binding['model_sha256'])))

    def audit(self):
        return audit_directory(fixture.INPUT, self.output, self.intent)

    def archive(self):
        # Outside candidate; audit rejects unrelated files inside it.
        path = self.output.parent / (self.output.name + '.tar')
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        ref = seal_archive(fixture.INPUT, self.output, self.intent, path)['archive']
        return path, ref

    def receive(self, path, ref, dest):
        return receive_archive(fixture.INPUT, path, ref['sha256'], ref['bytes'], dest)

    def test_complete_archive_recomputes_metrics_and_never_grants_release(self):
        path, ref = self.archive()
        dest = self.output / 'received'
        audit = self.receive(path, ref, dest)
        self.assertEqual(audit['comparison']['positive_dx_mae_120'], 0)
        self.assertFalse(audit['release_eligible'])
        self.assertFalse(audit['runtime_execution_verified'])
        self.assertEqual(sha(dest / 'output/RESULT.json'), sha(self.output / 'RESULT.json'))
        before = (dest / 'LOCAL_AUDIT.json').read_bytes()
        with self.assertRaises(FileExistsError): self.receive(path, ref, dest)
        self.assertEqual((dest / 'LOCAL_AUDIT.json').read_bytes(), before)

    def test_partial_started_query_is_retained_without_compare_or_replay(self):
        (self.output / 'RESULT.json').unlink()
        for i in range(2, 16):
            (self.output / f'FRAME_{i:02d}_RESULT.json').unlink()
            if i > 2: (self.output / f'FRAME_{i:02d}_STARTED.json').unlink()
        path, ref = self.archive()
        audit = self.receive(path, ref, self.output / 'received')
        self.assertEqual(audit['status'], 'INCOMPLETE_UNKNOWN_NO_REPLAY')
        self.assertEqual(audit['unresolved_started_frames'], [2])
        self.assertNotIn('comparison', audit)
        self.assertFalse(audit['automatic_replay'])

    def test_missing_start_and_foreign_opened_identity_refused(self):
        p = self.output / 'FRAME_03_STARTED.json'; raw = p.read_bytes(); p.unlink()
        with self.assertRaises(ValueError): self.audit()
        p.write_bytes(raw)
        p = self.output / 'OPENED.json'; value = read(p); value['model_id'] = 'foreign'
        p.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'binding'): self.audit()

    def test_intent_wrong_model_and_extra_query_refused(self):
        value = read(self.intent); value['model_id'] = 'foreign'; self.intent.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'intent'): self.audit()
        value['model_id'] = self.result['model_id']; self.intent.write_text(json.dumps(value))
        (self.output / 'FRAME_16_STARTED.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Unexpected'): self.audit()

    def test_rehashed_teacher_mutation_still_refused(self):
        row = read(self.output / 'FRAME_00_RESULT.json'); row['teacher'][0] += 1
        self.write_row(0, row); self.save_result()
        with self.assertRaisesRegex(ValueError, 'teacher'): self.audit()

    def test_bad_digest_and_archive_members_leave_destination_absent(self):
        path, ref = self.archive(); dest = self.output / 'received'
        with self.assertRaises(ValueError): self.receive(path, dict(ref, sha256='0' * 64), dest)
        self.assertFalse(dest.exists())
        for kind in ('duplicate', 'traversal', 'link', 'oversized'):
            with self.subTest(kind=kind):
                with tarfile.open(path, 'w') as tf:
                    info = tarfile.TarInfo('INTENT.json'); raw = self.intent.read_bytes(); info.size = len(raw)
                    tf.addfile(info, io.BytesIO(raw))
                    info = tarfile.TarInfo('../escape' if kind == 'traversal' else 'INTENT.json')
                    if kind == 'link': info.type = tarfile.SYMTYPE; info.linkname = '/outside'
                    if kind == 'oversized': info.size = 128 * 1024 + 1
                    tf.addfile(info, io.BytesIO(b'x' * info.size))
                with self.assertRaises(ValueError):
                    self.receive(path, dict(bytes=path.stat().st_size, sha256=sha(path)), dest)
                self.assertFalse(dest.exists())

    def test_cli_actual_audit_no_torch_import_and_help(self):
        command = ('import sys; from research.b1_offline_compare_20261024.receive import main; '
                   'main(sys.argv[1:]); assert "torch" not in sys.modules')
        args = ['audit', '--inputs', str(fixture.INPUT), '--candidate', str(self.output), '--intent', str(self.intent)]
        done = subprocess.run([sys.executable, '-B', '-c', command, *args], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout)['status'], 'LOCAL_COMPLETE_RESULT_VERIFIED_NOT_RUNTIME_ACCEPTANCE')
        done = subprocess.run([sys.executable, '-B', '-m', 'research.b1_offline_compare_20261024.receive', '--help'], capture_output=True)
        self.assertEqual(done.returncode, 0)

    def test_interrupted_publish_has_no_acceptance_and_cannot_overwrite(self):
        path, ref = self.archive(); dest = self.output / 'received'
        rename = Path.rename
        calls = []
        def interrupted(source, target):
            calls.append(source.name)
            if len(calls) == 2: raise OSError('Simulated local move interruption')
            return rename(source, target)
        with patch.object(Path, 'rename', interrupted):
            with self.assertRaises(OSError): self.receive(path, ref, dest)
        self.assertFalse((dest / 'LOCAL_AUDIT.json').exists())
        self.assertEqual(sha(path), ref['sha256'])
        with self.assertRaises(FileExistsError): self.receive(path, ref, dest)
