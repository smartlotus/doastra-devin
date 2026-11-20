"""Real CPU child failures and generated-cell finally behavior; no cloud calls."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from . import notebook as n


class FinallyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(n.__file__).parent)
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.home, self.out = self.base / 'home', self.base / 'output'
        self.identity = dict(notebook_uuid='33333333-3333-4333-8333-333333333333',
            endpoint='lotus30/act-new-scope-fixture/version/1', task_id='ACT-NEW-SCOPE-FIXTURE')

    def compose(self, body, **changes):
        source = ('import os, subprocess, sys\nfrom pathlib import Path\nassignment=' + repr(self.identity) +
            '\nos.environ.update(ACT_RECOVERY351_FRESH_HOME=' + repr(str(self.home)) +
            ', ACT_RECOVERY351_OUTPUT=' + repr(str(self.out)) + ')\n' + body)
        document = dict(cells=[dict(cell_type='code', source=source.splitlines(keepends=True))])
        options = dict(source_sha256=n.digest(source.encode()), nonce=self.identity['notebook_uuid'],
            endpoint=self.identity['endpoint'], task_id=self.identity['task_id'],
            home=str(self.home), output=str(self.out))
        options.update(changes)
        result, receipt = n.instrument(document, **options)
        self.assertEqual(receipt['provider_calls'], 0)
        self.assertEqual(receipt['original_cell_executions'], 1)
        return ''.join(result['cells'][0]['source'])

    def child(self, statement):
        self.home.mkdir()
        sentinel = self.base / 'executions'
        script = self.base / 'child.py'
        script.write_text('from pathlib import Path\n' +
            'with Path(' + repr(str(sentinel)) + ').open("a") as f: f.write("once\\n")\n' +
            'Path(' + repr(str(self.home / 'RUNTIME.private.log')) + ').write_text(' +
            repr('Traceback (most recent call last):\n  File "/private/setup.py", line 71, in run\nRuntimeError: STOP\nsecret=DO_NOT_EXPORT\n') + ')\n' + statement)
        return script, sentinel

    def evidence(self):
        return json.loads((self.out / 'RECOVERY_EVIDENCE.json').read_bytes())

    def test_child_exception_nonzero_preserves_exit_and_exports_once(self):
        script, sentinel = self.child('raise RuntimeError("child exception")\n')
        code = self.compose('rc=subprocess.run([sys.executable,' + repr(str(script)) + '], check=False, capture_output=True).returncode\nraise SystemExit(rc)\n')
        with self.assertRaises(SystemExit) as cm:
            exec(code, {})
        self.assertEqual(cm.exception.code, 1)
        self.assertEqual(sentinel.read_text(), 'once\n')
        evidence = self.evidence()
        self.assertEqual(evidence['execution'], dict(state='RAISED', error_type='SystemExit', exit_code=1))
        self.assertEqual(evidence['files']['RUNTIME.private.log']['traceback_frames'], [dict(file='setup.py', line=71)])
        self.assertIn('STOP', evidence['files']['RUNTIME.private.log']['observed_markers'])
        self.assertNotIn('DO_NOT_EXPORT', json.dumps(evidence))
        self.assertFalse(evidence['provider_release_confirmed'])

    def test_original_check_true_child_failure_still_exports(self):
        script, sentinel = self.child('raise SystemExit(7)\n')
        code = self.compose('subprocess.run([sys.executable,' + repr(str(script)) + '], check=True)\n')
        with self.assertRaises(subprocess.CalledProcessError) as cm:
            exec(code, {})
        self.assertEqual(cm.exception.returncode, 7)
        self.assertEqual(sentinel.read_text(), 'once\n')
        self.assertEqual(self.evidence()['execution']['error_type'], 'CalledProcessError')

    def test_process_creation_exception_exports_with_no_home(self):
        code = self.compose('subprocess.run([' + repr(str(self.base / 'missing-executable')) + '], check=False)\n')
        with self.assertRaises(FileNotFoundError):
            exec(code, {})
        self.assertEqual(self.evidence()['files']['RUNTIME.private.log']['state'], 'MISSING')
        self.assertFalse(self.home.exists())

    def test_setup_failure_before_child_exports_and_preserves_object(self):
        error = ValueError('setup identity rejected')
        code = self.compose('raise expected_error\n')
        with self.assertRaises(ValueError) as cm:
            exec(code, dict(expected_error=error))
        self.assertIs(cm.exception, error)
        self.assertEqual(self.evidence()['execution']['error_type'], 'ValueError')

    def test_real_child_timeout_is_preserved_and_evidence_collected(self):
        code = self.compose('subprocess.run([sys.executable,"-c","import time; time.sleep(1)"], timeout=0.02)\n')
        with self.assertRaises(subprocess.TimeoutExpired):
            exec(code, {})
        self.assertEqual(self.evidence()['execution']['error_type'], 'TimeoutExpired')

    def test_export_failure_does_not_mask_original(self):
        self.out.mkdir()
        (self.out / 'RECOVERY_EVIDENCE.json').write_text('original')
        code = self.compose('raise SystemExit(9)\n')
        with contextlib.redirect_stdout(io.StringIO()) as stdout, self.assertRaises(SystemExit) as cm:
            exec(code, {})
        self.assertEqual(cm.exception.code, 9)
        self.assertIn('EXPORT_FAILED', stdout.getvalue())
        self.assertEqual((self.out / 'RECOVERY_EVIDENCE.json').read_text(), 'original')

    def test_success_has_no_invented_exit_or_release(self):
        exec(self.compose('pass\n'), {})
        self.assertEqual(self.evidence()['execution'], dict(state='RETURNED'))
        self.assertFalse(self.evidence()['automatic_replay'])

    def test_closed_identity_hash_and_paths_refused(self):
        for changes in (dict(nonce=next(iter(n.CLOSED_NONCES))),
                        dict(endpoint=next(iter(n.CLOSED_REFS))),
                        dict(task_id='ACT-RECOVERY351-20261027'),
                        dict(source_sha256='0' * 64), dict(home='wrong')):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.compose('pass\n', **changes)

    def test_sparse_large_log_reads_only_tail(self):
        self.home.mkdir()
        path = self.home / 'RUNTIME.private.log'
        with path.open('wb') as stream:
            stream.seek(8 * 1024**2)
            stream.write(b'RuntimeError: CHILD_FAILURE\n')
        exec(self.compose('pass\n'), {})
        evidence = self.evidence()
        log = evidence['files']['RUNTIME.private.log']
        self.assertEqual(log['sampled_bytes'], n.diagnostic_file_cap)
        self.assertTrue(log['truncated'])
        self.assertEqual(evidence['bytes_sampled'], n.diagnostic_file_cap)

    def test_current_generated_notebook_subprocess_exception_reaches_finally(self):
        from research.act_continuation_20261027.recovery351.deployment003_launch import launch
        value = dict(packet={'sha256': n.digest(b'packet')}, cold={'sha256': n.digest(b'boot')},
                     input_dataset='lotus30/input', grant_dataset='lotus30/grant')
        original = launch._notebook(value, self.identity, self.identity['notebook_uuid'])
        source = ''.join(original['cells'][0]['source'])
        # Only redirect explicit filesystem literals into this isolated fixture.
        nonce = self.identity['notebook_uuid'].replace('-', '')
        packet, boot = self.base / 'packet.bin', self.base / 'cold_boot.py'
        packet.write_bytes(b'packet'); boot.write_bytes(b'boot')
        substitutions = {
            '/kaggle/input/datasets/lotus30/input/' + launch.PACKET_NAME: str(packet),
            '/kaggle/input/datasets/lotus30/input/cold_boot.py': str(boot),
            '/tmp/act_recovery351_assignment_' + nonce + '.json': str(self.base / 'assignment.json'),
            '/tmp/act_recovery351_' + nonce: str(self.home),
            '/kaggle/working/act_recovery351_' + nonce: str(self.out)}
        for old, new in substitutions.items():
            source = source.replace(repr(old), repr(new))
        original['cells'][0]['source'] = source.splitlines(keepends=True)
        # Current check=False still skips its trailing collector if run itself raises.
        error = OSError('process creation fixture')
        with mock.patch('subprocess.run', side_effect=error) as child:
            with self.assertRaises(OSError):
                exec(source, {})
            self.assertEqual(child.call_count, 1)
        self.assertFalse(self.out.exists())
        wrapped, composition = n.instrument(original, source_sha256=n.digest(source.encode()),
            nonce=self.identity['notebook_uuid'], endpoint=self.identity['endpoint'],
            task_id=self.identity['task_id'], home=str(self.home), output=str(self.out))
        self.assertTrue(composition['legacy_collector_replaced'])
        self.assertNotIn('data = p.read_bytes()', ''.join(wrapped['cells'][0]['source']))
        with mock.patch('subprocess.run', side_effect=error) as child:
            with self.assertRaises(OSError) as cm:
                exec(''.join(wrapped['cells'][0]['source']), {})
            self.assertEqual(child.call_count, 1)
        self.assertIs(cm.exception, error)
        self.assertEqual(self.evidence()['execution']['error_type'], 'OSError')
        (self.out / 'RECOVERY_EVIDENCE.json').unlink()
        self.out.rmdir()
        with mock.patch('subprocess.run', return_value=subprocess.CompletedProcess([], 7)) as child:
            with self.assertRaises(SystemExit) as cm:
                exec(''.join(wrapped['cells'][0]['source']), {})
            self.assertEqual(child.call_count, 1)
        self.assertEqual(cm.exception.code, 7)
        self.assertEqual(self.evidence()['execution']['exit_code'], 7)


if __name__ == '__main__':
    unittest.main()
