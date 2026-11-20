from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import never_submitted_recovery001 as m
from . import campaign as c
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha, digest

REPORT = m.prepared_recovery.ROOT / 'reports/b1_remaining_kaggle_20261025/never_submitted_recovery001'


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        REPORT.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=REPORT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.unit = self.root / 'unit043'
        (self.unit / 'prepared').mkdir(parents=True)
        (self.unit / 'prepared/notebook.ipynb').write_text('{}')
        self.controller = self.root / 'controller.json'
        self.state = dict(schema='b1.segment-controller.v1', automatic_replay=False,
            stop_requested=False, status='READY_FOR_NEXT_SEGMENT', next_index=43,
            committed_units=[{'unit_id': 'step9000'}], provider_operations=[], budget=105600)
        atomic(self.controller, self.state)
        self.hash = sha(self.controller)
        for number, pid, created in [(21, 29064, 1793024378.447444), (22, 10936, 1793024607.2207334)]:
            atomic(self.root / f'HOST_RESUME{number:03d}.json', dict(pid=pid, created_epoch=created,
                controller_sha256=self.hash, accepted_predecessor=42, entry='scripts/run.ps1 b1-campaign-batch'))
        atomic(self.unit / 'PROGRESS.json', dict(stage='predecessor-upload'))
        (self.root / 'host.resume021.stderr.log').write_text('fixture bridge failure')
        (self.root / 'host.resume022.stdout.log').write_text('fixture UNIT_DIR_EXISTS_RECONCILE_REQUIRED')
        pins = patch.object(m, 'PINS', {name: sha(self.root / name) for name in m.PINS})
        pins.start()
        self.addCleanup(pins.stop)
        self.evidence = dict(dataset_ref='owner/pinned/1')
        self.verify = patch.object(m.prepared_recovery, 'verify', return_value=self.evidence)
        self.verify.start()
        self.addCleanup(self.verify.stop)
        self.native = patch.object(m, 'native_snapshot', return_value=[])
        self.native.start()
        self.addCleanup(self.native.stop)

    def test_actual_unstopped_recovery_only_appends_bound_event(self):
        result = m.resume(self.root, self.hash)
        journal = read(self.unit / 'PREPARED_RESUME.json')
        self.assertEqual(result, dict(self.state, prepared_recovery_events=[digest(journal)]))
        self.assertFalse(journal['stop_cleared'])
        self.assertFalse((self.unit / 'INTERNAL_PREFLIGHT_STOP.json').exists())
        self.assertEqual(len(journal['native_owner_checks']), 2)
        with self.assertRaises(ValueError):
            m.resume(self.root, self.hash)

    def test_native_same_pid_and_creation_rejects_reused_pid_can_pass(self):
        row = dict(pid=29064, created_epoch=1793024378.447, name='pwsh.exe', command_line='old owner')
        with patch.object(m, 'native_snapshot', return_value=[row]):
            with self.assertRaises(ValueError):
                m.resume(self.root, self.hash)
        row['created_epoch'] += 100
        with patch.object(m, 'native_snapshot', return_value=[row]):
            result = m.inspect(self.root, self.hash)
        self.assertEqual(result['ownership'][0]['status'], 'PID_REUSED_DIFFERENT_CREATION')

    def test_orphan_campaign_writer_rejected(self):
        row = dict(pid=99999, created_epoch=1793025000, name='python.exe',
                   command_line='python.exe -u -B -m research.b1_remaining_kaggle_20261025.campaign --batch')
        with patch.object(m, 'native_snapshot', return_value=[row]), self.assertRaises(ValueError):
            m.resume(self.root, self.hash)

    def test_exact_transport_orphan_rejected_unrelated_transport_not_blocked(self):
        row = dict(pid=77777, created_epoch=1793025000, name='python.exe', command_line=
            'python.exe -B -m research.b1_remaining_kaggle_20261025.dataset_transport reconcile --operation '
            + str(self.unit / 'predecessor_operation'))
        with patch.object(m, 'native_snapshot', return_value=[row]), self.assertRaises(ValueError):
            m.resume(self.root, self.hash)
        row['command_line'] = row['command_line'].replace('unit043', 'unit999')
        with patch.object(m, 'native_snapshot', return_value=[row]):
            self.assertEqual(m.inspect(self.root, self.hash)['index'], 43)

    def test_stop_lifecycle_bad_hash_and_verification_fail_without_mutation(self):
        (self.root / 'STOP').touch()
        with self.assertRaises(ValueError):
            m.resume(self.root, self.hash)
        (self.root / 'STOP').unlink()
        (self.unit / 'lifecycle').mkdir()
        with self.assertRaises(ValueError):
            m.resume(self.root, self.hash)
        (self.unit / 'lifecycle').rmdir()
        with self.assertRaises(ValueError):
            m.resume(self.root, '0'*64)
        with patch.object(m.prepared_recovery, 'verify', side_effect=ValueError('original gate failed')):
            with self.assertRaises(ValueError):
                m.resume(self.root, self.hash)
        self.assertEqual(read(self.controller), self.state)
        self.assertFalse((self.unit / 'PREPARED_RESUME.json').exists())

    def test_owner_reappears_under_lock_and_missing_creation_refuse(self):
        row = dict(pid=10936, created_epoch=1793024607.2207334, name='pwsh.exe', command_line='original')
        with patch.object(m, 'native_snapshot', side_effect=[[], [row]]), self.assertRaises(ValueError):
            m.resume(self.root, self.hash)
        record = self.root / 'HOST_RESUME022.json'
        value = read(record)
        value.pop('created_epoch')
        atomic(record, value, replace=True)
        with self.assertRaises((ValueError, KeyError)):
            m.resume(self.root, self.hash)

    def test_interrupted_controller_write_reuses_exact_journal(self):
        original = m.atomic
        def fail(path, value, **kwargs):
            if Path(path) == self.controller:
                raise OSError('fixture interruption')
            return original(path, value, **kwargs)
        with patch.object(m, 'atomic', side_effect=fail), self.assertRaises(OSError):
            m.resume(self.root, self.hash)
        journal = read(self.unit / 'PREPARED_RESUME.json')
        result = m.resume(self.root, self.hash)
        self.assertEqual(journal, read(self.unit / 'PREPARED_RESUME.json'))
        self.assertEqual(result['prepared_recovery_events'], [digest(journal)])

    def test_original_run_unit_consumes_journal_without_prepare_or_upload(self):
        m.resume(self.root, self.hash)
        atomic(self.unit / 'prepared/BINDING.json', {})
        with patch.object(c, 'prepare') as prepare, patch.object(c, 'upload_predecessor') as upload, \
             patch.object(c, 'quota_snapshot', return_value=dict(total=108000, used=108000, reserved=0, free=0)), \
             patch.object(c, 'plan_next', return_value=dict(next_unit_quota_admissible=False)):
            result = c.run_unit(self.root, dict(id='dose120_seed886103/step10000'), 43, None, None,
                                batch=True, reuse_prepared=True)
        self.assertEqual(result['status'], 'QUOTA_GUARD_STOPPED_CAMPAIGN')
        prepare.assert_not_called()
        upload.assert_not_called()
        self.assertFalse((self.unit / 'lifecycle').exists())


if __name__ == '__main__':
    unittest.main()
