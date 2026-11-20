"""Scheduled STOP and evidence capture use synthetic records; no policy or global marker is used."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'tests')]
import n9_spatial_eval as n9
import n9_recovery_check as check
from spatial.backend import FakeBackend
from spatial.core import digest, file_hash, read_json, write_json
from test_n9_spatial_contract import PROCESSORS
from test_n9_spatial_resume import committed_episode


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)
        self.run, self.control = self.tmp / 'run', self.tmp / 'control'
        self.control.mkdir()
        self.config = n9.load_config(ROOT / 'plans/20260922_n9_delivery/RECOVERY_RECHECK_CONFIG.json')
        self.config['rehearsal']['root'] = str(self.run.relative_to(ROOT))
        self.config['recovery_probe'] = {'cell': 'eval9_diffusion_d24_4301_home', 'after_batch': 1}
        n9.validate(self.config)
        self.path = self.tmp / 'config.json'
        write_json(self.path, self.config)
        self.view = n9.rehearsal_view(self.config)
        self.cells = n9.matrix(self.view)
        self.target = self.cells[1]
        self.batches_run = []
        self.progress_seen = []
        batches_run = self.batches_run
        progress_seen = self.progress_seen

        class Backend:
            def __init__(self, checkpoint):
                pass

            def rollout(self, jobs, max_steps, progress=None):
                batches_run.append([job['seed'] for job in jobs])
                progress_seen.append(callable(progress))
                if progress:progress(1,max_steps,len(jobs),len(jobs))
                for job in jobs:
                    row, arrays = FakeBackend().episode(job, max_steps)
                    yield job, row, arrays

            def close(self):
                pass

        self.addCleanup(patch.stopall)
        patch.object(n9, 'processor_hashes', return_value=PROCESSORS).start()
        patch.object(n9.batched, 'BatchRollout', Backend).start()
        self.project_stop_before = file_hash(ROOT / 'STOP') if (ROOT / 'STOP').exists() else None

    def tearDown(self):
        after = file_hash(ROOT / 'STOP') if (ROOT / 'STOP').exists() else None
        self.assertEqual(self.project_stop_before, after)

    def cell(self, cell):
        model = n9.model_of(self.view, cell['model_id'])
        identity = n9.cell_identity(self.view, cell, model,
            n9.condition_of(self.view, cell['condition_id']),
            {'processors': PROCESSORS, 'code': n9.code_fingerprint(),
             'seed_base': self.view['evaluation']['seed_base'], 'count': 20})
        jobs = n9.cell_jobs(identity, model['mode'])
        directory = self.run / cell['id']
        write_json(directory / 'manifest.json', identity)
        write_json(directory / 'jobs.json', jobs)
        write_json(directory / 'batches.json', n9.batch_plan(jobs, model['batch']))
        for job in jobs:
            committed_episode(directory, job)
        gate = n9.verify_records(directory, jobs)
        gate.update(jobs_hash=digest(jobs), excluded_reset_seeds=[], checkpoint=model['checkpoint'])
        write_json(directory / 'gate.json', gate)
        write_json(directory / 'elapsed.json', {'seconds': 10.})

    def pause(self):
        self.cell(self.cells[0])
        with self.assertRaises(n9.batched.Paused):
            n9.evaluate_cell(self.run, self.target, self.view, control_root=self.control)
        write_json(self.run / 'state.json', {'children': [], 'active_since': None, 'used_seconds': 11.})
        write_json(self.run / 'heartbeat.json', {'status': 'PAUSED', 'cells_complete': 1})
        return check.capture_paused(self.run, self.path)

    def resume(self, snapshot):
        self.snapshot_path = self.tmp / 'paused.json'
        write_json(self.snapshot_path, snapshot)
        (self.control / 'STOP').unlink()
        n9.evaluate_cell(self.run, self.target, self.view, control_root=self.control)
        for cell in self.cells[2:]:
            self.cell(cell)
        elapsed = sum(read_json(self.run / cell['id'] / 'elapsed.json')['seconds'] for cell in self.cells)
        write_json(self.run / 'state.json', {'children': [], 'active_since': None,
                                           'used_seconds': elapsed + 1}, overwrite=True)
        write_json(self.run / 'heartbeat.json', {'status': 'COMPLETE', 'cells_complete': 4}, overwrite=True)
        return check.verify_complete(self.run, self.path, self.snapshot_path)

    def test_one_scheduled_stop_preserves_first_batch_then_only_runs_second(self):
        snapshot = self.pause()
        self.assertEqual((snapshot['committed'], snapshot['expected']), (10, 20))
        self.assertEqual(len(self.batches_run), 1)
        accepted = self.resume(snapshot)
        self.assertEqual(len(self.batches_run), 2)
        self.assertTrue(all(self.progress_seen))
        self.assertEqual(self.batches_run, [list(range(90940, 90950)), list(range(90950, 90960))])
        self.assertEqual(accepted['verdict'], 'PASS')
        self.assertEqual(accepted['episodes'], 80)
        self.assertFalse((self.control / 'STOP').exists())

    def test_formal_config_rejects_a_recovery_probe(self):
        self.config['development_only'] = False
        with self.assertRaisesRegex(ValueError, 'development-only'):
            n9.validate(self.config)

    def test_probe_cannot_target_the_last_batch_or_an_unregistered_cell(self):
        for cell, batch in [('eval9_diffusion_d24_4301_home', 2), ('missing', 1)]:
            changed = copy.deepcopy(self.config)
            changed['recovery_probe'] = {'cell': cell, 'after_batch': batch}
            with self.assertRaisesRegex(ValueError, 'before its last batch'):
                n9.validate(changed)

    def test_global_control_marker_is_not_an_allowed_probe_target(self):
        with self.assertRaisesRegex(n9.Blocked, 'isolated control root'):
            n9.evaluate_cell(self.run, self.target, self.view, control_root=ROOT)

    def test_capture_refuses_a_running_snapshot(self):
        self.pause()
        write_json(self.run / 'state.json', {'children': [{'pid': 1}], 'active_since': 1,
                                           'used_seconds': 11}, overwrite=True)
        with self.assertRaisesRegex(ValueError, 'not halted'):
            check.capture_paused(self.run, self.path)

    def test_capture_refuses_a_completed_cell(self):
        snapshot = self.pause()
        self.resume(snapshot)
        write_json(self.run / 'heartbeat.json', {'status': 'PAUSED', 'cells_complete': 4}, overwrite=True)
        write_json(self.control / 'STOP', {})
        with self.assertRaisesRegex(ValueError, 'incomplete batch prefix'):
            check.capture_paused(self.run, self.path)

    def test_changed_config_refuses_capture(self):
        self.pause()
        changed = copy.deepcopy(self.config)
        changed['rehearsal']['seed_base'] += 20
        write_json(self.path, changed, overwrite=True)
        with self.assertRaisesRegex(ValueError, 'does not bind'):
            check.capture_paused(self.run, self.path)

    def test_changed_committed_bytes_refuse_acceptance(self):
        snapshot = self.pause()
        self.resume(snapshot)
        path = next((self.run / self.cells[0]['id'] / 'episodes').glob('*.json'))
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'committed bytes changed'):
            check.verify_complete(self.run, self.path, self.snapshot_path)

    def test_final_gate_tampering_refuses_acceptance(self):
        snapshot = self.pause()
        self.resume(snapshot)
        path = self.run / self.cells[-1]['id'] / 'gate.json'
        row = read_json(path)
        row['successes'] = 100
        write_json(path, row, overwrite=True)
        with self.assertRaisesRegex(ValueError, 'gate disagrees'):
            check.verify_complete(self.run, self.path, self.snapshot_path)

    def test_runtime_drift_refuses_acceptance(self):
        snapshot = self.pause()
        self.resume(snapshot)
        with patch.object(n9, 'n9_source_manifest', return_value={'runtime': {'changed': 'hash'}}):
            with self.assertRaisesRegex(ValueError, 'runtime changed'):
                check.verify_complete(self.run, self.path, self.snapshot_path)

    def test_reset_time_accounting_refuses_acceptance(self):
        snapshot = self.pause()
        self.resume(snapshot)
        write_json(self.run / 'state.json', {'children': [], 'active_since': None,
                                           'used_seconds': 1}, overwrite=True)
        with self.assertRaisesRegex(ValueError, 'did not advance'):
            check.verify_complete(self.run, self.path, self.snapshot_path)

    def recovery_receipt(self):
        snapshot = self.pause()
        accepted = self.resume(snapshot)
        receipt_path = self.tmp / 'acceptance.json'
        write_json(receipt_path, accepted)
        formal = n9.load_config()
        formal['acceptance_evidence']['recovery'] = {
            'receipt': str(receipt_path.relative_to(ROOT)), 'config': str(self.path.relative_to(ROOT)),
            'run': str(self.run.relative_to(ROOT)), 'snapshot': str(self.snapshot_path.relative_to(ROOT))}
        return formal, receipt_path

    def test_real_synthetic_recovery_reproduces_for_freeze_and_launch_gate(self):
        formal, receipt = self.recovery_receipt()
        bound = n9.verify_recovery_acceptance(formal)
        self.assertEqual(bound['episodes'], 80)
        self.assertEqual(n9.check_recovery_acceptance(bound, formal), bound)
        receipt.write_bytes(receipt.read_bytes() + b' ')
        with self.assertRaisesRegex(n9.Blocked, 'changed since the freeze'):
            n9.check_recovery_acceptance(bound, formal)

    def test_pass_string_cannot_replace_recovery_evidence(self):
        formal, receipt = self.recovery_receipt()
        write_json(receipt, {'verdict': 'PASS'}, overwrite=True)
        with self.assertRaisesRegex(n9.Blocked, 'not an accepted strict check'):
            n9.verify_recovery_acceptance(formal)

    def test_tampered_final_records_invalidate_recovery_acceptance(self):
        formal, receipt = self.recovery_receipt()
        path = next((self.run / self.cells[-1]['id'] / 'episodes').glob('*.json'))
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(n9.Blocked, 'no longer reproduces'):
            n9.verify_recovery_acceptance(formal)

    def test_missing_recovery_blocks_freeze_before_writing_a_protocol(self):
        formal = n9.load_config()
        # The branch under test is "no receipt, no freeze", so the evidence must point at paths
        # that do not exist. Loading the project config unchanged tied this test to the real
        # reports tree: once the genuine intra-cell recovery receipt landed there (2026-09-22),
        # the gate quite correctly refused for a different reason and this test stopped
        # exercising a missing receipt at all.
        formal['acceptance_evidence']['recovery'] = {
            name: str((self.tmp / f'absent_recovery_{name}.json').relative_to(ROOT))
            for name in ('receipt', 'config', 'run', 'snapshot')}
        config_path = self.tmp / 'formal.json'
        write_json(config_path, formal)
        destination = self.tmp / 'runs/n9_not_ready'
        with patch.object(n9, 'audit_seeds', return_value={'verdict':'FREE_AS_FAR_AS_THE_SOURCES_SHOW'}), \
             patch.object(n9, 'audit_geometry', return_value={'verdict':'PASS'}), \
             patch.object(n9, 'disk_estimate', return_value={'fits':True}), \
             patch.object(n9, 'checkpoint_audit', return_value={}), \
             patch.object(n9, 'acceptance_evidence', return_value={}), \
             patch.object(n9, 'audit_support', return_value={}):
            with self.assertRaisesRegex(n9.Blocked, 'recovery pending'):
                n9.freeze(formal, destination, config_path, root=self.tmp)
        self.assertFalse((destination / 'frozen_protocol.json').exists())

    def test_lock_for_another_run_does_not_make_archived_recovery_active(self):
        self.pause()
        path = self.tmp / 'isolated.lock'
        write_json(path, {'run': str(self.tmp / 'other')})
        self.assertIsNone(check.require_quiescent(self.run, path)['active_since'])
        write_json(path, {'run': str(self.run)}, overwrite=True)
        with self.assertRaisesRegex(ValueError, 'coordinator lock'):
            check.require_quiescent(self.run, path)


if __name__ == '__main__':
    unittest.main()
