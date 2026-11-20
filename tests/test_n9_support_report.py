"""Source-backed support audits and adversarial final-report admission, without policy loading."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'tests')]
import n9_spatial_eval as n9
import n9_spatial_report as report
from spatial.core import digest, file_hash, read_json, write_json
from test_n9_spatial_contract import cell_fixture
from test_n9_spatial_resume import committed_episode


class SupportTests(unittest.TestCase):
    def test_development_campaign_uses_its_own_two_hour_cap(self):
        config = n9.load_config(ROOT / 'configs/n9_recovery_check_dev.json')
        self.assertEqual(config['budget']['total_active_hours_cap'], 72)
        view = n9.rehearsal_view(config)
        self.assertEqual(view['budget']['total_active_hours_cap'], 2)
        self.assertEqual(view['budget']['cell_active_hours_cap'], .5)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ids = [f'id{i}' for i in range(24)]
        rows, catalog = [], {}
        for i, member in enumerate(self.ids):
            path = self.root / f'{member}.npz'
            np.savez(path, block_xy=[[.20 + i * .002, .01]], target_xy=[[.25, 0.]],
                     block_yaw=[0.], target_yaw=[0.])
            rows.append({'id': member, 'seed': i, 'path': str(path), 'sha256': file_hash(path),
                         'split': 'train', 'cell': 'home'})
            catalog[member] = {'source_sha256': file_hash(path)}
        self.dataset = self.root / 'dataset.json'
        write_json(self.dataset, {'source': 'simulation_expert', 'episodes': rows})
        self.bundle = self.root / 'bundle.json'
        write_json(self.bundle, {'dataset': str(self.dataset), 'dataset_hash': file_hash(self.dataset),
                                'train_ids': self.ids, 'catalog': catalog})
        self.split = self.root / 'split.json'
        write_json(self.split, {'arms': {'b_d24': self.ids}})
        self.models = []
        for name in ('act', 'diffusion'):
            manifest = {'ids': self.ids, 'bundle_hash': file_hash(self.bundle), 'validation_ids': ['v']}
            write_json(self.root / name / 'manifest.json', manifest)
            write_json(self.root / name / 'checkpoint/checkpoint.json', {'identity_hash': digest(manifest)})
            self.models.append({'id': name, 'provenance_run': str(self.root.relative_to(ROOT)),
                                'provenance_node': name, 'checkpoint': str(self.root / name / 'checkpoint')})
        self.config = {'bundle': str(self.bundle), 'frozen_manifest': str(self.split),
                       'data_arm': 'd24', 'models': self.models}

    def change_manifest(self, key, value):
        path = self.root / 'diffusion/manifest.json'
        data = read_json(path)
        data[key] = value
        write_json(path, data, overwrite=True)

    def test_geometry_comes_from_selected_source_records(self):
        result = n9.audit_support(self.config)
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual(len(result['initial_geometry']), 24)
        self.assertEqual(result['empirical_support']['target_xy_unique_m'], [[.25, 0.]])
        self.assertAlmostEqual(result['empirical_support']['block_xy_max_m'][0], .246)
        n9.check_support_evidence(result)

    def test_changed_training_ids_refuse(self):
        self.change_manifest('ids', list(reversed(self.ids)))
        with self.assertRaisesRegex(n9.Blocked, 'members or bundle differ'):
            n9.audit_support(self.config)

    def test_changed_bundle_refuses(self):
        self.change_manifest('bundle_hash', 'wrong')
        with self.assertRaisesRegex(n9.Blocked, 'members or bundle differ'):
            n9.audit_support(self.config)

    def test_validation_overlap_refuses(self):
        self.change_manifest('validation_ids', [self.ids[0]])
        with self.assertRaisesRegex(n9.Blocked, 'overlap'):
            n9.audit_support(self.config)

    def test_tampered_source_refuses(self):
        (self.root / 'id0.npz').write_bytes(b'wrong')
        with self.assertRaisesRegex(n9.Blocked, 'source hash changed'):
            n9.audit_support(self.config)

    def test_checkpoint_must_bind_the_training_manifest(self):
        write_json(self.root / 'diffusion/checkpoint/checkpoint.json',
                   {'identity_hash': 'wrong'}, overwrite=True)
        with self.assertRaisesRegex(n9.Blocked, 'checkpoint does not bind'):
            n9.audit_support(self.config)

    def test_missing_source_refuses(self):
        (self.root / 'id0.npz').unlink()
        with self.assertRaises(OSError):
            n9.audit_support(self.config)

    def test_missing_or_changed_frozen_support_refuses(self):
        with self.assertRaisesRegex(n9.Blocked, 'no verified'):
            n9.check_support_evidence({})
        evidence = n9.audit_support(self.config)
        self.change_manifest('validation_ids', ['another'])
        with self.assertRaisesRegex(n9.Blocked, 'changed since the freeze'):
            n9.check_support_evidence(evidence)


class ReportIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / 'run'
        self.config, self.cell, self.identity = cell_fixture(self.root, count=4)
        self.config['evaluation'].update(num_cells=1, num_episodes=4)
        self.directory = self.run / self.cell['id']
        self.jobs = n9.cell_jobs(self.identity, 'diffusion')
        write_json(self.directory / 'manifest.json', self.identity)
        write_json(self.directory / 'jobs.json', self.jobs)
        write_json(self.directory / 'batches.json', n9.batch_plan(self.jobs, 2))
        for i, job in enumerate(self.jobs):
            committed_episode(self.directory, job, success=i == 0)
        gate = n9.verify_records(self.directory, self.jobs)
        gate.update(jobs_hash=digest(self.jobs), excluded_reset_seeds=[],
                    checkpoint=self.config['models'][0]['checkpoint'])
        write_json(self.directory / 'gate.json', gate)
        frozen = {'schema': 'n9-frozen-protocol-v1', 'verdict': 'PASS', 'config': self.config,
                  'cells': n9.matrix(self.config),
                  'matrix_digest': n9.matrix_digest(self.config, n9.matrix(self.config)),
                  'checkpoints': {'m': {'processors': self.identity['processors']}},
                  'code_fingerprint': self.identity['code']}
        write_json(self.run / 'frozen_protocol.json', frozen)

    def result(self, final=True):
        return report.report(self.run, self.config, final)

    def test_valid_evidence_is_final_and_does_not_depend_on_current_code_identity(self):
        with patch.object(n9, 'code_fingerprint', return_value={'new': 'source'}):
            payload = self.result()
        self.assertEqual(payload['cells_pass'], 1)
        self.assertEqual(payload['episodes_attempted'], 4)
        self.assertEqual(payload['marginals'][0]['successes'], 1)
        self.assertIn('frozen_protocol.json', payload['input_hashes'])

    def test_stale_pass_without_records_refuses_final(self):
        for path in (self.directory / 'episodes').iterdir():
            path.unlink()
        with self.assertRaisesRegex(ValueError, 'incomplete matrix'):
            self.result()
        self.assertEqual(self.result(False)['episodes_attempted'], 0)

    def test_one_missing_record_is_not_a_policy_miss(self):
        (self.directory / 'episodes' / f'{self.jobs[0]["key"]}.json').unlink()
        row = self.result(False)['marginals'][0]
        self.assertEqual(row['missing_records'], 1)
        self.assertEqual(row['valid'], 3)
        with self.assertRaises(ValueError):
            self.result()

    def test_trace_tampering_refuses(self):
        path = next((self.directory / 'traces').iterdir())
        path.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            self.result()
        self.assertEqual(self.result(False)['cells_pass'], 0)

    def test_duplicate_episode_refuses(self):
        path = next((self.directory / 'episodes').iterdir())
        (path.parent / 'duplicate.json').write_bytes(path.read_bytes())
        with self.assertRaises(ValueError):
            self.result()

    def test_gate_counts_cannot_replace_raw_counts(self):
        path = self.directory / 'gate.json'
        gate = read_json(path)
        gate['successes'] = 4
        write_json(path, gate, overwrite=True)
        with self.assertRaises(ValueError):
            self.result()
        self.assertEqual(self.result(False)['marginals'][0]['successes'], 1)

    def test_altered_batch_membership_refuses(self):
        path = self.directory / 'batches.json'
        groups = read_json(path)
        groups[0]['slots'].reverse()
        write_json(path, groups, overwrite=True)
        with self.assertRaises(ValueError):
            self.result()

    def test_current_config_mismatch_refuses(self):
        config = copy.deepcopy(self.config)
        config['conditions'][0]['delta'] = [.01, 0.]
        with self.assertRaisesRegex(ValueError, 'frozen protocol'):
            report.report(self.run, config, True)

    def test_stale_gate_in_memory_does_not_bypass_final_admission(self):
        rows = report.collect(self.run, self.config, read_json(self.run / 'frozen_protocol.json'))
        rows[0]['episodes'] = {}
        with patch.object(report, 'collect', return_value=rows):
            with self.assertRaises(ValueError):
                self.result()

    def test_second_export_refuses_without_changing_first(self):
        payload = self.result()
        out = self.root / 'report'
        paths = report.write_outputs(out, payload)
        hashes = [file_hash(path) for path in paths]
        with self.assertRaises(FileExistsError):
            report.write_outputs(out, payload)
        self.assertEqual(hashes, [file_hash(path) for path in paths])

    def test_partial_records_keep_original_reset_blocks(self):
        cells = {'home': {'episodes': {s: {'valid': True, 'success': False} for s in (0, 2, 3)},
                          'reset_blocks': [[0, 1], [2, 3]]},
                 'joint': {'kind': 'joint', 'episodes': {
                     s: {'valid': True, 'success': True} for s in (0, 2, 3)}}}
        result = report.block_tables(cells, self.config)
        self.assertEqual(result['joint']['block_seeds'], [[0, 1], [2, 3]])
        self.assertEqual([b['pairs'] for b in result['joint']['blocks']], [1, 2])

    def test_one_development_direction_is_not_a_four_direction_mean(self):
        config = {'conditions': [{'id': 'joint_x_p020', 'kind': 'joint', 'axis': 'x', 'radius_mm': 20}]}
        rows = [{'model_id': 'm', 'condition_id': 'joint_x_p020', 'risk_difference': .5,
                 'pairs': 20, 'gain': 10, 'loss': 0}]
        result = report.directional_means(rows, config)
        self.assertIsNone(result[0]['mean_risk_difference'])
        self.assertEqual(result[0]['directions_expected'], 4)


if __name__ == '__main__':
    unittest.main()
