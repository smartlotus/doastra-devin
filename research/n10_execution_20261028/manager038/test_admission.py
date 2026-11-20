"""Synthetic source integration tests; only the physics quality predicate is stubbed."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admit_cohorts as a
sys.path.insert(0, str(a.ROOT / 'src'))
from spatial.core import digest


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=a.OUTPUT, prefix='fixture_')
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.design = a.contracts.read_json(a.ROOT / 'plans/20260922_long_term_generalization/PILOT_DESIGN.json')
        self.design['cohorts'] = ['a', 'b']
        self.design['candidate_pool'] = dict.fromkeys(self.design['candidate_pool'], 1)
        self.design['demos_per_model'] = 5
        self.design['allocations'] = ['balanced', 'random']
        self.design['analysis']['primary_contrast'] = {'candidate': 'balanced', 'baseline': 'random'}
        def quality(row):
            if a.adapters.sha(row['path']) != row['sha256']:
                raise ValueError('synthetic bytes changed')
            return {'accepted': row['metadata']['fixture_accepted'], 'reasons': []}
        self.stub = patch.object(a.adapters, 'spatial_modules', return_value=(SimpleNamespace(verify_episode=quality), None, None))
        self.stub.start()
        self.addCleanup(self.stub.stop)
        self.receipts = [self.make(c, 120000 + i * 50) for i, c in enumerate(['a', 'b'])]

    def write(self, path, obj):
        path.write_text(json.dumps(obj), encoding='utf-8')

    def make(self, cohort, first):
        directory = self.base / cohort
        (directory / 'episodes').mkdir(parents=True)
        (directory / 'receipts').mkdir()
        jobs, accepted = [], []
        cells = list(self.design['candidate_pool'])
        for i in range(12):
            job = {'condition': {'id': cells[i % 5]}, 'seed': first + i,
                   'split': 'train' if i < 5 or i >= 10 else 'validation', 'cohort': cohort}
            key = digest(job)
            source = directory / 'episodes' / (key + '.fixture')
            source.write_bytes((cohort + str(i)).encode())
            row = {'id': key, 'source': 'simulation_expert', 'metadata': {
                'job': job, 'capture_rgb': True, 'fixture_accepted': i != 11},
                'condition': job['condition'], 'cell': cells[i % 5], 'seed': first + i,
                'split': job['split'], 'expert_config': {}, 'path': str(source),
                'sha256': a.adapters.sha(source), 'frames': 1}
            self.write(directory / 'receipts' / (key + '.json'), row)
            jobs.append(job)
            if i != 11:
                accepted.append(row)
        self.write(directory / 'manifest.json', {'jobs': jobs, 'config': {}})
        self.write(directory / 'dataset.json', {'source': 'simulation_expert', 'episodes': accepted,
                                               'all_attempts': 12, 'rejected': 1})
        self.write(directory / 'terminal.json', {'status': 'COMPLETE', 'attempted': 12, 'accepted': 11,
                   'dataset_sha256': a.adapters.sha(directory / 'dataset.json')})
        self.write(directory / 'gate.json', {'verdict': 'PASS', 'attempted': 12, 'accepted': 11})
        return a.adapters.import_collection(directory, cohort, self.design['candidate_pool'],
                                             'new_cohort', self.design['seed_windows']['collection'])

    def test_real_import_and_assemble_with_all_attempts(self):
        result = a.admit(self.receipts, self.design)
        self.assertEqual(result['all_attempts']['rows'], 24)
        self.assertEqual(len(result['catalog']), 20)
        self.assertIs(result['execution_enabled'], False)

    def test_rejected_seed_overlap_original_accepts_new_rejects(self):
        changed = copy.deepcopy(self.receipts)
        changed[1]['attempt_ledger'][-1]['seed'] = changed[0]['attempt_ledger'][-1]['seed']
        a.adapters.assemble_catalog(changed, self.design)
        with self.assertRaisesRegex(ValueError, 'crosses cohorts'):
            a.admit(changed, self.design)

    def test_surplus_content_reuse_original_accepts_new_rejects(self):
        changed = copy.deepcopy(self.receipts)
        surplus = next(r for r in changed[1]['attempt_ledger'] if r['accepted'] and r['id'] not in changed[1]['candidate_ids'] + changed[1]['validation_ids'])
        surplus['sha256'] = changed[0]['attempt_ledger'][0]['sha256']
        a.adapters.assemble_catalog(changed, self.design)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            a.admit(changed, self.design)

    def test_forged_catalog_original_accepts_new_rederives(self):
        changed = copy.deepcopy(self.receipts)
        changed[0]['catalog'][0]['frames'] = 999
        a.adapters.assemble_catalog(changed, self.design)
        with self.assertRaisesRegex(ValueError, 'derived import differs'):
            a.admit(changed, self.design)

    def test_holdout_manifest_rejected_without_import_or_dataset_read(self):
        directory = a.ROOT / self.receipts[0]['collection']
        manifest = a.contracts.read_json(directory / 'manifest.json')
        manifest['jobs'][0]['split'] = 'confirmation'
        self.write(directory / 'manifest.json', manifest)
        # A dataset access would fail; admission must reject earlier.
        (directory / 'dataset.json').write_text('DO NOT READ', encoding='utf-8')
        with patch.object(a.adapters, 'import_collection', side_effect=AssertionError('must not import')):
            with self.assertRaisesRegex(ValueError, 'before outcome access'):
                a.admit(self.receipts, self.design)

    def test_historical_import_refused(self):
        self.receipts[0]['purpose'] = 'historical_development'
        with self.assertRaisesRegex(ValueError, 'historical data'):
            a.admit(self.receipts, self.design)

    def test_changed_source_bytes_refused(self):
        (a.ROOT / self.receipts[0]['attempt_ledger'][0]['path']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'bytes changed'):
            a.admit(self.receipts, self.design)


if __name__ == '__main__':
    unittest.main(verbosity=2)
