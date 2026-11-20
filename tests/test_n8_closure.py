"""Negative tests for the N8 closure checker (R3 of the partial-executor handoff).

Every check added to scripts/n8_closure.py is exercised against a synthetic run built here from
scratch, because the property under test is "this ledger refuses", and the completed N8 runs are the
ones case where nothing is refused. Two things make the file worth having rather than decorative:

  * one clean fixture must produce zero blockers, so each mutated case is charged to its own mutation
    and not to the harness; and
  * each mutated case asserts the blocker text, not merely that something was appended, so a check
    that fires for the wrong reason is caught.

Nothing here touches runs/, GPU or the network. Fixtures live under .runtime and are removed.
"""
import json
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

import n8_closure as n8c            # noqa: E402
import n6c_batched_eval as n6c      # noqa: E402
from spatial.core import digest, file_hash, stable_key  # noqa: E402

CONDITION = {'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]}


def make_checkpoint(path: Path, step: int) -> dict:
    """A checkpoint directory that satisfies student_train.verify_checkpoint's receipt contract."""
    path.mkdir(parents=True)
    names = ('config.json', 'model.safetensors', 'training_state.pt', 'policy_preprocessor.json',
             'policy_postprocessor.json')
    for name in names:
        (path / name).write_bytes((name + ' body ' + str(step)).encode('utf-8'))
    files = {name: file_hash(path / name) for name in names}
    receipt = {'step': step, 'identity_hash': digest({'fixture': str(path)}), 'files': files,
               'validation_l1': 0.1, 'elapsed': 1.0}
    (path / 'checkpoint.json').write_text(json.dumps(receipt), encoding='utf-8')
    return receipt


def trajectory(seed: int, steps: int = 3, hit_at_end: bool = False, start_at_target: bool = False):
    """An array set and the record row that describe the same geometric path."""
    target = np.array([[0.5, 0.5]] * (steps + 1))
    block = np.array([[0.30 + 0.01 * seed, 0.30]] * (steps + 1), dtype=float)
    if start_at_target:
        block[:] = target + np.array([0.004, 0.002])
    if hit_at_end:
        block[-1] = target[-1] + np.array([0.002, 0.001])
    distance = np.linalg.norm(block - target, axis=1)
    zeros = np.zeros(steps + 1)
    arrays = {'t': np.arange(steps + 1) * .1, 'block_xy': block, 'target_xy': target,
              'ee_xy': np.zeros((steps + 1, 2)), 'block_yaw': zeros.copy(),
              'target_yaw': zeros.copy(), 'joint_state': np.zeros((steps + 1, 5)),
              'dxy': distance, 'yaw_error_deg': zeros.copy(), 'coverage': zeros.copy(),
              'action_xy': np.zeros((steps, 2))}
    row = {'steps': steps, 'success': bool(distance[-1] <= .015), 'initial_success':
           bool(distance[0] <= .015), 'timeout': not bool(distance[-1] <= .015),
           'wall_s': 1.0, 'final_dxy': float(distance[-1]),
           'final_yaw_error_deg': float(zeros[-1]), 'coverage': 0.0}
    row['valid'] = not row['initial_success']
    return row, arrays


class Fixture:
    """One synthetic N8-shaped run: two training cells and their two evaluation cells."""

    def __init__(self, tmp: Path, seeds=(4301, 4302), updates=1000, eval_count=4):
        self.root = tmp / ('n8fixture_' + uuid.uuid4().hex[:12])
        self.run = self.root / 'runs' / 'fixture_run'
        self.run.mkdir(parents=True)
        self.config = {'schema': 'n8-replicate-train-eval-v1', 'arms': ['d24'], 'seeds': list(seeds),
                       'updates': updates, 'schedule_updates': None, 'condition': 'home',
                       'eval_seed_base': 90000, 'eval_count': eval_count, 'max_steps': 1000,
                       'batch': 2}
        self.checkpoints = {}
        self.plan = []
        for seed in seeds:
            train = f'train_b_d24_{seed}_r{updates}'
            evaluate = f'eval_i_d24_{seed}_r{updates}'
            checkpoint = self.run / train / 'checkpoints' / f'step_{updates:06d}'
            receipt = make_checkpoint(checkpoint, updates)
            self.checkpoints[evaluate] = receipt
            (self.run / train / 'terminal.json').write_text(json.dumps(
                {'status': 'COMPLETE', 'trained': True, 'updates': updates,
                 'schedule_updates': updates, 'checkpoint': str(checkpoint), 'elapsed': 1.0,
                 'validation_l1': 0.1}), encoding='utf-8')
            self.plan.append({'id': train, 'kind': 'train', 'arm': 'd24', 'seed': seed,
                              'updates': updates, 'schedule_updates': updates})
            self.plan.append({'id': evaluate, 'kind': 'eval', 'arm': 'd24', 'seed': seed,
                              'role': 'final', 'updates': updates, 'schedule_updates': updates,
                              'depends': train, 'checkpoint': str(checkpoint)})
        self.write_manifest()
        for node in self.plan:
            if node['kind'] == 'eval':
                self.build_cell(node)
        self.branch = {'run': str(self.run.relative_to(ROOT)), 'config': None,
                       'recipe': 'fixture'}

    def write_manifest(self):
        (self.run / 'manifest.json').write_text(
            json.dumps({'config': self.config, 'plan': self.plan, 'code': {'fixture': True}}),
            encoding='utf-8')
        complete = sum(1 for n in self.plan)
        trains = [n for n in self.plan if n['kind'] == 'train']
        evals = [n for n in self.plan if n['kind'] == 'eval']
        (self.run / 'terminal.json').write_text(json.dumps(
            {'status': 'COMPLETE', 'nodes': complete, 'complete': complete, 'trains': len(trains),
             'trains_complete': len(trains), 'evals': len(evals), 'evals_complete': len(evals),
             'updates': self.config['updates'], 'eval_count': self.config['eval_count'],
             'episodes_planned': self.config['eval_count'] * len(evals)}), encoding='utf-8')

    def jobs(self, node):
        checkpoint_hash = self.checkpoints[node['id']]['files']['model.safetensors']
        jobs = []
        for seed in range(self.config['eval_seed_base'],
                          self.config['eval_seed_base'] + self.config['eval_count']):
            job = {'variant': 'diffusion', 'condition': CONDITION, 'seed': seed, 'repeat': 0,
                   'inference_seed': 1000000 + seed, 'checkpoint_hash': checkpoint_hash}
            job['key'] = stable_key('student-eval-v1', 'diffusion', CONDITION['id'], seed,
                                    checkpoint_hash)
            jobs.append(job)
        return jobs

    def build_cell(self, node):
        directory = self.run / node['id']
        (directory / 'episodes').mkdir(parents=True)
        (directory / 'traces').mkdir(parents=True)
        jobs = self.jobs(node)
        for index, job in enumerate(jobs):
            row, arrays = trajectory(index, hit_at_end=(index % 3 == 0),
                                     start_at_target=(index == 0))
            row.update({'key': job['key'], 'job_hash': digest(job), 'variant': job['variant'],
                        'condition': job['condition']['id'], 'kind': job['condition']['kind'],
                        'delta': job['condition']['delta'], 'seed': job['seed'],
                        'repeat': job['repeat']})
            n6c.write_record(directory, job, row, arrays)
        gate = {'verdict': 'PASS', 'expected': len(jobs), 'observed': len(jobs), 'errors': [],
                'unexpected': [], 'jobs_hash': digest(jobs), 'max_steps': 1000,
                'checkpoint': node['checkpoint'], 'evaluator': 'fixture-v1', 'batch_size': 2}
        rows = [json.loads((directory / 'episodes' / (j['key'] + '.json')).read_text(encoding='utf-8'))
                for j in jobs]
        gate['valid'] = sum(1 for r in rows if r['valid'])
        gate['successes'] = sum(1 for r in rows if r['valid'] and r['success'])
        analysis = directory / ('analysis_' + uuid.uuid4().hex)
        analysis.mkdir()
        (analysis / 'episodes.csv').write_text('seed,success\n', encoding='utf-8')
        gate['analysis'] = str(analysis)
        (directory / 'gate.json').write_text(json.dumps(gate), encoding='utf-8')
        (directory / 'manifest.json').write_text(json.dumps(
            {'checkpoint': node['checkpoint'],
             'checkpoint_hash': self.checkpoints[node['id']]['files']['model.safetensors'],
             'jobs_hash': digest(jobs), 'max_steps': 1000, 'hours': 2, 'batch': 2,
             'evaluator': 'fixture-v1'}), encoding='utf-8')
        (directory / 'jobs.json').write_text(json.dumps(jobs), encoding='utf-8')
        (directory / 'elapsed.json').write_text(json.dumps({'seconds': 12.0}), encoding='utf-8')
        (directory / 'progress.json').write_text(json.dumps({'status': 'COMPLETE'}), encoding='utf-8')

    def check(self):
        blockers, receipts, inventory = [], {}, {}
        config_path = self.root / 'configs' / 'fixture.json'
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(self.config), encoding='utf-8')
        self.branch['config'] = str(config_path.relative_to(ROOT))
        rows, membership = n8c.check_run(self.branch, blockers, receipts, inventory)
        return rows, blockers, inventory, membership


def edit_json(path, transform):
    """Rewrite one JSON file in the fixture through a mutation, and nothing else."""
    target = Path(path)
    target.write_text(json.dumps(transform(json.loads(target.read_text(encoding='utf-8')))),
                      encoding='utf-8')


class ClosureIntegrityTests(unittest.TestCase):
    """Each mutation is one defect, and only the check that names it may fire."""

    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.tmp = Path(self._temp.name)

    def tearDown(self):
        self._temp.cleanup()

    def run_case(self, **kwargs):
        return Fixture(self.tmp, **kwargs).check()

    def test_a_clean_fixture_is_accepted(self):
        rows, blockers, inventory, membership = self.run_case()
        self.assertEqual(blockers, [], f'the fixture itself must be clean: {blockers}')
        self.assertEqual(len(rows), 4)
        self.assertEqual(membership['planned_nodes'], 4)
        audits = [row['record_audit'] for row in rows if row['kind'] == 'eval']
        self.assertTrue(all(a.startswith('FULL (') for a in audits),
                        f'a clean cell must record a full record audit, not a silence: {audits}')
        self.assertTrue(all(v['record_verification'] for v in inventory.values()))
        evals = [row for row in rows if row['kind'] == 'eval']
        for row in evals:
            self.assertEqual(row['excluded_reset_seeds'], '90000',
                             'the fixture deliberately starts one reset inside the predicate')
            self.assertEqual(row['excluded_resets'], 1)
            self.assertEqual(row['valid'], 3)

    def test_a_shortened_plan_is_refused(self):
        """E0 of this ledger reported whatever the plan listed, so dropping a cell looked like a
        smaller run that closed cleanly rather than a missing cell."""
        fixture = Fixture(self.tmp)
        dropped = [n for n in fixture.plan if n['kind'] == 'eval'][-1]
        fixture.plan = [n for n in fixture.plan if n['id'] != dropped['id']]
        fixture.write_manifest()
        _, blockers, _, _ = fixture.check()
        self.assertTrue(any('plan registers 1 eval nodes' in line for line in blockers), blockers)
        self.assertTrue(any('no eval node for arm d24 seed' in line for line in blockers), blockers)

    def test_a_terminal_that_overstates_completion_is_refused(self):
        """The run summary is a claim about the plan, not a licence: a terminal that reports more
        cells and more episodes than the plan registers must be refused even when every node it does
        name is intact."""
        fixture = Fixture(self.tmp)
        edit_json(fixture.run / 'terminal.json', lambda t: {
            **t, 'nodes': 6, 'complete': 6, 'trains': 3, 'trains_complete': 3,
            'evals': 3, 'evals_complete': 3, 'episodes_planned': 6 * 150})
        _, blockers, _, _ = fixture.check()
        for field in ('nodes=6', 'complete=6', 'trains=3', 'evals=3', 'episodes_planned'):
            self.assertTrue(any(field in line for line in blockers),
                            f'no blocker named terminal {field}: {blockers}')

    def test_an_unregistered_node_directory_is_refused(self):
        fixture = Fixture(self.tmp)
        stray = fixture.run / 'eval_i_d24_9999_r1000'
        (stray / 'episodes').mkdir(parents=True)
        _, blockers, _, _ = fixture.check()
        self.assertTrue(any('holds evidence but the plan does not register it' in line
                            for line in blockers), blockers)

    def test_a_duplicate_job_is_refused(self):
        fixture = Fixture(self.tmp)
        node = [n for n in fixture.plan if n['kind'] == 'eval'][0]
        path = fixture.run / node['id'] / 'jobs.json'
        edit_json(path, lambda jobs: jobs + [jobs[1]])
        _, blockers, _, _ = fixture.check()
        self.assertTrue(any('duplicate job keys' in line for line in blockers), blockers)
        self.assertTrue(any('jobs_hash' in line for line in blockers),
                        'appending a job must also break the recomputed jobs_hash')

    def test_an_altered_record_is_refused(self):
        """A record whose job identity no longer matches is the case where the gate's own counts and
        the file on disk disagree, so both the identity check and the count check have to speak."""
        fixture = Fixture(self.tmp)
        node = [n for n in fixture.plan if n['kind'] == 'eval'][0]
        jobs = json.loads((fixture.run / node['id'] / 'jobs.json').read_text(encoding='utf-8'))
        record = fixture.run / node['id'] / 'episodes' / (jobs[1]['key'] + '.json')
        edit_json(record, lambda r: {**r, 'success': not r['success']})
        _, blockers, _, _ = fixture.check()
        self.assertTrue(any('successes' in line for line in blockers), blockers)
        self.assertTrue(any('record verification failed' in line for line in blockers)
                        or any('success disagrees with final truth' in line for line in blockers),
                        blockers)

    def test_an_altered_trace_is_refused(self):
        fixture = Fixture(self.tmp)
        node = [n for n in fixture.plan if n['kind'] == 'eval'][0]
        jobs = json.loads((fixture.run / node['id'] / 'jobs.json').read_text(encoding='utf-8'))
        record = json.loads((fixture.run / node['id'] / 'episodes'
                             / (jobs[1]['key'] + '.json')).read_text(encoding='utf-8'))
        trace = fixture.run / node['id'] / record['trace']
        trace.write_bytes(trace.read_bytes() + b'tampered')
        _, blockers, _, _ = fixture.check()
        self.assertTrue(any('trace fingerprint mismatch' in line for line in blockers), blockers)

    def test_a_repaced_episode_is_refused(self):
        """Flipping one record's valid flag so the valid and excluded sets no longer partition the
        committed episodes is the altered-exclusion case R3 names."""
        fixture = Fixture(self.tmp)
        node = [n for n in fixture.plan if n['kind'] == 'eval'][0]
        jobs = json.loads((fixture.run / node['id'] / 'jobs.json').read_text(encoding='utf-8'))
        record = fixture.run / node['id'] / 'episodes' / (jobs[0]['key'] + '.json')
        edit_json(record, lambda r: {**r, 'valid': not r['valid']})
        _, blockers, _, _ = fixture.check()
        self.assertTrue(any('do not partition' in line for line in blockers), blockers)
        self.assertTrue(any('initial validity' in line for line in blockers),
                        'the shared verifier must be the one that notices the flag disagreeing')

    def test_a_mismatched_condition_is_refused(self):
        fixture = Fixture(self.tmp)
        fixture.config['condition'] = 'joint_x_p020'
        _, blockers, _, _ = fixture.check()
        self.assertTrue(any('conditions' in line and '!= joint_x_p020' in line
                            for line in blockers), blockers)

    def test_a_drifted_checkpoint_is_refused(self):
        fixture = Fixture(self.tmp)
        node = [n for n in fixture.plan if n['kind'] == 'eval'][0]
        checkpoint = Path(node['checkpoint'])
        (checkpoint / 'model.safetensors').write_bytes(b'different weights')
        _, blockers, _, _ = fixture.check()
        self.assertTrue(any('Checkpoint corruption' in line for line in blockers)
                        or any('checkpoint_hash no longer matches' in line for line in blockers),
                        blockers)

    def test_a_missing_registered_source_is_not_silently_skipped(self):
        original = n8c.SOURCE_FILES
        n8c.SOURCE_FILES = original + ('scripts/this_file_does_not_exist.py',)
        try:
            _, missing = n8c.source_hashes()
        finally:
            n8c.SOURCE_FILES = original
        self.assertEqual(missing, ['scripts/this_file_does_not_exist.py'],
                         'a source that vanished must be named, not dropped from the dict')

    def test_the_exclusion_ledger_records_the_real_ids(self):
        fixture = Fixture(self.tmp)
        rows, blockers, _, _ = fixture.check()
        self.assertEqual(blockers, [], blockers)
        ledger = n8c.exclusions(rows)
        self.assertEqual(len(ledger), 2)
        for entry in ledger:
            ids = [int(s) for s in entry['excluded_reset_seeds'].split()]
            self.assertTrue(ids, 'an exclusion ledger row with no IDs proves nothing')
            self.assertEqual(len(ids), entry['excluded_count'])
            self.assertNotIn(entry['reason'], ('', None))
        for row in rows:
            if row['kind'] != 'eval':
                continue
            self.assertEqual(int(row['valid']) + int(row['excluded_resets']), int(row['observed']))

    def test_the_inventory_names_the_gate_referenced_analysis(self):
        fixture = Fixture(self.tmp)
        rows, blockers, inventory, _ = fixture.check()
        self.assertEqual(blockers, [], blockers)
        for key, entry in inventory.items():
            if entry['kind'] != 'eval':
                continue
            analysis = entry['files']['gate_referenced_analysis']
            self.assertTrue(analysis['present'], key)
            self.assertTrue(analysis['episodes_csv']['present'], key)
            self.assertGreater(analysis['episodes_csv']['sha256'] and 1, 0)
            self.assertEqual(entry['jobs'], 4)
            self.assertIn('trace sha256', entry['record_verification'])


if __name__ == '__main__':
    unittest.main()
