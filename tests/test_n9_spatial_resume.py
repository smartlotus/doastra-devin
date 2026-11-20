"""N9 resume, atomicity and budget tests.

The properties under test are the ones a 53-hour matrix lives or dies by, and all of them are reachable
without a GPU:

  * a cell whose records are all committed returns its existing gate without loading a model, which is
    what makes a restart cheap instead of another 1,000-step rollout;
  * a committed episode is never rewritten, and an episode file that no job asked for is refused;
  * the per-cell time budget accumulates across resumes instead of resetting when the process exits;
  * the campaign cap stops the coordinator at a cell boundary, and a coordinator that still records a
    live child refuses to start rather than running two writers;
  * a freeze is written once, and the campaign budget check runs before the expensive re-verification
    of a checkpoint.

The one thing not covered here is the STOP marker. Clearing it is part of an authorised launch, so
testing it would mean creating and deleting the project-wide pause file, which could silently clear a
pause an operator really asked for. The batch loop checks it at every boundary in
`n9_spatial_eval.evaluate_cell`, and that path is exercised by the rehearsal, not by a unit test.
"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

import n9_spatial_eval as n9                     # noqa: E402
import n6c_batched_eval as batched               # noqa: E402
from spatial.core import digest, inside, read_json, write_json  # noqa: E402

sys.path.insert(0, str(ROOT / 'tests'))
from test_n9_spatial_contract import cell_fixture, synthetic_checkpoint  # noqa: E402

CONDITION = {'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]}


def simulator_available() -> bool:
    """A freeze opens the simulator, so these two cases need the read-only MuJoCo environment.

    The project interpreter under scripts/run.ps1 has it; a bare system interpreter does not. The
    reason is reported as a skip rather than a pass, exactly as the two existing integration modules
    do for SPATIAL_INTEGRATION.
    """
    try:
        env = n9._open_env()
    except Exception:
        return False
    env[0].close()
    return True


def committed_episode(directory, job, steps=4, success=False):
    """One record and trace written through the same writer the evaluator uses."""
    target = np.array([[0.5, 0.5]] * (steps + 1))
    block = np.array([[0.30, 0.30]] * (steps + 1))
    if success:
        block[-1] = target[-1] + np.array([0.002, 0.001])
    distance = np.linalg.norm(block - target, axis=1)
    zeros = np.zeros(steps + 1)
    arrays = {'t': np.arange(steps + 1) * .1, 'block_xy': block, 'target_xy': target,
              'ee_xy': np.zeros((steps + 1, 2)), 'block_yaw': zeros.copy(),
              'target_yaw': zeros.copy(), 'joint_state': np.zeros((steps + 1, 5)),
              'dxy': distance, 'yaw_error_deg': zeros.copy(), 'coverage': zeros.copy(),
              'action_xy': np.zeros((steps, 2))}
    row = {'steps': steps, 'success': bool(distance[-1] <= .015),
           'initial_success': bool(distance[0] <= .015), 'timeout': True, 'wall_s': 2.0,
           'final_dxy': float(distance[-1]), 'final_yaw_error_deg': 0.0, 'coverage': 0.0}
    row['valid'] = not row['initial_success']
    return batched.write_record(directory, job, row, arrays)


class CompletedCellTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.tmp = Path(self._temp.name)
        self.run = self.tmp / 'runs' / 'n9_resume_fixture'
        self.run.mkdir(parents=True)
        self.config, self.cell, self.frozen = cell_fixture(self.tmp, count=4)
        self.directory = self.run / self.cell['id']
        self.directory.mkdir(parents=True)
        self.jobs = n9.cell_jobs(self.frozen, 'diffusion')
        write_json(self.directory / 'manifest.json', self.frozen)
        write_json(self.directory / 'jobs.json', self.jobs)
        write_json(self.directory / 'batches.json', n9.batch_plan(self.jobs, 2))

    def tearDown(self):
        self._temp.cleanup()

    def write_gate(self, verdict='PASS'):
        rows = [read_json(self.directory / 'episodes' / f"{job['key']}.json") for job in self.jobs]
        write_json(self.directory / 'gate.json', {
            'verdict': verdict, 'expected': len(self.jobs), 'observed': len(rows),
            'errors': [], 'unexpected': [], 'valid': sum(1 for row in rows if row['valid']),
            'successes': sum(1 for row in rows if row['valid'] and row['success']),
            'checkpoint': self.config['models'][0]['checkpoint'],
            'jobs_hash': digest(self.jobs), 'evaluator': n9.EVALUATOR_DIFFUSION,
            'batch_size': 2, 'excluded_reset_seeds': [], 'max_steps': 1000})

    def test_a_committed_cell_returns_its_gate_without_touching_a_model(self):
        for job in self.jobs:
            self.assertEqual(committed_episode(self.directory, job), 'written')
        self.write_gate()
        gate = n9.evaluate_cell(self.run, self.cell, self.config)
        self.assertEqual(gate['verdict'], 'PASS')
        self.assertEqual(gate['observed'], 4)

    def test_a_committed_record_is_never_rewritten(self):
        """`write_record` returns 'reused' and leaves the bytes alone; a resume must not drift a
        finished episode into a slightly different one."""
        job = self.jobs[0]
        committed_episode(self.directory, job)
        path = self.directory / 'episodes' / f"{job['key']}.json"
        before = path.read_bytes()
        trace_before = next((self.directory / 'traces').glob('*.npz')).read_bytes()
        self.assertEqual(committed_episode(self.directory, job, steps=9), 'reused')
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(next((self.directory / 'traces').glob('*.npz')).read_bytes(), trace_before)

    def test_an_orphan_episode_stops_the_cell_from_being_accepted(self):
        """A gate over records the verifier cannot vouch for is not a shortcut.

        The early return needs both the gate file and a clean audit, so an episode file that no job
        asked for forces the cell back through the pipeline and, at the end of it, through the gate
        that refuses. Under an interpreter without the simulator the rollout cannot start, which is
        itself the proof that no early return happened.
        """
        for job in self.jobs:
            committed_episode(self.directory, job)
        self.write_gate()
        extra = self.directory / 'episodes' / ('f' * 64 + '.json')
        extra.write_text(json.dumps({'key': 'f' * 64, 'seed': 99999}), encoding='utf-8')
        from spatial.workflow import verify_records
        audit = verify_records(self.directory, self.jobs)
        self.assertEqual(audit['verdict'], 'FAIL')
        self.assertIn('f' * 64, audit['unexpected'])
        with self.assertRaises(Exception) as caught:
            gate = n9.evaluate_cell(self.run, self.cell, self.config)
            self.assertNotEqual(gate.get('verdict'), 'PASS',
                                'the orphan made the audit fail, so the cell must not be accepted')
        self.assertNotIsInstance(caught.exception, AssertionError)

    def test_a_partial_cell_keeps_its_finished_slots(self):
        for job in self.jobs[:2]:
            committed_episode(self.directory, job)
        pending = [job for job in self.jobs
                   if not (self.directory / 'episodes' / (job['key'] + '.json')).is_file()]
        self.assertEqual(len(pending), 2)
        plan = read_json(self.directory / 'batches.json')
        self.assertEqual([slot['key'] for slot in plan[0]['slots']],
                         [job['key'] for job in self.jobs[:2]],
                         'the first batch must still name the two slots it started with')
        self.assertEqual([group['batch'] for group in plan], [1, 2])

    def test_time_accumulates_across_a_pause_instead_of_resetting(self):
        state = {'used_seconds': 100.0, 'active_since': time.time() - 50., 'children': []}
        self.assertAlmostEqual(n9.budget_used(state), 150.0, delta=2.0)
        n9.reconcile(state, self.config)
        self.assertAlmostEqual(state['used_seconds'], 150.0, delta=2.0)
        # reconcile folds the active span into used_seconds but does not disarm it: the coordinator's
        # finally block does that, so a second fold must not be possible after it.
        state['active_since'] = None
        n9.reconcile(state, self.config)
        self.assertAlmostEqual(state['used_seconds'], 150.0, delta=2.0)
        self.assertEqual(n9.budget_used(state), state['used_seconds'])
        empty = {'used_seconds': 0., 'active_since': None, 'children': []}
        self.assertEqual(n9.budget_used(empty), 0.)

    def test_the_budget_meter_does_not_count_the_same_span_twice(self):
        """Four cells that each take T must accumulate 4T, not 10T.

        The rehearsal exposed this: the coordinator folded `now - active_since` after every child
        without re-basing, so each fold re-charged the whole run so far. Wall clock said 953.9 s, the
        per-cell receipts summed to 936.1 s, and the campaign accumulator reported 3102.8 s.
        """
        state = {'used_seconds': 0., 'active_since': None, 'children': []}
        for _ in range(4):
            # each cell finished 100 s after the previous fold, which is what a real child does
            state['active_since'] = time.time() - 100.
            n9.reconcile(state, self.config)
        self.assertAlmostEqual(state['used_seconds'], 400.0, delta=1.0)
        # and a single continuous span is still one span, whatever the fold order
        running = {'used_seconds': 0., 'active_since': time.time() - 60., 'children': []}
        n9.reconcile(running, self.config)
        n9.reconcile(running, self.config)
        self.assertAlmostEqual(running['used_seconds'], 60.0, delta=1.0)
        self.assertAlmostEqual(n9.budget_used(running), running['used_seconds'], delta=1.0)

    def test_a_spent_campaign_cap_is_seen_before_any_work_is_planned(self):
        """73 h against a 72 h cap: the coordinator must say so without verifying a single byte."""
        write_json(self.run / 'manifest.json', {'protocol': n9.PROTOCOL, 'cells': [], 'code': {}})
        write_json(self.run / 'state.json', {'used_seconds': 73. * 3600, 'active_since': None,
                                             'children': []})
        config_path = self.tmp / 'n9.json'
        write_json(config_path, n9.read_json(n9.CONFIG))
        started = time.monotonic()
        self.assertEqual(n9.execute(self.run, config_path, True, root=self.tmp), n9.EXIT_PAUSED)
        self.assertLess(time.monotonic() - started, 5.0)
        # and the cap is read from the config, not from a constant in the test
        self.assertEqual(n9.read_json(n9.CONFIG)['budget']['total_active_hours_cap'], 72)


class CoordinatorRefusalTests(unittest.TestCase):
    """The refusals a coordinator must reach cheaply, before any 30 GB re-verification."""

    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.tmp = Path(self._temp.name)
        self.run = self.tmp / 'runs' / 'n9_spatial_response_refusal'
        self.run.mkdir(parents=True)
        self.config = n9.read_json(n9.CONFIG)
        self.config_path = self.tmp / 'n9.json'
        write_json(self.config_path, self.config)

    def tearDown(self):
        self._temp.cleanup()

    def test_a_run_that_records_a_live_child_refuses_a_second_coordinator(self):
        write_json(self.run / 'manifest.json', {'protocol': n9.PROTOCOL, 'cells': []})
        write_json(self.run / 'state.json', {'used_seconds': 1., 'active_since': None,
                                             'children': [{'pid': 4242, 'cell': 'x'}]})
        started = time.monotonic()
        with self.assertRaises(n9.Blocked) as caught:
            n9.execute(self.run, self.config_path, True, root=self.tmp)
        self.assertIn('live children', str(caught.exception))
        self.assertLess(time.monotonic() - started, 5.0,
                        'the second-writer refusal must not wait on a checkpoint re-read')

    def test_a_run_without_a_manifest_is_not_treated_as_frozen(self):
        with self.assertRaises(n9.Blocked) as caught:
            n9.execute(self.run, self.config_path, True, root=self.tmp)
        self.assertIn('no manifest.json', str(caught.exception))

    def test_a_rehearsal_child_is_told_it_is_a_rehearsal(self):
        """The coordinator spawns one child per cell. A child that only got `--run` would be refused
        by the formal-path guard, because a rehearsal directory lives under .runtime, so the
        rehearsal flags have to travel with the command."""
        cell = {'id': 'eval9_act_d24_3101_home', 'model_id': 'act_d24_3101', 'condition_id': 'home'}
        formal = n9.stage_command(cell, 'runs/n9_spatial_response_x', 'configs/n9.json')
        self.assertNotIn('--rehearsal', formal)
        self.assertNotIn('--authorize-rehearsal', formal)
        self.assertIn('--stage', formal)
        dev = n9.stage_command(cell, '.runtime/n9_rehearsal', 'configs/n9.json', rehearsal=True)
        self.assertIn('--rehearsal', dev)
        self.assertIn('--authorize-rehearsal', dev)
        self.assertEqual(dev[:5], formal[:5], 'only the rehearsal flags may differ')

    def test_a_launch_without_the_freeze_confirmation_is_refused(self):
        write_json(self.run / 'manifest.json', {'protocol': n9.PROTOCOL, 'cells': []})
        with self.assertRaises(n9.Blocked) as caught:
            n9.execute(self.run, self.config_path, False, root=self.tmp)
        self.assertIn('--confirm-frozen', str(caught.exception))

    def test_a_second_freeze_of_the_same_run_path_is_refused(self):
        if not simulator_available():
            self.skipTest('the freeze opens MuJoCo; run this module under the project environment')
        from unittest.mock import patch
        with patch.object(n9, 'verify_recovery_acceptance', return_value={'verdict': 'PASS'}):
            n9.freeze(self.config, self.run, self.config_path, root=self.tmp)
            self.assertTrue((self.run / 'frozen_protocol.json').is_file())
            self.assertTrue((self.run / 'GEOMETRY_AUDIT.json').is_file())
            with self.assertRaises(n9.Blocked) as caught:
                n9.freeze(self.config, self.run, self.config_path, root=self.tmp)
        self.assertIn('written once', str(caught.exception))

    def test_a_freeze_refuses_a_budget_that_cannot_hold_the_estimate(self):
        """A matrix whose own numbers contradict each other must not be frozen at all.

        The alternative is the failure this project has already seen: a cap quietly raised after the
        first cell overruns, so the run no longer measures what was authorised.
        """
        if not simulator_available():
            self.skipTest('the freeze opens MuJoCo; run this module under the project environment')
        blocked = dict(self.config, budget=dict(self.config['budget'],
                                                estimated_active_hours=999.0))
        path = self.tmp / 'blocked.json'
        write_json(path, blocked)
        with self.assertRaises(n9.Blocked) as caught:
            n9.freeze(blocked, self.tmp / 'runs' / 'n9_spatial_response_blocked', path,
                      root=self.tmp)
        self.assertIn('exceeds the', str(caught.exception))


class StatusTests(unittest.TestCase):
    def test_status_reports_cells_episodes_and_the_exact_run_path(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            run = Path(tmp) / 'runs' / 'n9_spatial_response_status'
            run.mkdir(parents=True)
            config = n9.validate(n9.read_json(n9.CONFIG))
            for cell in n9.matrix(config)[:3]:
                directory = run / cell['id']
                (directory / 'episodes').mkdir(parents=True)
                write_json(directory / 'gate.json', {
                    'verdict': 'PASS', 'observed': 100, 'valid': 98, 'successes': 7, 'errors': [],
                    'unexpected': [], 'excluded_reset_seeds': [91003, 91055],
                    'checkpoint': 'runs/x', 'jobs_hash': 'x'})
            (directory / 'episodes' / ('a' * 64 + '.json')).write_text('{}', encoding='utf-8')
            payload = n9.status(run, n9.CONFIG, root=Path(tmp))
            self.assertEqual(payload['cells_total'], 78)
            self.assertEqual(payload['cells_pass'], 3)
            self.assertEqual(payload['episodes_attempted'], 300)
            self.assertEqual(payload['episodes_expected'], 7800)
            self.assertEqual(payload['episodes_excluded_initial_success'], 6)
            self.assertEqual(payload['run'], str(run))
            self.assertFalse(payload['stop_marker'])


if __name__ == '__main__':
    unittest.main()
