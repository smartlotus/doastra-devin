"""Tests for the staged hand-off decision (N6D -> N6E -> N6F) (scripts/n6_chain_d_to_e.py).

The chain is allowed to start a formal run, so the gate that decides it is pure and tested here:
a pause, a stale heartbeat, a missing PASS gate or a short cell must all stop the hand-off, and
only a COMPLETE run whose every node carries a full PASS cell may continue.
"""
from pathlib import Path
import json
import os
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import n6_chain as chain


def report(status='COMPLETE', verdicts=('PASS', 'PASS'), observed=(150, 150), expected=150,
           age=5.0, node=''):
    return {'known': True, 'status': status, 'node': node, 'heartbeat_age_s': age,
            'episodes': sum(observed), 'episodes_expected': len(verdicts) * expected,
            'nodes': [{'id': f'node{i}', 'verdict': v, 'observed': o, 'expected': expected}
                      for i, (v, o) in enumerate(zip(verdicts, observed))]}


class HandoffDecisionTests(unittest.TestCase):
    def test_waits_while_the_run_is_progressing(self):
        action, reason = chain.handoff_decision(report('RUNNING', (None, None), (0, 75),
                                                      node='node0'), False)
        self.assertEqual(action, 'wait')
        self.assertIn('RUNNING', reason)

    def test_a_training_node_counts_by_updates_not_episodes(self):
        report = {'known': True, 'status': 'RUNNING', 'node': 'train_b_d24_4201_u4000',
                  'heartbeat_age_s': 4.0, 'episodes': 0, 'episodes_expected': 300,
                  'nodes': [{'id': 'train_b_d24_4201_u4000', 'verdict': None,
                             'observed': 1500, 'expected': 4000, 'kind': 'train'}]}
        self.assertEqual(chain.handoff_decision(report, False)[0], 'wait')

    def test_launches_only_on_a_fully_committed_complete_run(self):
        action, reason = chain.handoff_decision(report(), False)
        self.assertEqual(action, 'done', reason)

    def test_a_finished_stage_is_never_asked_to_launch(self):
        # Regression: the driver once treated a COMPLETE stage as "launch" and relaunched the run
        # it had just finished, once per poll, for two hours.
        for authorize in (True, False):
            with self.subTest(authorize=authorize):
                action, _ = chain.handoff_decision(report(), False, authorize=authorize)
                self.assertNotEqual(action, 'launch')
                self.assertEqual(action, 'done')

    def test_refuses_a_short_cell_behind_a_complete_status(self):
        action, _ = chain.handoff_decision(report(observed=(150, 149)), False)
        self.assertEqual(action, 'refuse')

    def test_refuses_a_missing_gate_behind_a_complete_status(self):
        action, _ = chain.handoff_decision(report(verdicts=('PASS', None)), False)
        self.assertEqual(action, 'refuse')

    def test_refuses_a_stopped_or_failed_run(self):
        for status in ('FAILED', 'PAUSED', 'TOTAL_BUDGET'):
            with self.subTest(status=status):
                self.assertEqual(chain.handoff_decision(report(status), False)[0], 'refuse')

    def test_refuses_while_a_pause_is_requested(self):
        self.assertEqual(chain.handoff_decision(report(), True)[0], 'refuse')

    def test_refuses_a_stale_heartbeat_that_still_claims_running(self):
        # A dead coordinator leaves status RUNNING forever; the chain must not treat that as
        # progress, and must not start the next run beside an orphaned child either.
        action, reason = chain.handoff_decision(report('RUNNING', (None, None), (0, 0),
                                                       age=7200., node='node0'), False,
                                                stale_limit=900)
        self.assertEqual(action, 'refuse')
        self.assertIn('heartbeat', reason)

    def test_an_unstarted_stage_needs_authorisation(self):
        self.assertEqual(chain.handoff_decision({'known': False}, False, authorize=False)[0], 'refuse')
        self.assertEqual(chain.handoff_decision({'known': False}, False, authorize=True)[0], 'launch')


class LiveRunReadTests(unittest.TestCase):
    def test_reads_the_registered_cell_size_from_the_manifest(self):
        run = ROOT / 'runs/n6d_highpower_b10'
        if not (run / 'manifest.json').exists():
            self.skipTest('N6D has not been launched yet')
        data = chain.node_report(run)
        self.assertTrue(data['known'])
        self.assertEqual(len(data['nodes']), 4)
        self.assertEqual(data['episodes_expected'], 600)


class N7RegistrationTests(unittest.TestCase):
    def test_n7_is_registered_and_its_config_validates(self):
        stage = chain.STAGES['n7']
        self.assertEqual(stage['script'], 'n6b_diffusion_eval.py')
        config = chain.read_json(ROOT / stage['config'])
        stage['validator'](config)
        self.assertEqual(config['eval_seed_base'], 86000)
        self.assertEqual(config['paired_with'], 'runs/n6d_highpower_b10')
        self.assertTrue(config['pairing_reason'].strip())

    def test_n7_plans_four_cells_on_checkpoints_that_already_exist(self):
        import n6b_diffusion_eval as runner
        config = chain.read_json(ROOT / chain.STAGES['n7']['config'])
        nodes = runner.plan(config)
        self.assertEqual([n['id'] for n in nodes], ['eval_g_d8_3101_final', 'eval_g_d8_3102_final',
                                                    'eval_g_d24_3101_final', 'eval_g_d24_3102_final'])
        for node in nodes:
            self.assertTrue((ROOT / node['checkpoint'] / 'model.safetensors').is_file(),
                            'N7 was sold as evaluation-only: every checkpoint must already be on disk')

    def test_the_same_checkpoints_that_n6e_measured_are_the_ones_n7_will_measure(self):
        import n6b_diffusion_eval as runner
        n6e = {n['checkpoint'] for n in runner.plan(chain.read_json(ROOT / 'configs/n6e_highpower.json'))}
        n7 = {n['checkpoint'] for n in runner.plan(chain.read_json(ROOT / chain.STAGES['n7']['config']))}
        self.assertEqual(n6e, n7, 'a different checkpoint set would make N7 a different experiment')


class LaunchPathTests(unittest.TestCase):
    def test_a_stage_starts_through_the_same_detached_runner_a_human_uses(self):
        command = chain.stage_command('n7')
        self.assertEqual(command[0], chain.INTERPRETER,
                         'the chain must use the project interpreter, not whichever python '
                         'happens to be running it')
        self.assertEqual(Path(command[0]).name, 'python.exe')
        self.assertEqual(command[1:3], ['-u', '-B'], '-u keeps the log unbuffered when redirected')
        self.assertEqual(Path(command[3]).name, 'n6b_diffusion_eval.py')
        self.assertIn('--start-detached', command)
        self.assertIn('n7_act_paired.json', ' '.join(command))
        self.assertIn(str(ROOT / 'runs/n7_act_paired'), ' '.join(command))

    def test_the_chain_and_the_wrappers_agree_on_the_interpreter(self):
        """Only the lerobot venv can import lerobot here. A chain that launched a different python
        produced a coordinator that died on its first import while the wrapper looked fine."""
        for name in ('发车N7.bat', '发车N6E.bat', '发车N6F.bat'):
            body = (ROOT / name).read_bytes().decode('ascii')
            quoted = [line for line in body.splitlines() if line.startswith('"C:')]
            self.assertTrue(quoted, f'{name} has no interpreter line')
            for line in quoted:
                self.assertIn('"' + chain.INTERPRETER + '"', line,
                              f'{name} runs a different python than the chain would')
        import importlib
        module = importlib.import_module('write_bat_launchers')
        self.assertEqual(module.INTERPRETER, chain.INTERPRETER)
        self.assertTrue(Path(module.INTERPRETER).is_file(), 'the declared interpreter is gone')

    def test_the_chain_never_goes_through_the_fingerprinted_powershell_entry_point(self):
        # scripts/*.ps1 is inside code_fingerprint. Editing it while a formal run is live drifts
        # that run's registered identity, which is why the chain calls the runner directly.
        for key in chain.STAGES:
            joined = ' '.join(chain.stage_command(key))
            self.assertNotIn('run.ps1', joined)
            self.assertNotIn('powershell', joined.lower())

    def test_the_chained_environment_matches_the_isolation_the_wrappers_set(self):
        source = (ROOT / 'scripts/write_bat_launchers.py').read_text(encoding='utf-8')
        declared = {}
        for line in source.splitlines():
            if line.startswith('set ') and '=' in line:
                name, _, value = line[4:].partition('=')
                declared[name.strip()] = value.strip().replace('%~dp0', str(ROOT) + os.sep)
        self.assertTrue(declared, 'the wrapper generator no longer declares an isolation block')
        shared = {'PYTHONPATH', 'HF_HOME', 'HF_HUB_CACHE', 'HF_DATASETS_CACHE', 'TORCH_HOME',
                  'TORCH_EXTENSIONS_DIR', 'MPLCONFIGDIR', 'XDG_CACHE_HOME', 'TEMP', 'TMP', 'TMPDIR',
                  'CUDA_CACHE_PATH', 'NUMBA_CACHE_DIR', 'HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE',
                  'CUBLAS_WORKSPACE_CONFIG', 'PYTHONNOUSERSITE', 'PYTHONUTF8',
                  'PYTHONDONTWRITEBYTECODE'}
        self.assertEqual(shared - set(chain.RUNTIME_ENV), set(), 'the chain lost an isolation variable')
        for name in shared & set(declared):
            self.assertEqual(os.path.normpath(chain.RUNTIME_ENV[name]),
                             os.path.normpath(declared[name]),
                             f'{name} differs between the chain and the double-click wrapper')

    def test_a_busy_gpu_refuses_without_starting_anything(self):
        def explode(*args, **kwargs):
            raise AssertionError('launch_stage must not spawn a coordinator while the guard is up')
        original_busy, original_run = chain.gpu_busy, chain.subprocess.run
        chain.gpu_busy = lambda: (True, '97% 8192MiB')
        chain.subprocess.run = explode
        try:
            outcome = chain.launch_stage('n7')
        finally:
            chain.gpu_busy, chain.subprocess.run = original_busy, original_run
        self.assertFalse(outcome['ok'])
        self.assertTrue(outcome['retry'], 'a busy GPU clears by itself, so the driver must wait')
        self.assertIn('GPU still busy', outcome['detail'])

    def test_a_rejected_config_is_a_hard_refusal_not_a_retry(self):
        original = chain.STAGES['n7']['validator']
        chain.STAGES['n7']['validator'] = lambda c: (_ for _ in ()).throw(ValueError('bad cell shape'))
        try:
            outcome = chain.launch_stage('n7')
        finally:
            chain.STAGES['n7']['validator'] = original
        self.assertFalse(outcome['ok'])
        self.assertFalse(outcome['retry'], 'a config the runner rejects will not fix itself')
        self.assertIn('bad cell shape', outcome['detail'])


class DriverLoopTests(unittest.TestCase):
    """wait_for_stage is the part that ran unattended and misbehaved twice, so it is tested live."""

    def drive(self, tmp, attempts=8):
        run = Path(tmp)
        original_run, original_receipts = chain.stage_run, chain.receipt
        calls = []
        chain.stage_run = lambda key: run
        chain.receipt = lambda line: calls.append(line)
        try:
            return chain.wait_for_stage('n7', poll=0.01, stale_limit=900, authorize=True,
                                        attempts=attempts, retry_seconds=0.01), calls
        finally:
            chain.stage_run, chain.receipt = original_run, original_receipts

    def test_a_transient_refusal_is_retried_inside_one_authorised_start(self):
        outcomes = iter([{'ok': False, 'retry': True, 'detail': 'GPU still busy'}] * 3
                        + [{'ok': True, 'retry': False, 'detail': 'exit 0'}])
        seen = []

        def fake_launch(key, dry=False):
            seen.append(key)
            outcome = next(outcomes)
            # after the start succeeds, make the stage report done so the loop exits
            if outcome['ok']:
                (Path(self.tmp) / 'manifest.json').write_text(json.dumps(
                    {'config': {'eval_count': 150},
                     'plan': [{'id': 'eval_g_d8_3101_final', 'kind': 'eval'}]}), encoding='utf-8')
                (Path(self.tmp) / 'eval_g_d8_3101_final').mkdir(exist_ok=True)
                (Path(self.tmp) / 'eval_g_d8_3101_final' / 'gate.json').write_text(json.dumps(
                    {'verdict': 'PASS', 'observed': 150, 'expected': 150}), encoding='utf-8')
                (Path(self.tmp) / 'terminal.json').write_text(json.dumps(
                    {'status': 'COMPLETE'}), encoding='utf-8')
            return outcome

        original = chain.launch_stage
        chain.launch_stage = fake_launch
        with tempfile.TemporaryDirectory() as tmp:
            self.tmp = tmp
            try:
                done, calls = self.drive(tmp)
            finally:
                chain.launch_stage = original
        self.assertTrue(done, 'a hand-off must survive four transient refusals')
        self.assertEqual(len(seen), 4)
        self.assertTrue(any('attempt 4/8' in line for line in calls), calls)

    def test_a_permanent_refusal_stops_after_one_attempt(self):
        original = chain.launch_stage
        calls_iter = iter([{'ok': False, 'retry': False, 'detail': 'config rejected'}])
        seen = []
        chain.launch_stage = lambda key, dry=False: (seen.append(key), next(calls_iter))[1]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                self.tmp = tmp
                done, calls = self.drive(tmp)
        finally:
            chain.launch_stage = original
        self.assertFalse(done)
        self.assertEqual(len(seen), 1, 'a hard refusal must not be retried')
        self.assertTrue(any('giving up' in line for line in calls), calls)

    def test_the_attempt_cap_is_honoured_rather_than_looping_forever(self):
        original = chain.launch_stage
        seen = []
        chain.launch_stage = lambda key, dry=False: (seen.append(key),
                                                    {'ok': False, 'retry': True, 'detail': 'busy'})[1]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                self.tmp = tmp
                done, calls = self.drive(tmp, attempts=3)
        finally:
            chain.launch_stage = original
        self.assertFalse(done)
        self.assertEqual(len(seen), 3)


class TrainingNodeReadTests(unittest.TestCase):
    """train_diffusion writes `updates` in terminal.json and keeps total_updates only in heartbeat."""

    def fixture(self, run: Path, terminal: dict):
        (run / 'train_b_d24_4201_u4000').mkdir(parents=True, exist_ok=True)
        (run / 'manifest.json').write_text(json.dumps(
            {'config': {'eval_count': 150},
             'plan': [{'id': 'train_b_d24_4201_u4000', 'kind': 'train', 'updates': 4000},
                      {'id': 'eval_f_d24_4201_u4000', 'kind': 'eval'}]}), encoding='utf-8')
        (run / 'heartbeat.json').write_text(json.dumps({'status': 'COMPLETE', 'node': ''}),
                                            encoding='utf-8')
        (run / 'terminal.json').write_text(json.dumps({'status': 'COMPLETE'}), encoding='utf-8')
        (run / 'train_b_d24_4201_u4000' / 'terminal.json').write_text(json.dumps(terminal),
                                                                      encoding='utf-8')
        (run / 'eval_f_d24_4201_u4000').mkdir(exist_ok=True)
        (run / 'eval_f_d24_4201_u4000' / 'gate.json').write_text(json.dumps(
            {'verdict': 'PASS', 'observed': 150, 'expected': 150}), encoding='utf-8')

    def test_a_trained_node_reading_the_real_key_is_judged_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.fixture(run, {'status': 'COMPLETE', 'trained': True, 'updates': 4000})
            data = chain.node_report(run)
            self.assertEqual([n['verdict'] for n in data['nodes']], ['PASS', 'PASS'])
            self.assertEqual(chain.handoff_decision(data, False)[0], 'done')

    def test_a_trained_node_short_of_its_updates_is_not_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.fixture(run, {'status': 'COMPLETE', 'trained': True, 'updates': 3500})
            data = chain.node_report(run)
            action, reason = chain.handoff_decision(data, False)
            self.assertEqual(action, 'refuse')
            self.assertIn('train_b_d24_4201_u4000', reason)

    def test_the_heartbeat_only_key_still_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.fixture(run, {'status': 'COMPLETE', 'trained': True, 'total_updates': 4000})
            self.assertEqual(chain.handoff_decision(chain.node_report(run), False)[0], 'done')


if __name__ == '__main__':
    unittest.main()
