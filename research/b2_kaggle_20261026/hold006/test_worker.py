"""CPU synthetic tests of the actual entry; all outputs retained in hold006."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import worker
from fake_backend import FakeBackend

REPORT = worker.PROJECT/'reports/b2_kaggle_20261026/hold006'


class WorkerTests(unittest.TestCase):
    def run_dir(self):
        return Path(tempfile.mkdtemp(prefix='synthetic_', dir=REPORT))

    def test_real_cli_eight_units_and_idempotent_resume(self):
        run = self.run_dir()
        command = [sys.executable, '-B', str(HERE/'worker.py'), '--mode', 'synthetic', '--run', str(run)]
        first = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(first.returncode, 0, first.stderr)
        calls_sha = worker.sha(run/'CALLS.jsonl')
        second = subprocess.run(command+['--resume'], capture_output=True, text=True)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(calls_sha, worker.sha(run/'CALLS.jsonl'))
        commit = worker.read(run/'COMMITTED.json')
        self.assertTrue(commit['synthetic'])
        self.assertEqual(len(commit['units']), 8)
        self.assertEqual(commit['calls']['confirmed']['resets'], 8)
        for unit in commit['units']:
            directory = run/'units'/unit['unit_id']
            rows = [json.loads(x) for x in (directory/'ACCEPTED_STEPS.jsonl').read_text().splitlines()]
            holds = [x for x in rows if x['phase_before'] == 'b2_stationary_hold5']
            self.assertEqual(len(holds), 5 if unit['arm'] == 'stationary_hold5' else 0)
            for row in holds:
                self.assertEqual(row['action'], [0., 0., 0., 1.])
                self.assertEqual(row['target_before'], row['target_after'])

    def test_between_episode_stop_resume_does_not_replay(self):
        run = self.run_dir()
        result = worker.execute(run, mode='synthetic', fake_factory=lambda p: FakeBackend(p, stop_before=2))
        self.assertEqual(result['committed'], 2)
        initial_start = worker.read(run/'OPENED.json')['started_epoch']
        # Simulates the original owner consuming STOP before exact-run resume.
        (run/'STOP').rename(run/'STOP_CONSUMED_FOR_SYNTHETIC_TEST')
        made = []
        def factory(p):
            b = FakeBackend(p); made.append(b); return b
        self.assertEqual(worker.execute(run, mode='synthetic', resume=True, fake_factory=factory)['committed'], 8)
        self.assertEqual(made[0].constructed, 6)
        self.assertEqual(worker.read(run/'OPENED.json')['started_epoch'], initial_start)
        self.assertEqual(worker.read(run/'COMMITTED.json')['calls']['confirmed']['resets'], 8)

    def test_unknown_stop_clock_initial_and_counter_stop_batch(self):
        for fault in ['unknown', 'stop', 'clock', 'initial', 'overcap']:
            with self.subTest(fault=fault):
                run = self.run_dir()
                with self.assertRaises((RuntimeError, ValueError)):
                    worker.execute(run, mode='synthetic', fake_factory=lambda p: FakeBackend(p, fault=fault))
                self.assertTrue((run/'UNKNOWN.json').exists())
                before = worker.sha(run/'CALLS.jsonl')
                with self.assertRaisesRegex(RuntimeError, 'UNKNOWN_NO_REPLAY'):
                    worker.execute(run, mode='synthetic', resume=True)
                self.assertEqual(before, worker.sha(run/'CALLS.jsonl'))

    def test_known_reject_counts_proposal_not_accepted(self):
        run = self.run_dir()
        worker.execute(run, mode='synthetic', fake_factory=lambda p: FakeBackend(p, fault='reject'))
        result = worker.read(run/'COMMITTED.json')
        self.assertEqual(result['calls']['confirmed']['accepted_controls'], 16)
        self.assertEqual(result['calls']['confirmed']['step_attempts'], 24)
        self.assertFalse(result['calls']['unknown'])
        self.assertEqual(result['calls']['confirmed']['sim_model_allocations'], 8)
        self.assertEqual(result['calls']['confirmed']['persistent_MjData_allocations'], 16)
        self.assertEqual(result['calls']['confirmed']['renderer_allocations'], 8)
        self.assertEqual(result['calls']['confirmed']['renderer_close'], 8)
        self.assertEqual(result['calls']['confirmed']['mj_resetData'], 8)

    def test_torn_commit_storage_and_native_admission(self):
        run = self.run_dir()
        original = worker.Store.write
        def fail_commit(store, name, data, replace=False):
            if name.startswith('units/') and name.endswith('/COMMITTED.json'):
                raise OSError('synthetic commit interruption')
            return original(store, name, data, replace=replace)
        with patch.object(worker.Store, 'write', fail_commit):
            with self.assertRaises(OSError):
                worker.execute(run, mode='synthetic')
        with self.assertRaisesRegex(RuntimeError, 'UNKNOWN_NO_REPLAY'):
            worker.execute(run, mode='synthetic', resume=True)
        store = worker.Store(self.run_dir(), cap=8)
        with self.assertRaisesRegex(RuntimeError, 'STORAGE_CAP'):
            store.write('too_large', b'0123456789')
        with self.assertRaisesRegex(ValueError, 'EXACT_NATIVE_BINDING'):
            worker.execute(self.run_dir(), mode='native')

    def test_constructor_and_cleanup_unknown_no_replay(self):
        for at in ['construct', 'close']:
            run = self.run_dir()
            class Broken(FakeBackend):
                def construct(self, spec, unit, journal):
                    env = super().construct(spec, unit, journal)
                    if at == 'construct':
                        raise RuntimeError('synthetic constructor failure after allocation charge')
                    original_close = env.close
                    def close():
                        original_close()
                        raise RuntimeError('synthetic cleanup failure after close charge')
                    env.close = close
                    return env
            with self.assertRaises(RuntimeError):
                worker.execute(run, mode='synthetic', fake_factory=Broken)
            outcome = worker.read(run/'UNKNOWN.json')
            self.assertEqual(outcome['calls']['confirmed']['sim_model_allocations'], 1)
            self.assertTrue(outcome['calls']['unknown'])
            if at == 'close':
                self.assertEqual(outcome['calls']['confirmed']['renderer_close'], 1)
            with self.assertRaisesRegex(RuntimeError, 'UNKNOWN_NO_REPLAY'):
                worker.execute(run, mode='synthetic', resume=True)

    def test_backend_setup_exception_is_not_silently_retried(self):
        run = self.run_dir()
        def broken(plan):
            raise RuntimeError('synthetic backend setup exception')
        with self.assertRaisesRegex(RuntimeError, 'backend setup'):
            worker.execute(run, mode='synthetic', fake_factory=broken)
        self.assertIn('BACKEND_SETUP', worker.read(run/'UNKNOWN.json')['reason'])
        with self.assertRaisesRegex(RuntimeError, 'UNKNOWN_NO_REPLAY'):
            worker.execute(run, mode='synthetic', resume=True)

    def test_partial_open_unit_and_tampered_commit_refuse(self):
        run = self.run_dir()
        worker.execute(run, mode='synthetic', fake_factory=lambda p: FakeBackend(p, stop_before=1))
        (run/'STOP').rename(run/'STOP_CONSUMED_FOR_SYNTHETIC_TEST')
        unit = worker.read(worker.PLAN)['units'][1]
        path = run/'units'/unit['unit_id']; path.mkdir()
        (path/'OPENED.json').write_text('{}')
        with self.assertRaisesRegex(RuntimeError, 'INTERRUPTED_OPEN_UNIT'):
            worker.execute(run, mode='synthetic', resume=True)
        run2 = self.run_dir()
        worker.execute(run2, mode='synthetic', fake_factory=lambda p: FakeBackend(p, stop_before=1))
        first = worker.read(worker.PLAN)['units'][0]
        (run2/'units'/first['unit_id']/'episode.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'COMMITTED_BYTES_DRIFT'):
            worker.execute(run2, mode='synthetic', resume=True)

    def test_live_owner_and_elapsed_budget_refuse(self):
        import os
        import psutil
        run = self.run_dir()
        worker.claim(run/'OWNER.json', {'pid': os.getpid(), 'created': psutil.Process().create_time(), 'run': str(run)})
        with self.assertRaisesRegex(RuntimeError, 'OWNER_ALIVE'):
            worker.execute(run, mode='synthetic')
        run2 = self.run_dir()
        worker.execute(run2, mode='synthetic', fake_factory=lambda p: FakeBackend(p, stop_before=1))
        (run2/'STOP').rename(run2/'STOP_CONSUMED_FOR_SYNTHETIC_TEST')
        opened = worker.read(run2/'OPENED.json'); opened['started_epoch'] -= 2401
        (run2/'OPENED.json').write_text(json.dumps(opened))
        with self.assertRaisesRegex(RuntimeError, 'TOTAL_WALL_BUDGET'):
            worker.execute(run2, mode='synthetic', resume=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
