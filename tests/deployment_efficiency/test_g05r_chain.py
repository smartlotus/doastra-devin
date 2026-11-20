"""Tests for the G05R auto-chain driver (runs/g05r_chain.py).

The chain derives its position from artifacts and enforces pre-registered
gates; these tests pin both behaviors plus the single-instance lock, using
temp directories so the real run state is never touched.
"""
from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_chain():
    spec = importlib.util.spec_from_file_location('g05r_chain_under_test',
                                                  ROOT / 'runs/g05r_chain.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


chain = _load_chain()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def dispatch_state(run, *, finished=True, paused=False, steps=None):
    write_json(Path(run) / 'DISPATCH_STATE.json',
               {'schema': 'g05r-dispatch-state-v1', 'finished': finished,
                'paused': paused, 'steps': steps or []})


class ChainStageDerivation(unittest.TestCase):
    def test_a_round_without_state_is_not_started(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(chain.dispatch_summary(tmp)['state'], 'not-started')
            self.assertFalse(chain.forensic_complete(tmp))

    def test_finished_report_zero_is_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            dispatch_state(tmp, steps=[{'step': 'admission', 'exit_code': 0},
                                       {'step': 'quality', 'exit_code': 0},
                                       {'step': 'report', 'exit_code': 0}])
            self.assertTrue(chain.forensic_complete(tmp))

    def test_a_gate_miss_report_exit4_is_still_a_completed_forensic_round(self):
        """Exit 4 means the report was written and the gate did not pass; the
        forensic replay is not a gate, so this is a completion, not a pause."""
        with tempfile.TemporaryDirectory() as tmp:
            dispatch_state(tmp, steps=[{'step': 'quality', 'exit_code': 0},
                                       {'step': 'report', 'exit_code': 4}])
            self.assertEqual(chain.dispatch_summary(tmp)['state'], 'finished')
            self.assertTrue(chain.forensic_complete(tmp))

    def test_a_paused_round_is_not_complete_even_when_finished(self):
        with tempfile.TemporaryDirectory() as tmp:
            dispatch_state(tmp, paused=True,
                           steps=[{'step': 'quality', 'exit_code': 0}])
            self.assertEqual(chain.dispatch_summary(tmp)['state'], 'paused')
            self.assertFalse(chain.forensic_complete(tmp))
            self.assertFalse(chain.fresh_complete(tmp))

    def test_fresh_completes_when_the_accept_step_has_a_recorded_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            dispatch_state(tmp, steps=[{'step': 'report', 'exit_code': 0}])
            self.assertFalse(chain.fresh_complete(tmp))
            dispatch_state(tmp, steps=[{'step': 'report', 'exit_code': 0},
                                       {'step': 'accept', 'exit_code': 4}])
            self.assertTrue(chain.fresh_complete(tmp))

    def test_stage_states_list_the_three_stages(self):
        states = chain.stage_states()
        self.assertEqual([label for label, _ in states],
                         ['P1 forensic', 'P2 served audit', 'P3 fresh round'])


class ChainGates(unittest.TestCase):
    def receipt(self, run, name, model, success):
        write_json(Path(run) / 'receipts' / f'{name}.json',
                   {'kind': 'quality', 'model_id': model, 'success': success})

    def test_healthy_teacher_and_nonzero_students_advance(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(5):
                self.receipt(tmp, f't{index}', 'teacher_ddpm100', index != 4)
            for index in range(20):
                self.receipt(tmp, f's{index}', f'BC_ONLY_seed510{index % 2}', index < 12)
            gate = chain.gate_forensic(tmp)
            self.assertFalse(gate['fired'])

    def test_the_all_zero_student_signature_fires_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(5):
                self.receipt(tmp, f't{index}', 'teacher_ddpm100', True)
            for index in range(10):
                self.receipt(tmp, f's{index}', 'BC_ONLY_seed5101', False)
            gate = chain.gate_forensic(tmp)
            self.assertTrue(gate['fired'])
            self.assertEqual(gate['student_successes'], 0)

    def test_a_broken_teacher_fires_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(5):
                self.receipt(tmp, f't{index}', 'teacher_ddpm100', index < 1)
            for index in range(3):
                self.receipt(tmp, f's{index}', 'BC_ONLY_seed5101', True)
            gate = chain.gate_forensic(tmp)
            self.assertTrue(gate['fired'])

    def test_served_gate_needs_measured_pass(self):
        self.assertFalse(chain.gate_served(
            {'served_check': {'status': 'MEASURED', 'verdict': 'PASS'}})['fired'])
        self.assertTrue(chain.gate_served(
            {'served_check': {'status': 'MEASURED', 'verdict': 'FAIL'}})['fired'])
        self.assertTrue(chain.gate_served(
            {'served_check': {'status': 'NOT_MEASURED'}})['fired'])
        self.assertTrue(chain.gate_served(None)['fired'])

    def test_the_served_stage_reruns_until_actually_measured(self):
        self.assertTrue(chain.served_needs_run(None))
        self.assertTrue(chain.served_needs_run(
            {'served_check': {'status': 'NOT_MEASURED'}}))
        self.assertFalse(chain.served_needs_run(
            {'served_check': {'status': 'MEASURED'}}))


class ChainStallWatchdog(unittest.TestCase):
    """The 2026-10-05 incident was a live quality process holding GPU memory at
    0% utilization for an hour; the watchdog bounds that loss."""

    def test_a_quiet_run_directory_for_over_the_bound_is_stalled(self):
        with tempfile.TemporaryDirectory() as tmp:
            started = time.time() - chain.STAGE_STALL_SECONDS - 60
            os.utime(tmp, (started, started))
            self.assertTrue(chain.stage_is_stalled(tmp, started))

    def test_a_resumed_stage_is_measured_from_its_start_not_old_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = time.time() - 3 * 3600
            os.utime(tmp, (old, old))
            started = time.time()
            self.assertFalse(chain.stage_is_stalled(tmp, started))
            self.assertTrue(chain.stage_is_stalled(tmp, started,
                                                   now=started + chain.STAGE_STALL_SECONDS + 1))

    def test_a_stage_that_wrote_recently_is_not_stalled(self):
        with tempfile.TemporaryDirectory() as tmp:
            started = time.time() - 3600
            self.assertFalse(chain.stage_is_stalled(tmp, started))

    def test_a_missing_run_directory_is_not_stalled_yet(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(chain.stage_is_stalled(Path(tmp) / 'nope', time.time() - 3600))


class ChainLock(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.lock_path = Path(self.tmp.name) / 'g05r_chain.lock'
        self.original_lock = chain.LOCK
        self.original_log_dir = chain.LOG_DIR
        chain.LOCK = self.lock_path
        chain.LOG_DIR = Path(self.tmp.name)
        self.addCleanup(setattr, chain, 'LOCK', self.original_lock)
        self.addCleanup(setattr, chain, 'LOG_DIR', self.original_log_dir)

    def test_a_live_holder_refuses_the_second_instance(self):
        self.lock_path.write_text(json.dumps({'pid': os.getpid()}), encoding='utf-8')
        refusal = chain.acquire_lock()
        self.assertIsNotNone(refusal)
        self.assertIn('another chain instance', refusal)

    def test_a_stale_lock_is_taken_over_and_released(self):
        self.lock_path.write_text(json.dumps({'pid': 999_999_998}), encoding='utf-8')
        self.assertIsNone(chain.acquire_lock())
        held = json.loads(self.lock_path.read_text(encoding='utf-8'))
        self.assertEqual(held['pid'], os.getpid())
        chain.release_lock()
        self.assertFalse(self.lock_path.exists())

    def test_a_dead_pid_is_not_alive(self):
        self.assertFalse(chain._pid_alive(999_999_998))


if __name__ == '__main__':
    unittest.main()
