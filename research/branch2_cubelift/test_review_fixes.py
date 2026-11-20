"""CPU regressions for the three concrete B2-003 findings."""
import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from research.branch2_cubelift import control, engine
from research.branch2_cubelift.common import ROOT, LAB, read, write
from research.branch2_cubelift.native_qualification import goal_inputs, anchor_frame


class ReviewFixes(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='b2_review_fixes_', dir=ROOT / '.runtime')
        self.path = Path(self.temp.name)

    def tearDown(self): self.temp.cleanup()

    def test_parent_unit_cap_kills_exact_child_and_retains_ledger(self):
        class Child:
            killed = False
            allowance = None
            def wait(child, timeout=None):
                if timeout is not None:
                    child.allowance = timeout
                    raise subprocess.TimeoutExpired('fixture', timeout)
                return -9
            def kill(child): child.killed = True
        with patch.object(engine, 'RUN', self.path):
            write(self.path / 'UNIT_WALL.json', {'0': {'spent_seconds': 590., 'open_attempt': None}})
            started, previous = engine.begin_unit_attempt(0, 600)
            child = Child()
            code, expired = engine.wait_unit(child, 0, started=started, previous=previous, unit_cap=600,
                                             global_remaining=14000, child_identity={'pid': 123, 'created': 4.})
            self.assertTrue(child.killed and expired)
            self.assertLessEqual(child.allowance, 10)
            self.assertEqual(code, -9)
            ledger = read(self.path / 'UNIT_WALL.json')['0']
            self.assertGreaterEqual(ledger['spent_seconds'], 590.)
            self.assertIsNone(ledger['open_attempt'])
            self.assertTrue((self.path / 'HARD_DEADLINE.json').exists())

    def test_unresolved_unit_attempt_refuses_time_reset(self):
        with patch.object(engine, 'RUN', self.path):
            engine.begin_unit_attempt(0, 600)
            with self.assertRaises(RuntimeError): engine.begin_unit_attempt(0, 600)

    def test_actual_cpu_child_is_bounded_by_unit_deadline(self):
        with patch.object(engine, 'RUN', self.path):
            started, previous = engine.begin_unit_attempt(0, .2)
            child = subprocess.Popen([sys.executable, '-B', '-c', 'import time;time.sleep(10)'],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            code, expired = engine.wait_unit(child, 0, started=started, previous=previous, unit_cap=.2,
                                             global_remaining=30, child_identity={'pid': child.pid, 'fixture': 'owned CPU sleeper only'})
            self.assertTrue(expired)
            self.assertIsNotNone(child.poll())
            self.assertTrue((self.path / 'HARD_DEADLINE.json').exists())

    def test_unknown_resume_is_claimed_before_wmi_and_never_redispatched(self):
        state = {'status': 'PAUSED', 'STATUS.json': {'status': 'PAUSED', 'updated_at': 123.}}
        with patch.object(control, 'RUN', self.path / 'run'), patch.object(control, 'OP', self.path / 'op'), \
             patch.object(control, 'ROOT', self.path), patch.object(control, 'LAB', self.path / 'lab'), \
             patch.object(control, 'contract', return_value={'digest': 'c'}), patch.object(control, 'status', return_value=state), \
             patch.object(control, 'admission'), patch.object(control.subprocess, 'run', return_value=types.SimpleNamespace(returncode=1, stdout='', stderr='UNKNOWN')) as wmi:
            write(self.path / 'run/STOP', {'scope': 'B2_ONLY'})
            with self.assertRaises(RuntimeError): control.resume()
            with self.assertRaises(FileExistsError): control.resume()
            self.assertEqual(wmi.call_count, 1)
            claims = list((self.path / 'run/resume_claims').glob('*.json'))
            self.assertEqual(len(claims), 1)
            self.assertEqual(read(claims[0])['status'], 'PENDING_WMI_RESULT')
            self.assertTrue(Path(read(claims[0])['request']).exists())
            # A genuinely new PAUSED generation may have its own claim.
            state['STATUS.json']['updated_at'] = 456.
            with self.assertRaises(RuntimeError): control.resume()
            self.assertEqual(wmi.call_count, 2)

    def test_original_normalized_goal_and_historical_anchor_reject_token_drift(self):
        sys.path.insert(0, str(LAB / 'src'))
        stats = read(LAB / 'datasets/c_base_v2_pool_20261001/bundle.json')['payload']['stats']
        obs = {'observation.state': np.zeros(6, dtype=np.float32),
               'observation.images.cam_top': np.zeros((2, 2, 3), dtype=np.uint8),
               'observation.images.cam_side': np.zeros((2, 2, 3), dtype=np.uint8)}
        raw, token = goal_inputs([.23317663881239226, .06715866450250788], obs, stats)
        np.testing.assert_allclose(token, [.0529438257, .7312783599], rtol=0, atol=1e-9)
        self.assertFalse(np.array_equal(raw, token))
        frame = {'joints': obs['observation.state'], 'physical_goal_xy': raw.astype(float),
                 'goal_input_float32': raw, 'goal_token': token, 'truth': {'x': (1., 2.)},
                 'top_sha256': 'a', 'side_sha256': 'b'}
        original = copy.deepcopy(frame)
        anchor_frame(frame, original)
        original['goal_token'][0] += .001
        with self.assertRaises(AssertionError): anchor_frame(frame, original)


if __name__ == '__main__': unittest.main()
