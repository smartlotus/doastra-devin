"""Offline error counterexamples; source episode is never changed."""
import json
import math
import unittest
from research.b2_kaggle_20261026.student_native050 import analyze as a


class NativeTimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = json.loads((a.OUT / 'DIAGNOSTIC_002.json').read_bytes())
        cls.actual = [r['raw_time'] for r in cls.receipt['timeline']]

    def test_actual_native_trace_is_inside_derived_bound(self):
        before = self.actual.copy()
        rows = a.validate_time(self.actual, 240)
        self.assertEqual(before, self.actual)
        self.assertEqual(len(rows), 241)
        self.assertTrue(all(r['absolute_error_seconds'] <= r['bound_seconds'] for r in rows))
        self.assertEqual(self.receipt['legacy_result']['status'], 'UNKNOWN')
        self.assertEqual(self.receipt['stage_result']['status'], 'VALID')
        self.assertFalse(self.receipt['original_episode_unchanged']['full_success'])
        self.assertEqual(self.receipt['original_episode_unchanged']['termination'], 'TIMEOUT')

    def test_duplicate_rejected(self):
        v = self.actual.copy(); v[70] = v[69]
        with self.assertRaisesRegex(ValueError, 'Repeated or reversed'):
            a.validate_time(v, 240)

    def test_missing_frame_rejected(self):
        v = self.actual[:70] + self.actual[71:]
        with self.assertRaisesRegex(ValueError, 'Missing or extra'):
            a.validate_time(v, 240)

    def test_reordered_frames_rejected(self):
        v = self.actual.copy(); v[70], v[71] = v[71], v[70]
        with self.assertRaises(ValueError):
            a.validate_time(v, 240)

    def test_missing_step_cannot_be_hidden_by_final_padding(self):
        v = self.actual[:70] + self.actual[71:] + [self.actual[-1] + .1]
        with self.assertRaisesRegex(ValueError, 'integration grid'):
            a.validate_time(v, 240)

    def test_wrong_origin_and_nonfinite_rejected(self):
        for v in ([x-.5 for x in self.actual], [math.nan] + self.actual[1:]):
            with self.assertRaises(ValueError):
                a.validate_time(v, 240)

    def test_source_derived_roundoff_boundary(self):
        n = 250 + 50*240
        ideal = float(n*a.DT)
        bound = float(a.time_bound(n))
        inside = self.actual.copy(); inside[-1] = ideal + bound/2
        a.validate_time(inside, 240)
        outside = self.actual.copy(); outside[-1] = ideal + 2*bound
        with self.assertRaisesRegex(ValueError, 'integration grid'):
            a.validate_time(outside, 240)


if __name__ == '__main__':
    unittest.main()
