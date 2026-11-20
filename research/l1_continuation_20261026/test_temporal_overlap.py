import unittest
from temporal_overlap import classify, compute, OUT
import json


class TemporalOverlapTests(unittest.TestCase):
    def test_separate_hits_do_not_become_success(self):
        row = classify([.01, .03], [10, 2])
        self.assertEqual(row['category'], 'separate_threshold_hits_without_overlap')
        self.assertFalse(row['success'])

    def test_exact_boundary_is_inclusive(self):
        self.assertTrue(classify([.015], [5])['success'])

    def test_missing_and_nonfinite_evidence_rejected(self):
        for d, y in [([], []), ([.01], [1, 2]), ([float('nan')], [1])]:
            with self.assertRaises(ValueError):
                classify(d, y)

    def test_orientation_absent_distinguished(self):
        self.assertEqual(classify([.01, .02], [6, 7])['category'], 'orientation_never_reached')

    def test_real_recomputation_matches_saved_result(self):
        rows, result = compute()
        self.assertEqual(result, json.loads((OUT/'TEMPORAL_OVERLAP_001.json').read_text()))
        self.assertEqual(len(rows), 20)


if __name__ == '__main__':
    unittest.main()
