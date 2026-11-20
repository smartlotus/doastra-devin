"""Historical scope cannot be resolved by missing or mislabeled configurations."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'research/ab_a_next'))
from catalog_extend_cpu import select_home_rows


class HistoricalSelectionTests(unittest.TestCase):
    def setUp(self):
        self.target = np.array([.3, .15, .01])
        qpos = [0.] * 13
        qpos[9] = 1.
        self.rows = []
        for seed in range(2036103200, 2036103248):
            for condition, delta in [('home', 0.), ('target_x_p030', .03)]:
                target = self.target.copy()
                target[0] += delta
                self.rows.append(dict(pool='ACT', reset_seed=seed, condition=condition,
                                      configuration=dict(qpos=qpos[:], target_body_position=target.tolist())))
        self.rows.extend(dict(pool='B6', reset_seed=seed, condition='home',
                              configuration=dict(qpos=qpos[:], target_body_position=self.target.tolist()))
                         for seed in range(955113001, 955113007))
        self.table = dict(role='SOURCE_SUPPORTED_PROJECTIONS_NOT_EXECUTED_EPISODES', rows=self.rows)
        self.summary = dict(status='ACT_B_HISTORICAL_POSE_ASSIGNMENT_PASS', numpy_version='2.2.6',
                            native_calls=0, policy_queries=0, model_loads=0, optimizer_updates=0, new_Y_labels=0)

    def test_all_home_rows_preserve_the_two_unknown_root_families(self):
        rows = select_home_rows(self.table, self.summary, self.target)
        self.assertEqual(len(rows), 54)
        self.assertTrue({2036103200, 2036103204} <= {row['reset_seed'] for row in rows})

    def test_missing_duplicate_and_unseparated_shift_rows_fail_closed(self):
        altered = []
        missing = copy.deepcopy(self.table)
        missing['rows'].pop()
        altered.append(missing)
        duplicate = copy.deepcopy(self.table)
        duplicate['rows'].append(copy.deepcopy(duplicate['rows'][0]))
        altered.append(duplicate)
        wrong_shift = copy.deepcopy(self.table)
        wrong_shift['rows'][1]['configuration']['target_body_position'] = self.target.tolist()
        altered.append(wrong_shift)
        for table in altered:
            with self.assertRaises(ValueError):
                select_home_rows(table, self.summary, self.target)


if __name__ == '__main__':
    unittest.main()
