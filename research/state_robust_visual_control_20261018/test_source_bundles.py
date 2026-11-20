import json
import unittest
from pathlib import Path

from research.state_robust_visual_control_20261018.source_bundles import build_source_a, build_source_b


class SourceBundleTests(unittest.TestCase):
    def _check(self, bundle, source_id, train_count, validation_count):
        self.assertEqual(bundle['source_id'], source_id)
        self.assertEqual(sum(r['split'] == 'train' for r in bundle['rows']), train_count)
        self.assertEqual(sum(r['split'] == 'validation' for r in bundle['rows']), validation_count)
        self.assertEqual(bundle['chunk_size'], 16)
        self.assertEqual(bundle['execution_horizon'], 6)
        self.assertGreater(bundle['stats']['state']['count'], 0)
        self.assertGreater(bundle['stats']['action']['count'], 0)
        for row in bundle['rows']:
            self.assertEqual(set(row['arrays_sha256']), {'cam_top', 'cam_side', 'joint_state', 'action_xy'})

    def test_source_a_manifest(self):
        self._check(build_source_a(), 'A_DDPM100_FTE', 24, 4)

    def test_source_b_manifest(self):
        self._check(build_source_b(), 'B_SIMULATION_EXPERT', 20, 5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
