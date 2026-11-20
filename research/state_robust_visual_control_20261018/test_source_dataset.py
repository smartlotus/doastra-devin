import json
import unittest
from pathlib import Path

import numpy as np

from research.state_robust_visual_control_20261018.source_dataset import SourceDataset

ROOT = Path(__file__).resolve().parents[2]


class SourceDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = json.loads((ROOT / 'reports/state_robust_visual_control_20261018/P2_SOURCE_BUNDLE_A_DDPM100_FTE.json').read_text())
        cls.b = json.loads((ROOT / 'reports/state_robust_visual_control_20261018/P2_SOURCE_BUNDLE_B_SIMULATION_EXPERT.json').read_text())

    def _check_source(self, bundle):
        full = SourceDataset(bundle, 'train', 'FULL')
        masked = SourceDataset(bundle, 'train', 'MASK')
        indices = [(0, 0), (0, min(1, full.rows[0]['steps'] - 1))]
        a = full.batch_numpy(indices)
        b = masked.batch_numpy(indices)
        self.assertEqual(a['observation.images.cam_top'].shape, (2, 3, 224, 224))
        self.assertEqual(a['action'].shape, (2, 16, 2))
        self.assertEqual(a['action_is_pad'].shape, (2, 16))
        self.assertTrue(np.any(a['observation.state'] != 0))
        np.testing.assert_array_equal(b['observation.state'], np.zeros((2, 5), np.float32))
        for key in ('observation.images.cam_top', 'observation.images.cam_side', 'action', 'action_is_pad'):
            np.testing.assert_array_equal(a[key], b[key])

    def test_source_a(self):
        self._check_source(self.a)

    def test_source_b(self):
        self._check_source(self.b)


if __name__ == '__main__':
    unittest.main(verbosity=2)
