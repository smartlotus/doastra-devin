"""Offline state-mask regression checks; no neural policy or simulator."""
import json
from pathlib import Path
import unittest

import numpy as np

from research.state_robust_visual_control_20261018 import masking as subject

ROOT = Path(__file__).resolve().parents[2]


class StateMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / 'reports/fte_paper_act_baseline_20261017/ACT_DATA_MANIFEST.json').read_text())

    def test_real_train_and_validation_only_state_changes(self):
        for split in ('train', 'validation'):
            full = subject.Dataset(self.manifest, split, 'FULL')
            masked = subject.Dataset(self.manifest, split, 'MASK')
            indices = [(0, 0), (0, full.rows[0]['steps']-1)]
            original = subject.original.Dataset(self.manifest, split).batch_numpy(indices)
            baseline = full.batch_numpy(indices)
            candidate = masked.batch_numpy(indices)
            self.assertEqual(set(candidate), set(original))
            self.assertTrue(np.any(baseline[subject.STATE] != 0))
            np.testing.assert_array_equal(candidate[subject.STATE], np.zeros((2, 5), np.float32))
            for key in original:
                np.testing.assert_array_equal(baseline[key], original[key])
                if key != subject.STATE:
                    np.testing.assert_array_equal(candidate[key], original[key])
            self.assertEqual(candidate['action_is_pad'][1].sum(), 15)

    def test_serving_and_dataset_apply_identical_intervention(self):
        for split in ('train', 'validation'):
            for condition in ('FULL', 'MASK'):
                ds = subject.Dataset(self.manifest, split, condition)
                arrays = ds.arrays[0]
                images = {k:arrays[k][0] for k in ('cam_top', 'cam_side')}
                obs = subject.observation_numpy(images, arrays['joint_state'][0], ds.stats, condition)
                batch = ds.batch_numpy([(0, 0)])
                for key in obs:
                    np.testing.assert_array_equal(obs[key], batch[key][0])

    def test_raw_zero_is_not_normalized_zero_and_no_input_mutation(self):
        stats = self.manifest['stats']
        images = {k:np.zeros((224,224,3), dtype=np.uint8) for k in ('cam_top', 'cam_side')}
        raw_zero = subject.original.observation_numpy(images, np.zeros(5,np.float32), stats)
        self.assertTrue(np.any(raw_zero[subject.STATE] != 0))
        snapshot = raw_zero[subject.STATE].copy()
        masked = subject.condition_inputs(raw_zero, 'MASK')
        np.testing.assert_array_equal(raw_zero[subject.STATE], snapshot)
        np.testing.assert_array_equal(masked[subject.STATE], np.zeros(5,np.float32))
        mean = np.asarray(stats['state']['mean'], dtype=np.float32)
        mean_observation = subject.original.observation_numpy(images, mean, stats)
        np.testing.assert_array_equal(mean_observation[subject.STATE], masked[subject.STATE])

    def test_privileged_keys_and_unregistered_conditions_rejected(self):
        ds = subject.Dataset(self.manifest, 'train', 'FULL')
        batch = ds.batch_numpy([(0,0)])
        for name in ('block_xy','target_xy','mocap_xy','privileged_state','qpos'):
            with self.assertRaises(ValueError):
                subject.condition_inputs(dict(batch, **{name:np.zeros((1,2))}), 'FULL')
        with self.assertRaises(ValueError):
            subject.condition_inputs(batch, 'DROPOUT')

    def test_nonfinite_or_wrong_state_rejected(self):
        batch = subject.Dataset(self.manifest,'train','FULL').batch_numpy([(0,0)])
        for invalid in (np.full((1,5),np.nan,np.float32),np.zeros((1,6),np.float32),
                        np.zeros((1,5),np.int32),np.zeros((1,1,5),np.float32)):
            with self.assertRaises(ValueError):
                subject.condition_inputs(dict(batch, **{subject.STATE:invalid}), 'MASK')


if __name__ == '__main__':
    unittest.main(verbosity=2)
