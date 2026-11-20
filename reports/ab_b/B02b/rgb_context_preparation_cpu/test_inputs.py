"""Causality checks for future-action supervision and cached RGB context."""
import copy
import unittest

import numpy as np

from .prepare import point_features, source_pair


def frame(value, available=True):
    return {color: dict(xy=[value, value + 1], count=50, available=available)
            for color in ('green', 'yellow')}


def example():
    return {
        6: dict(start=0, end=6, variants=dict(
            memory=dict(pixel_observations=[frame(0), frame(6)]),
            adjacent=dict(pixel_observations=[frame(5), frame(6)]))),
        12: dict(start=6, end=12, variants=dict(
            memory=dict(pixel_observations=[frame(6), frame(12)]),
            adjacent=dict(pixel_observations=[frame(11), frame(12)]))),
    }


class InputClockTests(unittest.TestCase):
    def test_reset_does_not_use_first_supervised_block_end(self):
        windows = example()
        before = point_features(*source_pair(windows, 0)[:3])
        windows[6]['variants']['memory']['pixel_observations'][1] = frame(200)
        windows[6]['variants']['adjacent']['pixel_observations'] = [frame(201), frame(202)]
        np.testing.assert_array_equal(before, point_features(*source_pair(windows, 0)[:3]))
        self.assertEqual(source_pair(windows, 0)[3], [0, 0, 0])

    def test_anchor_uses_past_endpoint_not_supervised_future(self):
        windows = example()
        previous, current, goal, clocks = source_pair(windows, 6)
        self.assertEqual(clocks, [5, 6, 0])
        self.assertEqual(current['green']['xy'], [6, 7])
        before = point_features(previous, current, goal)
        windows[12]['variants']['adjacent']['pixel_observations'] = [frame(220), frame(221)]
        np.testing.assert_array_equal(before, point_features(*source_pair(windows, 6)[:3]))

    def test_missing_point_keeps_sample_and_count(self):
        missing = frame(100, available=False)
        values = point_features(missing, frame(5), frame(0))
        np.testing.assert_array_equal(values[:2], [0, 0])
        self.assertEqual(values.shape, (12,))
        self.assertEqual(values[9], 0)
        self.assertEqual(values[10:].tolist(), [1, 1])
        self.assertGreater(values[6], 0)

    def test_extractor_does_not_change_input_frames(self):
        windows = example()
        original = copy.deepcopy(windows)
        point_features(*source_pair(windows, 6)[:3])
        self.assertEqual(windows, original)


if __name__ == '__main__':
    unittest.main()
