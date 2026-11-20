"""Engineering fixtures for the original SO100 serving boundary."""

import hashlib
import json
import os
from pathlib import Path
import unittest

import numpy as np

from research.ab_b.serving import CAMERAS, STATE_NAMES, executed_absolute_xy, prepare_history


ENVELOPE = {'lower_m': (0.0, -0.25), 'upper_m': (0.5, 0.25)}


def observation(value):
    return {
        'cam_top': np.full((224, 224, 3), value, dtype=np.uint8),
        'cam_side': np.full((224, 224, 3), value + 1, dtype=np.uint8),
        **{name: float(value + index) for index, name in enumerate(STATE_NAMES)},
        'block_xy': (0.2, 0.1),
    }


class TestServingActions(unittest.TestCase):
    def test_ddim_selects_one_through_six_and_ignores_unused_lane_bounds(self):
        raw = np.arange(32, dtype=np.float32).reshape(16, 2) / 64
        raw[0] = (10.0, -10.0)
        served = executed_absolute_xy('ddim25', raw, **ENVELOPE)
        np.testing.assert_array_equal(served, raw[1:7])
        self.assertEqual(served.dtype, np.float32)
        served[0] = 0
        self.assertNotEqual(raw[1, 0], 0)

    def test_fte_serves_its_full_block_including_boundaries(self):
        raw = np.array([[0.0, -0.25], [0.5, 0.25]] * 3)
        np.testing.assert_array_equal(executed_absolute_xy('fte6', raw, **ENVELOPE), raw)

    def test_wrong_scope_shape_dtype_or_nonfinite_values_fail(self):
        for source, raw in (
            ('act16', np.zeros((16, 2))),
            ('ddim25', np.zeros((6, 2))),
            ('fte6', np.zeros((16, 2))),
            ('fte6', np.zeros((6, 2), dtype=int)),
            ('ddim25', np.full((16, 2), np.nan)),
        ):
            with self.subTest(source=source, shape=raw.shape), self.assertRaises(ValueError):
                executed_absolute_xy(source, raw, **ENVELOPE)

    def test_illegal_executed_lane_rejects_whole_block(self):
        raw = np.zeros((16, 2))
        raw[6, 1] = -0.26
        with self.assertRaisesRegex(ValueError, 'exceeds the absolute XY envelope'):
            executed_absolute_xy('ddim25', raw, **ENVELOPE)
        self.assertEqual(raw[6, 1], -0.26)

    def test_malformed_envelope_fails_closed(self):
        for lower in ((0, 0, 0), (False, True), (0, -np.inf), (0, 1)):
            with self.subTest(lower=lower), self.assertRaisesRegex(ValueError, 'envelope'):
                executed_absolute_xy('fte6', np.zeros((6, 2)), lower_m=lower, upper_m=(1, 1))


class TestServingHistory(unittest.TestCase):
    def test_adjacent_window_identity_covers_steps_cameras_and_joints(self):
        previous, current = observation(1), observation(2)
        frames, identity = prepare_history(previous, current, previous_step=5, current_step=6)
        self.assertEqual(set(frames[0]), {*CAMERAS, *STATE_NAMES})
        for name in CAMERAS:
            np.testing.assert_array_equal(frames[0][name], previous[name])
            np.testing.assert_array_equal(frames[1][name], current[name])
        self.assertEqual(prepare_history(previous, current, previous_step=5, current_step=6)[1], identity)
        self.assertNotEqual(prepare_history(previous, current, previous_step=11, current_step=12)[1], identity)
        current['cam_side'][0, 0, 0] = 99
        self.assertNotEqual(prepare_history(previous, current, previous_step=5, current_step=6)[1], identity)
        self.assertEqual(frames[1]['cam_side'][0, 0, 0], 3)
        current['cam_side'][0, 0, 0] = 3
        current['Wrist_Roll'] += 0.001
        self.assertNotEqual(prepare_history(previous, current, previous_step=5, current_step=6)[1], identity)

    def test_reset_repeat_and_nonadjacent_rejection(self):
        first = observation(0)
        frames, _ = prepare_history(first, first, previous_step=0, current_step=0)
        np.testing.assert_array_equal(frames[0]['cam_top'], frames[1]['cam_top'])
        self.assertFalse(np.shares_memory(frames[0]['cam_top'], frames[1]['cam_top']))
        with self.assertRaisesRegex(ValueError, 'reset history must repeat'):
            prepare_history(first, observation(1), previous_step=0, current_step=0)
        for previous_step, current_step in ((0, 6), (6, 6), (-1, 0), (False, 0)):
            with self.subTest(steps=(previous_step, current_step)), self.assertRaises(ValueError):
                prepare_history(first, first, previous_step=previous_step, current_step=current_step)

    def test_missing_or_invalid_observations_fail(self):
        for field, value in (
            ('cam_top', None),
            ('cam_side', np.zeros((3, 224, 224), dtype=np.uint8)),
            ('cam_side', np.zeros((224, 224, 3), dtype=np.float32)),
            ('Rotation', '0.1'),
            ('Elbow', np.inf),
        ):
            with self.subTest(field=field):
                current = observation(0)
                current[field] = value
                with self.assertRaisesRegex(ValueError, field):
                    prepare_history(observation(0), current, previous_step=0, current_step=1)


@unittest.skipUnless(os.environ.get('AB_B_HISTORICAL_ROOT'), 'requires the original evidence checkout')
class TestArchivedServingEvidence(unittest.TestCase):
    root = Path(os.environ.get('AB_B_HISTORICAL_ROOT', '.'))

    def read_unit(self, directory, key):
        stem = hashlib.sha256(key.encode()).hexdigest()
        path = directory / stem
        receipt = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        arrays = path.with_suffix('.npz')
        self.assertEqual(receipt['key'], key)
        self.assertEqual(hashlib.sha256(arrays.read_bytes()).hexdigest(), receipt['arrays_sha256'])
        return receipt['row'], arrays

    def test_first_retained_ddim_root_first_nonreset_query_matches_executed_lanes(self):
        units = self.root / 'runs/paper_sampler_20261012/units'
        # First root in the frozen sampler contract, first non-reset H6 call.
        episode = 'ddim25|home|20271003'
        row, trace_path = self.read_unit(units / 'evaluation', episode)
        event = row['query_receipts'][1]
        self.assertEqual((event['query_index'], event['absolute_step'], event['attempt']), (1, 6, 2))
        query, query_path = self.read_unit(units / 'teacher_queries', f'{episode}|attempt2')
        self.assertEqual((query['episode_key'], query['query_index'], query['NFE'], query['raw_slice']),
                         (episode, 1, 25, [1, 7]))
        with np.load(query_path, allow_pickle=False) as data, np.load(trace_path, allow_pickle=False) as trace:
            # The original environment declares [-1,1]^2. B's later frozen
            # scientific envelope will be bound separately.
            served = executed_absolute_xy('ddim25', data['raw16'], lower_m=(-1, -1), upper_m=(1, 1))
            self.assertEqual(hashlib.sha256(served.tobytes()).hexdigest(), event['served_sha256'])
            np.testing.assert_array_equal(served, trace['action_xy'][6:12])
            np.testing.assert_array_equal(data['joint_state'], trace['joint_state'][5:7])
            frames = [{**{cam: data[cam][i] for cam in CAMERAS},
                       **dict(zip(STATE_NAMES, data['joint_state'][i]))} for i in (0, 1)]
            checked, _ = prepare_history(*frames, previous_step=5, current_step=6)
            np.testing.assert_array_equal(checked[1]['cam_top'], data['cam_top'][1])

    def test_first_fte_train_episode_first_nonreset_window_matches_cached_h6(self):
        bridge = self.root / 'runs/fte_bridge_20261007'
        split = bridge / 'FTE_SPLIT.json'
        self.assertEqual(hashlib.sha256(split.read_bytes()).hexdigest(),
                         '07d4456aeab24700d4ab1ec0dd8373d6cf88df5083db9272d538ab88491f065b')
        episode = json.loads(split.read_text(encoding='utf-8'))['train'][0]['episode_id']
        material = self.root / 'runs/rbc_teacher_rollouts_20261006/material' / episode
        arrays = {key: np.load(material / f'{key}.npy', mmap_mode='r', allow_pickle=False)
                  for key in (*CAMERAS, 'joint_state', 'action_xy')}
        frames = [{**{cam: arrays[cam][step] for cam in CAMERAS},
                   **dict(zip(STATE_NAMES, arrays['joint_state'][step]))} for step in (5, 6)]
        history, _ = prepare_history(*frames, previous_step=5, current_step=6)
        np.testing.assert_array_equal(history[0]['cam_side'], arrays['cam_side'][5])
        np.testing.assert_array_equal(history[1]['cam_side'], arrays['cam_side'][6])

        cache = bridge / 'features' / f'train-{episode}.npz'
        self.assertEqual(hashlib.sha256(cache.read_bytes()).hexdigest(),
                         'bd78804174123cfaeaf8f38c2c6e30a922faead1ba5c6ae05abe8b81f2e4a181')
        with np.load(cache, allow_pickle=False) as cached:
            self.assertEqual(cached['anchors'][1], 6)
            self.assertEqual(cached['z'][1].shape, (266,))
            np.testing.assert_array_equal(cached['labels'][1], arrays['action_xy'][6:12])
