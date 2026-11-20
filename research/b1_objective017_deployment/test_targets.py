"""Small rejection fixtures and exact local historical target parity."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import targets


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path('.runtime'))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / 'data'
        self.data.mkdir()
        self.action = self.data / 'action.npy'
        self.values = np.array([[.123456789, -.2, .3, 1.], [.4, .5, -.6, -1.]], dtype=np.float32)
        np.save(self.action, self.values)
        self.metadata = {'contract_id': targets.CONTRACT_ID,
            'data': {'expanded_ids': [f'train{i}' for i in range(120)]},
            'episodes': [{'id': f'train{i}', 'files': {'action': {
                'path': 'action.npy', 'sha256': digest(self.action.read_bytes())}}} for i in range(120)]}
        self.metadata['episodes'].append({'id': 'holdout', 'files': {'action': {'path': 'DO_NOT_OPEN'}}})
        self.anchors = [{'episode_id': 'train0', 'frame': i, 'group': 'lateral'} for i in range(2)]
        self.schedule = self.root / 'schedule.json'

    def check(self):
        raw = json.dumps({'anchors': self.anchors}).encode()
        self.schedule.write_bytes(raw)
        metadata_raw = json.dumps(self.metadata).encode()
        (self.data / 'cubeplace_contract.json').write_bytes(metadata_raw)
        with patch.object(targets, 'SCHEDULE_SHA', digest(raw)), patch.object(
                targets, 'METADATA_SHA', {'cubeplace_contract.json': digest(metadata_raw)}):
            return targets.load_targets(self.schedule, self.data, {'schedule': {'sha256': digest(raw)}})

    def test_exact_values_and_only_one_array_load(self):
        with patch.object(targets.np, 'load', wraps=np.load) as load:
            result = self.check()
        self.assertEqual(result, {('train0', i): self.values[i].tolist() for i in range(2)})
        self.assertEqual(load.call_count, 1)
        self.assertFalse(load.call_args.kwargs['allow_pickle'])

    def test_non_training_anchor_rejected_before_arrays(self):
        self.anchors.append({'episode_id': 'holdout', 'frame': 0})
        with patch.object(targets.np, 'load') as load, self.assertRaisesRegex(ValueError, 'Non-training'):
            self.check()
        load.assert_not_called()

    def test_action_corruption(self):
        self.action.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'Original action differs'):
            self.check()

    def test_bad_frames(self):
        for frame in (-1, True, 1.5, 2):
            with self.subTest(frame=frame):
                self.anchors[0]['frame'] = frame
                with self.assertRaises(ValueError):
                    self.check()

    def test_repeated_anchor(self):
        self.anchors.append(self.anchors[0])
        with self.assertRaisesRegex(ValueError, 'repeated anchor'):
            self.check()

    def test_invalid_training_ids(self):
        self.metadata['data']['expanded_ids'][1] = 'train0'
        with self.assertRaisesRegex(ValueError, '120 unique'):
            self.check()

    def test_unsafe_paths(self):
        for name in ('../action.npy', '/action.npy', 'C:/action.npy', 'sub\\action.npy', './action.npy', ''):
            with self.subTest(name=name):
                self.metadata['episodes'][0]['files']['action']['path'] = name
                with self.assertRaisesRegex(ValueError, 'Unsafe training path'):
                    self.check()

    def test_resolved_escape(self):
        with patch.object(Path, 'resolve', return_value=self.root.parent.resolve()):
            with self.assertRaisesRegex(ValueError, 'escapes'):
                targets._safe_path(self.data.resolve() / 'inside', 'action.npy')

    def test_invalid_arrays(self):
        for array in (np.zeros((2, 3)), np.full((2, 4), np.nan), np.array([['bad'] * 4] * 2)):
            with self.subTest(dtype=str(array.dtype), shape=array.shape):
                np.save(self.action, array)
                self.metadata['episodes'][0]['files']['action']['sha256'] = digest(self.action.read_bytes())
                with self.assertRaisesRegex(ValueError, 'Invalid original action'):
                    self.check()

    def test_schedule_and_metadata_pins(self):
        self.check()
        sha = digest(self.schedule.read_bytes())
        with patch.object(targets, 'SCHEDULE_SHA', sha):
            with self.assertRaisesRegex(ValueError, 'Schedule identity'):
                targets.load_targets(self.schedule, self.data, {'schedule': {'sha256': '0' * 64}})
            with self.assertRaisesRegex(ValueError, 'Original metadata'):
                targets.load_targets(self.schedule, self.data, {'schedule': {'sha256': sha}})
            self.schedule.write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'Schedule identity'):
                targets.load_targets(self.schedule, self.data, {'schedule': {'sha256': sha}})


class LocalOriginalTests(unittest.TestCase):
    def test_exact_accept_screen_parity(self):
        root = Path(__file__).resolve().parents[2]
        schedule = root / '.runtime/b1_exposure_screen_20261025/SCHEDULE.json'
        data = root / '.runtime/b1_exposure_screen_20261025/staged_training001'
        candidate = root / 'reports/project_status_20261028/b1_objective017/CONTRACT_CANDIDATE.json'
        if not all(p.exists() for p in (schedule, data / 'cubeplace_contract.json', candidate)):
            self.skipTest('Original local staged data unavailable; no download permitted')
        contract = json.loads(candidate.read_bytes())
        actual = targets.load_targets(schedule, data, contract)
        # Independent reproduction of the historical accept_screen indexing.
        metadata = json.loads((data / 'cubeplace_contract.json').read_bytes())
        rows = {r['id']: r for r in metadata['episodes']}
        original, arrays = {}, {}
        anchors = json.loads(schedule.read_bytes())['anchors']
        for anchor in anchors:
            eid, frame = anchor['episode_id'], anchor['frame']
            self.assertIn(eid, metadata['data']['expanded_ids'])
            if eid not in arrays:
                arrays[eid] = np.load(data / rows[eid]['files']['action']['path'], allow_pickle=False)
            original[eid, frame] = arrays[eid][frame].tolist()
        self.assertEqual(len(actual), 908)
        self.assertEqual(actual, original)


if __name__ == '__main__':
    unittest.main()
