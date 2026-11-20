"""Synthetic extraction qualification; no real encoder, physics or network."""
from copy import deepcopy
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

MODULE_PATH = Path(__file__).with_name('extract.py')
module_spec = importlib.util.spec_from_file_location('research.ab_b.coverage_extract', MODULE_PATH)
core = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(core)


def pack(arrays):
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def synthetic_history(count):
    n = count*6
    camera = np.zeros((n+1, 224, 224, 3), dtype=np.uint8)
    camera[:, 0, 0, 0] = np.arange(n+1) % 251
    joints = np.zeros((n+1, 5), dtype=np.float32)
    joints[:, 0] = np.arange(n+1)
    actions = np.zeros((n+1, 2), dtype=np.float32)
    actions[:, 0] = .1+np.arange(n+1)*.0001
    actions[:, 1] = -.1
    # Terminal pseudo-label would be visibly different if accidentally consumed.
    actions[-1] = [.37, .14]
    return dict(cam_top=camera, cam_side=camera, joint_state=joints, action_xy=actions,
                privileged_sentinel=np.array('must never become an encoder input'))


class ExtractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(dir=MODULE_PATH.parent)
        cls.root = Path(cls.temp.name)
        stats = dict(schema='fte-action-stats-v1', episodes=24,
                     action=dict(min=[.07, -.15], max=[.38, .15]))
        stats_raw = json.dumps(stats).encode()
        (cls.root/'ACTION_STATS.json').write_bytes(stats_raw)
        rows = []
        for ei, count in enumerate([40]*23+[25]+[55]*3+[58]):
            arrays = synthetic_history(count)
            raw = pack(arrays)
            ancestor = sha256(str(ei).encode()).hexdigest()
            name = ancestor+'.npz'
            (cls.root/name).write_bytes(raw)
            indices = sorted({i for s in range(0, count*6, 6) for i in (max(0, s-1), s)})
            pins = {}
            for camera in core.CAMERAS:
                pins[camera] = dict(shape=list(arrays[camera].shape), dtype='uint8',
                                    selected_frame_bytes=len(indices)*224*224*3,
                                    selected_frame_sha256=core.array_sha(arrays[camera][indices]))
            rows.append(dict(ancestor=ancestor, partition='train' if ei < 24 else 'validation',
                             steps=count*6, h6_windows=count, file=name, **core.proof(raw),
                             selected_frame_indices=indices, selected_cameras=pins,
                             executed_h6_label_sha256=core.array_sha(arrays['action_xy'][:count*6].reshape(count, 6, 2))))
        members, roots, audit = {}, [], []
        for name, cut, count in core.ROOTS:
            steps = cut+6*np.arange(count, dtype=np.int64)
            camera = np.zeros((count, 2, 224, 224, 3), dtype=np.uint8)
            joints = np.zeros((count, 2, 5), dtype=np.float64)
            joints[:, 0, 0], joints[:, 1, 0] = steps-1, steps
            camera[:, :, 0, 0, 0] = joints[:, :, 0].astype(np.int64) % 251
            actions = np.zeros((count, 6, 2), dtype=np.float32)
            # Deliberately outside train normalization range; inside physical bounds.
            actions[:] = [.389, .16]
            histories = []
            for wi, step in enumerate(steps):
                frames = core.frames_at(camera[wi], camera[wi], joints[wi], (0, 1))
                _, digest = core.prepare_history(*frames, previous_step=int(step)-1, current_step=int(step))
                histories.append(digest)
            arrays = dict(cam_top=camera, cam_side=camera, joints=joints, actions=actions,
                          steps=steps, input_sha256=np.array(histories, dtype='U64'))
            raw = pack(arrays)
            members[name+'_RECOVERED.npz'] = raw
            roots.append(dict(root_id=name, physical_root_sha256=sha256(name.encode()).hexdigest(),
                              cut_after_executed_control=cut))
            audit.append(dict(root_id=name, full_windows=count, archive_npz=core.proof(raw),
                              arrays={k: core.array_proof(v) for k, v in arrays.items()}))
        cls.spec = dict(historical_manifest=dict(schema='ab-b-bottleneck-input-v1', version=1,
                            private=True, learner_fields=core.LEARNER_FIELDS, episodes=rows,
                            action_stats=core.proof(stats_raw)), action_stats=stats,
                        action_bounds_m=[[.075, -.17], [.39, .17]], recovery_roots=roots, recovery_audit=audit)
        cls.members = members
        cls.original_proofs = {p.name: core.proof(p.read_bytes()) for p in cls.root.iterdir()}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @staticmethod
    def encoder(frames):
        for frame in frames:
            assert set(frame) == {*core.CAMERAS, *core.STATE_NAMES}
            for camera in core.CAMERAS:
                assert not frame[camera].flags.writeable
                assert frame[camera][0, 0, 0] == int(frame['Rotation']) % 251
        value = np.zeros(266, np.float32)
        value[:2] = [frame['Rotation'] for frame in frames]
        return value

    def output(self, name):
        return self.root/(name+'.npz')

    def test_full_inventory_physical_labels_partition_and_past_only(self):
        calls, guards = [], []
        def encode(frames):
            calls.append(len(guards))
            return self.encoder(frames)
        path = self.output('complete')
        receipt = core.extract(self.spec, self.root, self.members, encode, path, lambda: guards.append(True))
        self.assertEqual(receipt['encoder_calls'], 1522)
        self.assertEqual(receipt['unique_windows'], 1522)
        self.assertEqual(len(calls), 1522)
        self.assertEqual(len(set(calls)), 1522)  # Guard was called before every encode.
        self.assertEqual([r['windows'] for r in receipt['roots'][-4:]], [49, 99, 129, 77])
        self.assertEqual(receipt['teacher_queries'], receipt['policy_queries'], receipt['physics_controls'])
        self.assertEqual(receipt['physics_controls'], 0)
        with np.load(path, allow_pickle=False) as cache:
            self.assertEqual(cache['conditions'].shape, (1522, 266))
            self.assertEqual(cache['conditions'].dtype, np.float32)
            self.assertEqual(int(cache['train'].sum()), 1299)
            self.assertEqual(int((~cache['train'][:1168]).sum()), 223)
            self.assertTrue(cache['train'][1168:].all())
            self.assertEqual(list(cache['source_kind'][:1168]), ['historical']*1168)
            self.assertEqual(list(cache['source_kind'][1168:]), ['recovery']*354)
            np.testing.assert_array_equal(cache['conditions'][:, 0], np.maximum(0, cache['anchors']-1))
            np.testing.assert_array_equal(cache['conditions'][:, 1], cache['anchors'])
            np.testing.assert_array_equal(cache['labels'][0, :, 0], (.1+np.arange(6)*.0001).astype(np.float32))
            np.testing.assert_array_equal(cache['labels'][1168:], np.broadcast_to(np.array([.389, .16], np.float32), (354, 6, 2)))
            self.assertGreater(float(cache['labels'][1168, 0, 0]), float(cache['minimum'][0]+cache['span'][0]))
            self.assertEqual(cache['anchors'][1168], 234)
            self.assertEqual(cache['ancestors'][1168], self.spec['recovery_roots'][0]['physical_root_sha256'])
            for key in cache.files:
                self.assertEqual(core.array_proof(cache[key]), receipt['arrays'][key])
        for name, pin in self.original_proofs.items():
            self.assertEqual(core.proof((self.root/name).read_bytes()), pin)
        self.assertEqual(self.members, type(self).members)
        with self.assertRaisesRegex(ValueError, 'output exists'):
            core.extract(self.spec, self.root, self.members, self.encoder, path, lambda: None)

    def test_guard_interruption_no_partial_commit_or_retry(self):
        calls = []
        def encode(frames):
            calls.append(1)
            return self.encoder(frames)
        def guard():
            if len(calls) == 3:
                raise RuntimeError('bounded stop')
        path = self.output('stopped')
        with self.assertRaisesRegex(RuntimeError, 'bounded stop'):
            core.extract(self.spec, self.root, self.members, encode, path, guard)
        self.assertEqual(len(calls), 3)
        self.assertFalse(path.exists())
        self.assertEqual(list(self.root.glob(path.name+'.*.tmp')), [])

    def test_encoder_nonfinite_no_commit(self):
        path = self.output('nonfinite')
        with self.assertRaisesRegex(ValueError, 'encoder condition ABI'):
            core.extract(self.spec, self.root, self.members, lambda _: np.full(266, np.nan, np.float32), path, lambda: None)
        self.assertFalse(path.exists())

    def test_bad_manifest_rejected_before_encode(self):
        for mutation in ('partition', 'privileged'):
            spec = deepcopy(self.spec)
            if mutation == 'partition':
                spec['historical_manifest']['episodes'][0]['partition'] = 'validation'
            else:
                spec['historical_manifest']['learner_fields'] = core.LEARNER_FIELDS+['truth']
            with self.assertRaises(ValueError):
                core.extract(spec, self.root, self.members, lambda _: self.fail('encoded invalid spec'),
                             self.output('invalid-'+mutation), lambda: None)

    def test_bad_arrays_are_rejected_before_allocation(self):
        layouts = dict(actions=([(1, 6, 2)], np.float32))
        bad_values = [np.zeros((1, 6, 2), np.float64), np.zeros((2, 6, 2), np.float32),
                      np.full((1, 6, 2), np.nan, np.float32), np.array([object()], dtype=object)]
        for value in bad_values:
            with self.assertRaises(ValueError):
                core.load_arrays(pack(dict(actions=value)), layouts, 1024, exact=True)
        with self.assertRaisesRegex(ValueError, 'inventory'):
            core.load_arrays(pack(dict(actions=np.zeros((1, 6, 2), np.float32), truth=np.zeros(1))), layouts, 1024, exact=True)
        with self.assertRaisesRegex(ValueError, 'capacity|oversized'):
            core.load_arrays(pack(dict(actions=np.zeros((1, 6, 2), np.float32))), layouts, 16, exact=True)

    def test_recovery_clock_label_and_byte_tampering_rejected(self):
        name, cut, count = core.ROOTS[0]
        original = self.members[name+'_RECOVERED.npz']
        pin = self.spec['recovery_audit'][0]
        bounds = np.array(self.spec['action_bounds_m'])
        with self.assertRaisesRegex(ValueError, 'NPZ hash'):
            core.recovery_arrays(original+b'changed', pin, cut, count, bounds)
        for field, message in [('steps', 'clock'), ('actions', 'envelope')]:
            with np.load(io.BytesIO(original), allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            if field == 'steps':
                arrays[field][1] += 1
            else:
                arrays[field][0, 0, 0] = .5
            raw = pack(arrays)
            changed_pin = dict(archive_npz=core.proof(raw), arrays={k: core.array_proof(v) for k, v in arrays.items()})
            # Even a caller-approved digest cannot change the fixed clock/bounds.
            with self.assertRaisesRegex(ValueError, message):
                core.recovery_arrays(raw, changed_pin, cut, count, bounds)


if __name__ == '__main__':
    unittest.main()
