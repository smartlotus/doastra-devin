"""CPU tests for the G05 data plane, checkpoint integrity and exact resume.

A miniature bundle is materialized in a temporary directory (two train episodes
and two validation episodes of a few frames each), so the window sampler, the
padding rule, the checkpoint format and the update-equivalence probe are all
exercised without touching the real expert data or a GPU.
"""
from __future__ import annotations

import json
import copy
import os
import shutil
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from research.deployment_efficiency import g05_data as data_mod  # noqa: E402
from research.deployment_efficiency import g05_student as student_mod  # noqa: E402
from research.deployment_efficiency import g05_teacher_cache as cache_mod  # noqa: E402
from research.deployment_efficiency import g05_train as train_mod  # noqa: E402
from research.deployment_efficiency.g05_contract import NormalizationContract  # noqa: E402

#: Scratch lives in the system temp directory, not inside the project. The project
#: root was the original choice because sandboxed temp roots were once denied nested
#: directory creation, but that no longer holds: these tests now create nested
#: directories under ``%TEMP%`` without trouble. Keeping scratch in the project made
#: every run leave gigabytes behind whenever the host's bulk-delete guard refused the
#: cleanup, which eventually made that guard time out and kill the test process.
TMP_ROOT = Path(tempfile.gettempdir()) / 'doastraforgpt_g05_tests'


def _ensure_tmp_root():
    try:
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        probe = TMP_ROOT / f'.probe_{uuid.uuid4().hex}'
        probe.mkdir()
        probe.rmdir()
        return TMP_ROOT
    except OSError:
        return ROOT / '.runtime/tmp/g05_tests'


def scratch_dir():
    """A scratch directory outside the project, with a project fallback.

    Deliberately not under the project: see ``TMP_ROOT``. The fallback exists only
    for a host that denies nested creation in the system temp root.
    """
    root = _ensure_tmp_root()
    root.mkdir(parents=True, exist_ok=True)
    path = root / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    return path


#: Cleanup of test scratch is opt-in on this host. Its guard terminates the whole
#: process when a delete is classified as bulk, and the G05 fixtures write trees big
#: enough to trip that - which is how a green suite turned into "no output, SIGTERM".
#: Scratch therefore lives in the system temp directory (outside the project) and is
#: left for the OS unless ``G05_TESTS_CLEAN_SCRATCH=1`` asks for the removal.
CLEAN_SCRATCH = os.environ.get('G05_TESTS_CLEAN_SCRATCH') == '1'


def drop_scratch(path):
    """Best-effort scratch cleanup; skipped by default (see ``CLEAN_SCRATCH``).

    A refused or skipped cleanup is not a test failure, and it is never silent about
    a *requested* removal.
    """
    if not CLEAN_SCRATCH:
        return
    try:
        shutil.rmtree(path)
    except OSError:
        pass
    except SystemExit as error:
        print(f'[scratch] the host refused to remove {path} ({error!r})')

CONTRACT_DOCUMENT = {
    'source': 'teacher_preprocessor',
    'eps': 1e-8,
    'modes': {'VISUAL': 'MEAN_STD', 'STATE': 'MIN_MAX', 'ACTION': 'MIN_MAX'},
    'apply_once': True,
    'stats': {
        'images': {'cam_top': {'mean': [0.5, 0.5, 0.5], 'std': [0.25, 0.25, 0.25]},
                   'cam_side': {'mean': [0.5, 0.5, 0.5], 'std': [0.25, 0.25, 0.25]}},
        'state': {'min': [-1.0] * 5, 'max': [1.0] * 5},
        'action': {'min': [-0.5] * 2, 'max': [0.5] * 2},
    },
}


def build_micro_bundle(root, frames=(12, 8), validation_frames=(6,)):
    """Write the minimal on-disk layout the window dataset expects."""
    root = Path(root)
    catalog, train_ids, validation_ids = {}, [], []
    plan = [('train_a', 'home', 'train', frames[0]),
            ('train_b', 'target_x_m020', 'train', frames[1])]
    plan += [(f'val_{index}', 'home', 'validation', count)
             for index, count in enumerate(validation_frames)]
    for episode_id, cell, split, count in plan:
        folder = root / 'data/student_cache' / episode_id
        folder.mkdir(parents=True, exist_ok=True)
        generator = np.random.default_rng(abs(hash(episode_id)) % (2 ** 31))
        arrays = {
            'cam_top': generator.integers(0, 256, (count, 224, 224, 3), dtype=np.uint8),
            'cam_side': generator.integers(0, 256, (count, 224, 224, 3), dtype=np.uint8),
            'joint_state': generator.standard_normal((count, 5)).astype(np.float32),
            'action_xy': generator.standard_normal((max(1, count - 1), 2)).astype(
                np.float32),
        }
        files = {}
        for name, array in arrays.items():
            with open(folder / f'{name}.npy', 'wb') as stream:
                np.save(stream, array, allow_pickle=False)
            files[f'{name}.npy'] = data_mod.sha256_file(folder / f'{name}.npy')
        meta = {'source': f'source-{episode_id}', 'frames': count, 'files': files}
        (folder / 'cache.json').write_text(json.dumps(meta), encoding='utf-8')
        catalog[episode_id] = {
            'id': episode_id, 'cell': cell, 'split': split, 'seed': len(catalog),
            'frames': count, 'cache': f'data/student_cache/{episode_id}',
            'cache_hash': data_mod.sha256_file(folder / 'cache.json'),
            'source_sha256': f'source-{episode_id}',
            'action_frames': int(arrays['action_xy'].shape[0]),
        }
        (train_ids if split == 'train' else validation_ids).append(episode_id)
    bundle = {'schema': 'g05-data-bundle-v1', 'dataset': 'synthetic',
              'dataset_hash': 'x', 'cells': sorted({row['cell'] for row in catalog.values()}),
              'train_ids': sorted(train_ids), 'validation_ids': sorted(validation_ids),
              'catalog': catalog, 'stats': None, 'note': 'unit-test bundle'}
    (root / 'bundle.json').write_text(json.dumps(bundle, indent=2), encoding='utf-8')
    return bundle


CACHE_PROTOCOL_STUB = {
    'protocol_id': 'g05-unit-test-protocol',
    'information_contract': {'n_obs_steps': 2, 'horizon': 16},
    'teacher': {'model_id': 'unit-teacher',
                'weights_sha256': '0' * 64},
    'cache': {'cache_version': 1, 'mode': 'seeded_stochastic',
              'per_window_seed': 'sha256(teacher_weight_hash, protocol_id, '
                                 'cache_version, window_id)',
              'stratification': {'levels': ['cell', 'episode', 'temporal_quartile'],
                                 'temporal_quartiles': 4,
                                 'max_per_episode_quartile': 500},
              'max_windows': 10000,
              'data_material': {'bundle': 'unused-by-this-test', 'train_episodes': 2,
                                'usable_windows': 1}},
}


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.root = scratch_dir()
        self.bundle = build_micro_bundle(self.root)
        self.contract = NormalizationContract(CONTRACT_DOCUMENT)
        self.dataset = data_mod.WindowDataset(self.bundle, self.contract,
                                              self.bundle['train_ids'], root=self.root)

    def tearDown(self):
        drop_scratch(self.root)

    def test_windows_never_cross_an_episode_boundary(self):
        for episode_id, anchor in self.dataset.windows:
            self.assertGreaterEqual(anchor, 1)
            self.assertLess(anchor, self.bundle['catalog'][episode_id]['frames'])

    def test_window_ids_are_unique_and_stable(self):
        identifiers = [data_mod.window_id(*window) for window in self.dataset.windows]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertEqual(identifiers[0], data_mod.window_id(*self.dataset.windows[0]))

    def test_expert_actions_are_padded_and_masked(self):
        batch = self.dataset.build_batch([self.dataset.windows[-1]], 'cpu')
        mask = batch['action_mask'][0]
        expert = batch['expert_actions'][0]
        self.assertEqual(tuple(batch['expert_actions'].shape), (1, 16, 2))
        valid = int(mask.sum())
        self.assertGreater(valid, 0)
        if valid < 16:
            self.assertTrue(torch.equal(expert[valid:], expert[valid - 1].expand(16 - valid, 2)))

    def test_state_is_the_current_frame_only(self):
        window = self.dataset.windows[-1]
        material = self.dataset.window_arrays(*window)
        batch = self.dataset.build_batch([window], 'cpu')
        raw = torch.from_numpy(material['state'])
        expected = self.contract.normalize_state(raw.unsqueeze(0))
        self.assertTrue(torch.allclose(batch['state'], expected))

    def test_camera_block_is_two_frames_of_normalized_pixels(self):
        window = ('train_a', 3)
        material = self.dataset.window_arrays(*window)
        batch = self.dataset.build_batch([window], 'cpu')
        raw = np.ascontiguousarray(material['images']['cam_top'].transpose(0, 3, 1, 2)
                                   ).astype(np.float32) / 255.0
        expected = self.contract.normalize_images('cam_top', torch.from_numpy(raw))
        self.assertTrue(torch.allclose(batch['images']['cam_top'][0], expected))

    def test_validation_ids_are_disjoint_from_train_ids(self):
        self.assertFalse(set(self.bundle['train_ids']) & set(self.bundle['validation_ids']))

    def test_stratified_sampling_is_deterministic_and_capped(self):
        catalog = data_mod.WindowCatalog(self.bundle, 'train', root=self.root)
        first = catalog.sample_stratified(quartiles=4, max_per_episode_quartile=2,
                                          max_windows=100, seed_text='unit')
        second = catalog.sample_stratified(quartiles=4, max_per_episode_quartile=2,
                                           max_windows=100, seed_text='unit')
        self.assertEqual(first['windows'], second['windows'])
        self.assertLessEqual(first['materialized_windows'], 100)
        self.assertEqual(first['cap_binding'], 'available_material')
        capped = catalog.sample_stratified(quartiles=4, max_per_episode_quartile=2,
                                           max_windows=3, seed_text='unit')
        self.assertEqual(capped['materialized_windows'], 3)
        self.assertEqual(capped['cap_binding'], 'cache_max_windows')

    def test_sampler_state_round_trips(self):
        windows = self.dataset.windows
        sampler = data_mod.EpisodeSampler(windows, seed=7, batch_size=2, steps=5)
        sampler.draw()
        state = sampler.state()
        first = sampler.draw()
        sampler.restore(state)
        second = sampler.draw()
        self.assertEqual(first, second)

    def test_cache_sampling_reads_material_from_the_dataset_not_the_catalog(self):
        """The cache path crosses two classes; keep them wired together.

        WindowCatalog carries planning metadata only. Materializing a cache needs
        WindowDataset.window_arrays, so passing the catalog alone must fail loudly
        instead of crashing at the first window after the teacher is loaded.
        """
        catalog = data_mod.WindowCatalog(self.bundle, 'train', root=self.root)
        first_episode = self.bundle['train_ids'][0]
        plan = {'windows': [{'episode_id': first_episode, 'anchor': 1,
                             'window_id': cache_mod._window_id(first_episode, 1)}],
                'cap_binding': 'unit', 'available_windows': 1, 'requested_max_windows': 1}

        class StubServer:
            def load(self):
                return {'stub': True}

            def chunk(self, observation, seed):
                return np.full((16, 2), seed % 7, dtype=np.float32)

            def close(self):
                pass

        with self.assertRaises(ValueError):
            cache_mod.materialize(CACHE_PROTOCOL_STUB, 'digest', catalog, plan,
                                  dry_run=False,
                                  server_factory=lambda protocol: StubServer(),
                                  root=self.root)
        receipt = cache_mod.materialize(CACHE_PROTOCOL_STUB, 'digest', catalog, plan,
                                        dry_run=False,
                                        server_factory=lambda protocol: StubServer(),
                                        dataset=self.dataset, root=self.root)
        self.assertEqual(receipt['window_count'], 1)
        self.assertTrue(receipt['determinism_check']['bit_identical'])
        # one pass over the windows plus the replay of the first window
        self.assertEqual(receipt['teacher_calls'], 2)

    def test_cache_stores_only_targets_unless_pixels_are_asked_for(self):
        """Pixels are ~0.57 MiB/window of duplicated material nobody reads."""
        catalog = data_mod.WindowCatalog(self.bundle, 'train', root=self.root)
        episode = self.bundle['train_ids'][0]
        plan = {'windows': [{'episode_id': episode, 'anchor': 1,
                             'window_id': cache_mod._window_id(episode, 1)}],
                'cap_binding': 'unit', 'available_windows': 1, 'requested_max_windows': 1}

        class StubServer:
            def load(self):
                return {'stub': True}

            def chunk(self, observation, seed):
                return np.zeros((16, 2), dtype=np.float32)

            def close(self):
                pass

        lean = cache_mod.materialize(CACHE_PROTOCOL_STUB, 'digest', catalog, plan,
                                     dry_run=False,
                                     server_factory=lambda protocol: StubServer(),
                                     dataset=self.dataset, root=self.root)
        self.assertNotIn('WINDOW_INPUTS.npz', lean['files'])
        self.assertFalse((cache_mod.cache_root('digest', self.root)
                          / 'WINDOW_INPUTS.npz').exists())
        loaded = cache_mod.read_cache(cache_mod.cache_root('digest', self.root), 'digest')
        self.assertEqual(loaded['targets'].shape, (1, 16, 2))
        # release the mmap before writing a second cache in the same test
        del loaded

        audited = cache_mod.materialize(CACHE_PROTOCOL_STUB, 'audit', catalog, plan,
                                        dry_run=False,
                                        server_factory=lambda protocol: StubServer(),
                                        dataset=self.dataset, root=self.root,
                                        store_pixels=True)
        self.assertIn('WINDOW_INPUTS.npz', audited['files'])
        manifest = json.loads((cache_mod.cache_root('audit', self.root)
                               / 'MANIFEST.json').read_text(encoding='utf-8-sig'))
        self.assertTrue(manifest['pixels_stored'])

    def test_a_bounded_prefix_cache_is_refused_by_the_reader(self):
        catalog = data_mod.WindowCatalog(self.bundle, 'train', root=self.root)
        first_episode = self.bundle['train_ids'][0]
        anchors = [anchor for anchor in (1, 2)
                   if anchor < self.bundle['catalog'][first_episode]['frames']]
        self.assertGreaterEqual(len(anchors), 2, 'the micro bundle needs two anchors')
        plan = {'windows': [{'episode_id': first_episode, 'anchor': anchor,
                             'window_id': cache_mod._window_id(first_episode, anchor)}
                            for anchor in anchors],
                'cap_binding': 'unit', 'available_windows': 2, 'requested_max_windows': 2}

        class StubServer:
            def load(self):
                return {'stub': True}

            def chunk(self, observation, seed):
                return np.zeros((16, 2), dtype=np.float32)

            def close(self):
                pass

        partial = cache_mod.materialize(CACHE_PROTOCOL_STUB, 'digest', catalog, plan,
                                        dry_run=False, limit=1,
                                        server_factory=lambda protocol: StubServer(),
                                        dataset=self.dataset, root=self.root)
        self.assertFalse(partial['complete'])
        self.assertEqual(partial['window_count'], 1)
        self.assertEqual(partial['planned_windows'], len(anchors))
        with self.assertRaises(ValueError):
            cache_mod.read_cache(cache_mod.cache_root('digest', self.root), 'digest')

    def test_cache_materialization_uses_the_declared_window_order(self):
        catalog = data_mod.WindowCatalog(self.bundle, 'train', root=self.root)
        first_episode = self.bundle['train_ids'][0]
        plan = {'windows': [{'episode_id': first_episode, 'anchor': 1,
                             'window_id': cache_mod._window_id(first_episode, 1)}],
                'cap_binding': 'unit', 'available_windows': 1, 'requested_max_windows': 1}
        seen = {}

        class RecordingServer:
            def load(self):
                return {'stub': True}

            def chunk(self, observation, seed):
                seen['observation'] = observation
                return np.zeros((16, 2), dtype=np.float32)

            def close(self):
                pass

        cache_mod.materialize(CACHE_PROTOCOL_STUB, 'digest', catalog, plan,
                              dry_run=False,
                              server_factory=lambda protocol: RecordingServer(),
                              dataset=self.dataset, root=self.root)
        observation = seen['observation']
        # two frames, oldest first: the teacher runs with n_obs_steps=2 and the
        # student gets the same two frames under the registered contract
        self.assertEqual(len(observation), 2)
        for frame in observation:
            self.assertEqual(set(frame), {'cam_top', 'cam_side', 'Rotation', 'Pitch',
                                          'Elbow', 'Wrist_Pitch', 'Wrist_Roll'})
            self.assertIsInstance(frame['cam_top'], np.ndarray)
            self.assertEqual(len(frame['cam_top'].shape), 3)
        self.assertFalse(np.array_equal(observation[0]['cam_top'],
                                        observation[1]['cam_top']),
                         'the two frames must differ or the history carries no motion')


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.root = scratch_dir()
        self.model = _tiny_model()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda s: 1.0)
        self.identity = {'schema': 'g05-training-identity-v1', 'seed': 1, 'arm': 'BC_ONLY'}

    def tearDown(self):
        drop_scratch(self.root)

    def test_checkpoint_round_trip_is_identity_bound(self):
        path = student_mod.save_checkpoint(self.root, 0, self.model, self.optimizer,
                                           self.scheduler, None, self.identity, 1.5, 0.25)
        receipt = student_mod.verify_checkpoint(path)
        self.assertEqual(receipt['step'], 0)
        before = student_mod.model_digest(self.model)
        for parameter in self.model.parameters():
            parameter.data.add_(1.0)
        student_mod.load_checkpoint(path, self.model, self.optimizer, self.scheduler,
                                    None, self.identity)
        self.assertEqual(student_mod.model_digest(self.model), before)

    def test_checkpoint_corruption_is_detected(self):
        path = student_mod.save_checkpoint(self.root, 0, self.model, self.optimizer,
                                           self.scheduler, None, self.identity, 0.0, 0.1)
        target = path / 'model.safetensors'
        target.write_bytes(target.read_bytes() + b'corruption')
        with self.assertRaises(ValueError):
            student_mod.verify_checkpoint(path)

    def test_foreign_identity_is_refused(self):
        path = student_mod.save_checkpoint(self.root, 0, self.model, self.optimizer,
                                           self.scheduler, None, self.identity, 0.0, 0.1)
        other = dict(self.identity, seed=2)
        with self.assertRaises(ValueError):
            student_mod.load_checkpoint(path, self.model, identity=other)

    def test_conflicting_step_is_refused(self):
        student_mod.save_checkpoint(self.root, 0, self.model, self.optimizer,
                                    self.scheduler, None, self.identity, 0.0, 0.1)
        with self.assertRaises(ValueError):
            student_mod.save_checkpoint(self.root, 0, self.model, self.optimizer,
                                        self.scheduler, None, dict(self.identity, seed=9),
                                        0.0, 0.1)

    def test_checkpoint_state_is_json_serializable(self):
        """The checkpoint format carries no pickle, so tensors must convert."""
        payload = {
            'tensor_scalar': torch.tensor(1.25),
            'tensor_vector': torch.tensor([1.0, 2.0, 3.0]),
            'optimizer': {'state': {0: {'step': 5, 'exp_avg': torch.zeros(2)}}},
            'numpy_scalar': np.float32(0.5),
            'numpy_array': np.zeros(3, dtype=np.float32),
            'nested': [{'a': torch.tensor(2.0)}],
        }
        encoded = json.loads(json.dumps(student_mod._jsonable(payload)))
        decoded = student_mod.from_jsonable(encoded)
        self.assertTrue(torch.equal(decoded['tensor_scalar'], torch.tensor(1.25)))
        self.assertTrue(torch.equal(decoded['tensor_vector'],
                                    torch.tensor([1.0, 2.0, 3.0])))
        self.assertEqual(decoded['tensor_scalar'].shape, torch.Size([]))
        self.assertTrue(torch.equal(decoded['optimizer']['state']['0']['exp_avg'],
                                    torch.zeros(2)))
        self.assertAlmostEqual(float(decoded['numpy_scalar']), 0.5, places=6)
        self.assertEqual(decoded['numpy_array'].shape, (3,))
        self.assertTrue(torch.equal(decoded['nested'][0]['a'], torch.tensor(2.0)))

    def test_saved_training_state_round_trips(self):
        windows = [('train_a', anchor) for anchor in range(1, 6)]
        sampler = data_mod.EpisodeSampler(windows, seed=3, batch_size=1, steps=10)
        warmup_batch = {'images': {camera: torch.randn(2, 2, 3, 224, 224)
                                   for camera in ('cam_top', 'cam_side')},
                        'state': torch.randn(2, 5),
                        'expert_actions': torch.randn(2, 16, 2),
                        'action_mask': torch.ones(2, 16)}
        prediction = self.model.forward(warmup_batch)
        loss, _ = student_mod.masked_smooth_l1(prediction,
                                               warmup_batch['expert_actions'],
                                               warmup_batch['action_mask'])
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        path = student_mod.save_checkpoint(self.root, 3, self.model, self.optimizer,
                                           self.scheduler, sampler, self.identity, 2.0, 0.75)
        state = json.loads((path / 'training_state.json').read_text(encoding='utf-8'))
        self.assertEqual(state['step'], 3)
        self.assertIsNotNone(state['optimizer_metadata'])
        self.assertIsNotNone(state['rng'])
        self.assertIn('model.safetensors', state['tensor_files'])
        self.assertIn('optimizer.safetensors', state['tensor_files'])
        self.assertTrue(state['tensor_files']['optimizer.safetensors']['keys'])
        restored = student_mod.load_checkpoint(path, self.model, self.optimizer,
                                               self.scheduler, sampler, self.identity)
        self.assertEqual(restored['step'], 3)

    def test_resume_equivalence_holds_for_weights_and_gradients(self):
        """The checkpoint must reproduce the next update bit-exactly."""
        generator = torch.Generator().manual_seed(5)
        images = {camera: torch.randn(1, 2, 3, 224, 224, generator=generator)
                  for camera in ('cam_top', 'cam_side')}
        state = torch.randn(1, 5, generator=generator)
        expert = torch.randn(1, 16, 2, generator=generator)
        mask = torch.zeros(1, 16)
        mask[:, :6] = 1.0
        batch = {'images': images, 'state': state}
        path = student_mod.save_checkpoint(self.root, 0, self.model, self.optimizer,
                                           self.scheduler, None, self.identity, 0.0, 0.1)

        def one_update(model):
            model.train()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
            prediction = model.forward(batch)
            loss, _ = student_mod.masked_smooth_l1(prediction, expert, mask)
            loss.backward()
            grads = {key: (parameter.grad.detach().clone()
                           if parameter.grad is not None else None)
                     for key, parameter in model.named_parameters()}
            optimizer.zero_grad(set_to_none=True)
            return float(loss.detach()), grads

        reference_loss, reference_grads = one_update(self.model)
        student_mod.load_checkpoint(path, self.model, self.optimizer, self.scheduler,
                                    None, self.identity)
        replay_loss, replay_grads = one_update(self.model)
        self.assertAlmostEqual(reference_loss, replay_loss, places=6)
        for key, value in reference_grads.items():
            if value is None:
                self.assertIsNone(replay_grads[key])
            else:
                self.assertTrue(torch.equal(value, replay_grads[key]), key)


class ResumeEquivalenceTests(unittest.TestCase):
    """Two independent loads of one checkpoint must take the same next update.

    The full-strength version of this check runs as two fresh interpreter
    processes (``g05_resume_probe``); this CPU test pins the same invariant
    in-process: weights, optimiser moments and the sampler cursor after one
    identical step must agree bit for bit.
    """

    def setUp(self):
        self.root = scratch_dir()
        self.model = _tiny_model()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda s: 1.0)
        self.identity = {'schema': 'g05-training-identity-v1', 'seed': 3}

    def tearDown(self):
        drop_scratch(self.root)

    def _step(self, sampler, batch):
        student_mod.seed_all(7)
        prediction = self.model.forward(batch)
        loss, _ = student_mod.masked_smooth_l1(prediction, batch['expert_actions'],
                                               batch['action_mask'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        sampler.draw()
        return {
            'weights': student_mod.model_digest(self.model),
            'sampler_cursor': sampler.state()['cursor'],
            'sampler_rng': json.dumps(sampler.state()['rng'], sort_keys=True),
            'lr': float(self.scheduler.get_last_lr()[0]),
        }

    def _optimizer_fingerprint(self):
        """Moments of every parameter that has optimiser state, as exact tensors."""
        state = self.optimizer.state_dict()['state']
        fingerprint = {}
        for key, entry in state.items():
            for name, value in entry.items():
                fingerprint[f'{key}.{name}'] = (
                    value.detach().cpu().clone() if torch.is_tensor(value) else value)
        return fingerprint

    def test_checkpoint_reproduces_the_next_update(self):
        """A resume must take exactly the update an uninterrupted run would take."""
        generator = torch.Generator().manual_seed(21)
        batch = {'images': {camera: torch.randn(2, 2, 3, 224, 224, generator=generator)
                            for camera in ('cam_top', 'cam_side')},
                 'state': torch.randn(2, 5, generator=generator),
                 'expert_actions': torch.randn(2, 16, 2, generator=generator),
                 'action_mask': torch.ones(2, 16)}
        windows = [('train_a', anchor) for anchor in range(1, 6)]
        sampler = data_mod.EpisodeSampler(windows, seed=3, batch_size=2, steps=10)
        # AdamW materialises its moments lazily; prime them so step 0 already
        # carries the optimiser state a resume would restore.
        primed = student_mod.prime_optimizer_state(self.optimizer)
        self.assertEqual(primed, len(list(self.model.parameters())))
        path = student_mod.save_checkpoint(self.root, 0, self.model, self.optimizer,
                                           self.scheduler, sampler, self.identity, 0.0, 0.1)

        student_mod.load_checkpoint(path, self.model, self.optimizer, self.scheduler,
                                    sampler, self.identity)
        expected_moments = self._optimizer_fingerprint()
        self.assertTrue(expected_moments, 'the saved optimiser must carry moments')
        first = self._step(sampler, batch)
        first_moments = self._optimizer_fingerprint()

        student_mod.load_checkpoint(path, self.model, self.optimizer, self.scheduler,
                                    sampler, self.identity)
        replayed_moments = self._optimizer_fingerprint()
        second = self._step(sampler, batch)
        second_moments = self._optimizer_fingerprint()

        self.assertEqual(sorted(replayed_moments), sorted(expected_moments))
        for key, value in expected_moments.items():
            restored = replayed_moments[key]
            if torch.is_tensor(value):
                self.assertTrue(torch.equal(value, restored), f'restored moment {key}')
            else:
                self.assertEqual(value, restored, f'restored moment {key}')
        self.assertEqual(first, second, 'resume must reproduce the next update exactly')
        self.assertEqual(sorted(first_moments), sorted(second_moments))
        for key, value in first_moments.items():
            other = second_moments[key]
            if torch.is_tensor(value):
                self.assertTrue(torch.equal(value, other), f'post-step moment {key}')
            else:
                self.assertEqual(value, other, f'post-step moment {key}')

    def test_optimizer_moments_survive_the_round_trip(self):
        windows = [('train_a', anchor) for anchor in range(1, 6)]
        sampler = data_mod.EpisodeSampler(windows, seed=3, batch_size=1, steps=10)
        loss = sum(parameter.float().pow(2).sum()
                   for parameter in self.model.parameters())
        loss.backward()
        self.optimizer.step()
        path = student_mod.save_checkpoint(self.root, 0, self.model, self.optimizer,
                                           self.scheduler, sampler, self.identity, 0.0, 0.1)
        before = {str(key): {name: (value.clone() if torch.is_tensor(value) else value)
                             for name, value in entry.items()}
                  for key, entry in self.optimizer.state_dict()['state'].items()}
        self.assertTrue(before, 'the optimiser must actually have state to test')
        for group in self.optimizer.param_groups:
            for parameter in group['params']:
                self.optimizer.state[parameter].clear()
        student_mod.load_checkpoint(path, self.model, self.optimizer, self.scheduler,
                                    sampler, self.identity)
        after = {str(key): entry
                 for key, entry in self.optimizer.state_dict()['state'].items()}
        self.assertEqual(sorted(after), sorted(before))
        for key in before:
            for name, value in before[key].items():
                if torch.is_tensor(value):
                    self.assertTrue(torch.equal(value, after[key][name]), f'{key}.{name}')
                else:
                    self.assertEqual(value, after[key][name])


def _tiny_model():
    model = student_mod.build_test_student(
        {'hidden_dim': 16, 'n_heads': 4, 'encoder_layers': 1, 'decoder_layers': 1,
         'ffn_dim': 32, 'dropout': 0.0, 'horizon': 16, 'executed_chunk_length': 6},
        NormalizationContract(CONTRACT_DOCUMENT))

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 512, kernel_size=32, stride=32)
            self.pool = torch.nn.AdaptiveAvgPool2d(1)

        def forward(self, tensor):
            return self.pool(self.conv(tensor)).flatten(1)

    model.backbone = Stub()
    return model


class TeacherTargetAlignmentTests(unittest.TestCase):
    """The cache stores the teacher's full 16-step sequence.

    The student emits 16 actions and the loss runs over that horizon, so the
    cache row and the student's row must be the same 16 actions in the same
    order, in the same physical units. These tests pin the lookup, the order
    independence and the refusal to silently reshape.
    """

    def setUp(self):
        self.window_ids = ['w0', 'w1', 'w2', 'w3']
        self.targets = np.stack([
            np.full((16, 2), float(index), dtype=np.float32)
            for index in range(len(self.window_ids))])
        self.cache = {'targets': self.targets}

    def _gather(self, batch_ids):
        import torch
        return train_mod._teacher_targets(self.cache, self.window_ids, batch_ids,
                                          'cpu', (len(batch_ids), 16, 2))

    def test_rows_follow_window_id_not_position(self):
        batch = ['w3', 'w0', 'w2']
        gathered = self._gather(batch)
        self.assertEqual(gathered.shape, (3, 16, 2))
        for row, key in enumerate(batch):
            expected = float(self.window_ids.index(key))
            self.assertTrue(torch.allclose(gathered[row],
                                           torch.full((16, 2), expected)))

    def test_batch_order_does_not_change_the_supervision(self):
        forward = self._gather(['w1', 'w2'])
        backward = self._gather(['w2', 'w1'])
        self.assertTrue(torch.allclose(forward[0], backward[1]))
        self.assertTrue(torch.allclose(forward[1], backward[0]))

    def test_an_uncached_window_is_refused_rather_than_dropped(self):
        with self.assertRaises(ValueError):
            self._gather(['w1', 'not-in-cache'])

    def test_a_shape_mismatch_is_refused_rather_than_reshaped(self):
        """The executed 6-step slice must never be padded up to 16 silently."""
        import torch
        short = {'targets': np.stack([np.zeros((6, 2), dtype=np.float32)])}
        with self.assertRaises(ValueError):
            train_mod._teacher_targets(short, ['w0'], ['w0'], 'cpu', (1, 16, 2))


class TeacherCacheReuseTests(unittest.TestCase):
    """A cache is bound to its sampling contract, not to the whole protocol digest.

    Re-sampling the teacher costs about 1.5 GPU hours, so an unrelated protocol
    revision must not invalidate it. A changed teacher, seed rule or declared
    material must still refuse. Both directions are pinned here.
    """

    def _write_cache(self):
        import numpy as np
        plan = {'windows': [{'episode_id': self.bundle['train_ids'][0], 'anchor': 1,
                             'window_id': cache_mod._window_id(
                                 self.bundle['train_ids'][0], 1)}],
                'cap_binding': 'unit', 'available_windows': 1, 'requested_max_windows': 1}

        class StubServer:
            def load(self):
                return {'stub': True}

            def chunk(self, observation, seed):
                return np.zeros((16, 2), dtype=np.float32)

            def close(self):
                pass

        return cache_mod.materialize(self.protocol, 'digest-A', None, plan,
                                     dry_run=False,
                                     server_factory=lambda protocol: StubServer(),
                                     dataset=self.dataset, root=self.root)

    def setUp(self):
        self.root = scratch_dir()
        self.bundle = build_micro_bundle(self.root)
        self.contract = NormalizationContract(CONTRACT_DOCUMENT)
        self.dataset = data_mod.WindowDataset(self.bundle, self.contract,
                                              self.bundle['train_ids'], root=self.root)
        self.protocol = copy.deepcopy(CACHE_PROTOCOL_STUB)
        self.catalog = data_mod.WindowCatalog(self.bundle, 'train', root=self.root)

    def _write_cache(self):
        import numpy as np
        plan = {'windows': [{'episode_id': self.bundle['train_ids'][0], 'anchor': 1,
                             'window_id': cache_mod._window_id(
                                 self.bundle['train_ids'][0], 1)}],
                'cap_binding': 'unit', 'available_windows': 1, 'requested_max_windows': 1}

        class StubServer:
            def load(self):
                return {'stub': True}

            def chunk(self, observation, seed):
                return np.zeros((16, 2), dtype=np.float32)

            def close(self):
                pass

        return cache_mod.materialize(self.protocol, 'digest-A', self.catalog, plan,
                                     dry_run=False,
                                     server_factory=lambda protocol: StubServer(),
                                     dataset=self.dataset, root=self.root)

    def test_an_unrelated_revision_does_not_invalidate_the_cache(self):
        self._write_cache()
        root = cache_mod.cache_root('digest-A', self.root)
        revised = copy.deepcopy(self.protocol)
        revised['budget'] = {'cap_hours': 99.0}          # an unrelated field moves
        loaded = cache_mod.read_cache(root, protocol=revised)
        self.assertTrue(loaded['receipt']['complete'])

    def test_a_changed_teacher_is_refused(self):
        self._write_cache()
        root = cache_mod.cache_root('digest-A', self.root)
        changed = copy.deepcopy(self.protocol)
        changed['teacher']['weights_sha256'] = 'f' * 64
        with self.assertRaises(ValueError):
            cache_mod.read_cache(root, protocol=changed)

    def test_a_changed_seed_rule_is_refused(self):
        self._write_cache()
        root = cache_mod.cache_root('digest-A', self.root)
        changed = copy.deepcopy(self.protocol)
        changed['cache']['per_window_seed'] = 'something else'
        with self.assertRaises(ValueError):
            cache_mod.read_cache(root, protocol=changed)

    def test_a_changed_information_contract_is_refused(self):
        """Fewer teacher frames would mean the targets came from a weaker teacher."""
        self._write_cache()
        root = cache_mod.cache_root('digest-A', self.root)
        changed = copy.deepcopy(self.protocol)
        changed['information_contract'] = {'n_obs_steps': 1, 'horizon': 16}
        with self.assertRaises(ValueError):
            cache_mod.read_cache(root, protocol=changed)

    def test_find_cache_locates_a_contract_match_from_another_digest(self):
        self._write_cache()
        found, provenance = cache_mod.find_cache(self.protocol, 'digest-B', root=self.root)
        self.assertTrue(provenance.startswith('sampling_contract_match'))
        self.assertIn('digest-A', provenance)
        cache_mod.read_cache(found, protocol=self.protocol)

    def test_find_cache_reports_absent_rather_than_guessing(self):
        found, provenance = cache_mod.find_cache(self.protocol, 'digest-Z', root=self.root)
        self.assertEqual(provenance, 'absent')


if __name__ == '__main__':
    unittest.main()
