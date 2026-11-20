"""L1-M01 acceptance: window-anchored EE-relative conversion, chunk anchoring, scale sharing.

Everything runs on CPU against a synthetic student-data-v1 fixture plus the real
robot XML; no policy forward, no environment step, no confirmation partition.
"""
import sys
import unittest
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from research.generalization import ee_reference_rc0 as ref

XML = Path("C:/Users/28389/Desktop/lerobot/so101-workspace/reference/pushT-so100/"
           "chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/human_env.xml")


def make_fixture(root):
    """A minimal student-data-v1 bundle: two train + one validation episode."""
    core = ref._spatial_core()
    rng = np.random.default_rng(3)
    catalog = {}
    for i, (episode_id, split) in enumerate([("ep_train_a", "train"), ("ep_train_b", "train"),
                                             ("ep_valid", "validation")]):
        frames = 20 + i * 5
        joint = np.stack([rng.uniform(-2., 2., size=5) for _ in range(frames)]).astype(np.float32)
        cache = root / "src_cache" / episode_id
        cache.mkdir(parents=True)
        hashes = {}
        arrays = {"cam_top.npy": rng.integers(0, 255, size=(frames, 4, 4, 3), dtype=np.uint8),
                  "cam_side.npy": rng.integers(0, 255, size=(frames, 4, 4, 3), dtype=np.uint8),
                  "joint_state.npy": joint,
                  "action_xy.npy": np.stack([rng.uniform(.1, .4, size=2)
                                             for _ in range(frames)]).astype(np.float32)}
        for name, array in arrays.items():
            np.save(cache / name, array, allow_pickle=False)
            hashes[name] = core.file_hash(cache / name)
        core.write_json(cache / "cache.json",
                        {"source": f"fixture-{i}", "frames": frames, "files": hashes})
        catalog[episode_id] = {"id": episode_id, "cell": "home", "split": split,
                               "seed": 9000 + i, "frames": frames, "cache": str(cache),
                               "cache_hash": core.file_hash(cache / "cache.json"),
                               "source_sha256": f"fixture-{i}"}
    ids = sorted(k for k, v in catalog.items() if v["split"] == "train")
    valid = sorted(k for k, v in catalog.items() if v["split"] == "validation")
    source_stats = {"action": {"mean": [.25, 0.], "std": [.05, .06],
                               "min": [.1, -.13], "max": [.37, .12]},
                    "observation.state": {"mean": [0.] * 5, "std": [1.] * 5,
                                          "min": [-2.] * 5, "max": [2.] * 5}}
    bundle = {"schema": "student-data-v1", "dataset": "fixture-dataset",
              "dataset_hash": "fixture-hash", "train_ids": ids, "validation_ids": valid,
              "catalog": catalog, "stats": source_stats, "calibration": "fixture"}
    out = root / "bundle_src.json"
    core.write_json(out, bundle)
    return out


class FkDependentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fk = ref.EeFK(XML)
        cls.base = ROOT / ".runtime" / "rc0_m01_fixture"
        import shutil

        if cls.base.exists():
            shutil.rmtree(cls.base)
        cls.base.mkdir(parents=True)
        cls.src_bundle = make_fixture(cls.base)
        cls.rel_bundle = ref.build_ee_relative_bundle(cls.src_bundle, cls.base / "bundle_rel.json",
                                                      cls.fk)

    @classmethod
    def tearDownClass(cls):
        import shutil

        shutil.rmtree(cls.base, ignore_errors=True)

    def test_01_bundle_twin_reuses_caches_and_shares_scale(self):
        core = ref._spatial_core()
        src = core.read_json(self.src_bundle)
        rel = core.read_json(self.rel_bundle)
        self.assertEqual(src["train_ids"], rel["train_ids"])
        self.assertEqual(src["validation_ids"], rel["validation_ids"])
        self.assertEqual(src["dataset_hash"], rel["dataset_hash"])
        self.assertEqual(src["schema"], rel["schema"])
        self.assertEqual(src["catalog"], rel["catalog"])
        self.assertEqual(rel["stats"]["action"]["std"], src["stats"]["action"]["std"])
        self.assertEqual(rel["stats"]["observation.state"], src["stats"]["observation.state"])
        self.assertNotEqual(rel["stats"]["action"]["mean"], src["stats"]["action"]["mean"])
        with self.assertRaises(FileExistsError):
            ref.build_ee_relative_bundle(self.src_bundle, self.rel_bundle, self.fk)

    def test_02_window_targets_match_the_registered_semantics(self):
        """delta[t,h] = action[min(t+h, n-1)] - anchor_t, including padded tail rows."""
        core = ref._spatial_core()
        src = core.read_json(self.src_bundle)
        for episode_id in src["train_ids"]:
            row = src["catalog"][episode_id]
            cache = Path(row["cache"])
            state = np.asarray(np.load(cache / "joint_state.npy"), dtype=np.float64)
            action = np.asarray(np.load(cache / "action_xy.npy"), dtype=np.float64)
            computed = ref.window_relative_deltas(state, action, self.fk)
            anchor = self.fk.ee_xy(state)
            for t in range(row["frames"]):
                for h in range(ref.CHUNK_SIZE):
                    s = min(t + h, row["frames"] - 1)
                    expected = action[s] - anchor[t]
                    self.assertTrue(np.allclose(computed[t, h], expected, atol=1e-12),
                                    f"{episode_id} ({t},{h})")

    def test_03_end_to_end_through_cacheddataset_and_pre(self):
        """CachedDataset (original bundle) -> EeRelativePre -> decode == original actions."""
        import torch

        from spatial.student_data import CachedDataset

        src = ref._spatial_core().read_json(self.src_bundle)
        dataset = CachedDataset(str(self.src_bundle), src["train_ids"])
        seen = []

        def inner(batch):
            seen.append(1)
            return batch

        pre = ref.EeRelativePre(inner, self.fk)
        indices = [(0, 3), (1, 7)]
        raw = dataset.batch(indices, "cpu")
        converted = pre(raw)
        self.assertEqual(len(seen), 1)                      # inner pre exactly once
        for row, (ep, t) in enumerate(indices):
            frames = dataset.rows[ep]["frames"]
            anchor = self.fk.ee_xy(raw["observation.state"][row].numpy().astype(np.float64))
            original = raw["action"][row].numpy().astype(np.float64)
            delta = converted["action"][row].numpy().astype(np.float64)
            expected_delta = original - anchor
            self.assertTrue(np.allclose(delta, expected_delta, atol=1e-12))
            decoded = ref.absolute_from_relative(anchor, delta)
            self.assertTrue(np.allclose(decoded, original, atol=ref.ROUND_TRIP_TOLERANCE_M))
            # padded tail rows keep repeating the last command of the episode
            last = min(t + ref.CHUNK_SIZE - 1, frames - 1)
            self.assertTrue(np.allclose(decoded[-1], original[last - t], atol=1e-6))
            self.assertTrue(np.array_equal(converted["action_is_pad"][row].numpy(),
                                           raw["action_is_pad"][row].numpy()))
            self.assertTrue(torch.equal(converted["observation.state"][row],
                                        raw["observation.state"][row]))

    def test_04_update_drill_trains_on_delta_targets_with_untouched_rng(self):
        """One frozen-contract update over the real fixture: forward sees deltas; RNG stable."""
        import torch

        from research.generalization import student_contract_v3 as contract
        from spatial.student_data import CachedDataset, SampleStream

        src = ref._spatial_core().read_json(self.src_bundle)

        class DrillPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(2, 2)
                self.seen = []

            def forward(self, batch):
                self.seen.append({k: v.clone() for k, v in batch.items()})
                loss = (self.proj(batch["action"]) - batch["action"]).abs().mean()
                return loss, {}

            def predict_action_chunk(self, batch):
                return self.proj(batch["action"])

        policy = DrillPolicy()
        recipe = {"microbatch": 2, "accumulate": 1, "clip": 1e6, "updates": 2, "warmup": 1,
                  "seed": 123, "lr": 1e-4, "weight_decay": 0.0, "checkpoint_every": 100,
                  "hours": 1e9}
        dataset = CachedDataset(str(self.src_bundle), src["train_ids"])
        stream = SampleStream([r["frames"] for r in dataset.rows], 123 + 10000)
        calls = []

        def inner(batch):
            calls.append(1)
            return batch

        pre = ref.EeRelativePre(inner, self.fk)
        optimizer = torch.optim.SGD(policy.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
        rng_before = np.random.get_state()[1][:3].copy()
        row = contract.update(policy, pre, optimizer, scheduler, dataset, stream, recipe,
                              augmentation=None, device="cpu")
        rng_after = np.random.get_state()[1][:3].copy()
        self.assertTrue(np.array_equal(rng_before, rng_after))
        self.assertEqual(len(calls), recipe["accumulate"])   # pre exactly once per micro-batch
        self.assertTrue(np.isfinite(row["loss"]))
        batch = policy.seen[-1]
        # replay the seeded stream to recover which (episode, frame) pairs were drawn
        replay = SampleStream([r["frames"] for r in dataset.rows], 123 + 10000)
        (ep, t), _ = replay.draw(recipe["microbatch"])
        anchor = self.fk.ee_xy(batch["observation.state"][0].numpy().astype(np.float64))
        frames = dataset.rows[ep]["frames"]
        original = np.load(Path(src["catalog"][src["train_ids"][ep]]["cache"])
                           / "action_xy.npy", mmap_mode="r")
        for h in range(ref.CHUNK_SIZE):
            s = min(t + h, frames - 1)
            expected = np.asarray(original[s], dtype=np.float64) - anchor
            self.assertTrue(np.allclose(batch["action"][0, h].numpy().astype(np.float64),
                                        expected, atol=1e-6))

    def test_05_stats_schema_and_shared_scale(self):
        core = ref._spatial_core()
        src = core.read_json(self.src_bundle)
        rel = core.read_json(self.rel_bundle)
        physical_weight = 1.0 / np.asarray(rel["stats"]["action"]["std"])
        self.assertTrue(np.array_equal(physical_weight,
                                       1.0 / np.asarray(src["stats"]["action"]["std"])))
        for key in ("mean", "std", "min", "max"):
            self.assertEqual(len(rel["stats"]["action"][key]), 2)
        error = np.array([3e-3, -2e-3])
        self.assertTrue(np.array_equal(np.abs(error) / np.asarray(rel["stats"]["action"]["std"]),
                                       np.abs(error) / np.asarray(src["stats"]["action"]["std"])))


class FakeQueuedActPolicy:
    """Stands in for a loaded ACT policy with the non-ensembler action queue."""

    def __init__(self, chunk_rows, chunk_size=3):
        self.chunk_rows = chunk_rows
        self.chunk_size = chunk_size
        self._action_queue = deque([], maxlen=chunk_size)
        self.forwards = 0
        self.resets = 0

    def reset(self):
        self.resets += 1
        self._action_queue.clear()

    def select_action(self, tensor):
        if not self._action_queue:
            self.forwards += 1
            self._action_queue.extend(self.chunk_rows[:self.chunk_size])
        return np.asarray(self._action_queue.popleft()).reshape(1, -1)


class BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fk = ref.EeFK(XML)

    def _wrapper(self, chunk_rows, stats):
        policy = FakeQueuedActPolicy(chunk_rows)
        posts = []

        def post(tensor):
            posts.append(1)
            return tensor

        wrapper = ref.EeRelativeActPolicy(policy, post, stats, self.fk)
        return wrapper, policy, posts

    def _stats(self):
        return {"observation.state": {"mean": [0.] * 5, "std": [1.] * 5}}

    def _tensor(self, joint_state):
        import torch

        return {"observation.state": torch.tensor(np.asarray(joint_state, dtype=np.float32))}

    def test_wrapper_refuses_ensemble_path(self):
        class Ensemble:
            pass
        with self.assertRaises(ValueError):
            ref.EeRelativeActPolicy(Ensemble(), lambda t: t, self._stats(), self.fk)

    def test_one_anchor_per_chunk_and_reset_clears_it(self):
        state = np.array([.05, -2.3, 2.7, 1.2, -.05])
        anchor = self.fk.ee_xy(state)
        delta = np.array([.01, -.005])
        rows = [delta] * 3
        wrapper, policy, posts = self._wrapper(rows, self._stats())
        tensor = self._tensor(state)
        seen = []
        for _ in range(5):
            out = wrapper.select_action(tensor)
            seen.append(out.numpy().astype(np.float64)[0])
        expected = anchor + delta
        for value in seen:
            self.assertTrue(np.allclose(value, expected, atol=1e-6))
        self.assertEqual(policy.forwards, 2)      # chunks at call 1 and call 4
        self.assertEqual(len(posts), 5)           # post applied exactly once per step
        wrapper.reset()
        self.assertEqual(policy.resets, 1)
        with self.assertRaises(ValueError):
            wrapper.binding.decode(delta)

    def test_anchor_tracks_the_generating_frame_not_the_popping_frame(self):
        first = np.array([.05, -2.3, 2.7, 1.2, -.05])
        later = np.array([.10, -2.1, 2.5, 1.0, -.02])
        rows = [np.array([.01, .0])] * 3
        wrapper, _, _ = self._wrapper(rows, self._stats())
        wrapper.select_action(self._tensor(first))    # generates the chunk
        wrapper.select_action(self._tensor(later))    # pops; anchor must stay first's
        expected = self.fk.ee_xy(first) + rows[0]
        out = wrapper.select_action(self._tensor(later)).numpy().astype(np.float64)[0]
        self.assertTrue(np.allclose(out, expected, atol=1e-6))

    def test_state_recovery_inverts_the_served_normalization(self):
        rng = np.random.default_rng(5)
        raw = rng.uniform(-2, 2, size=5)
        stats = {"observation.state": {"mean": rng.uniform(-1, 1, size=5).tolist(),
                                       "std": rng.uniform(.5, 2., size=5).tolist()}}
        wrapper, _, _ = self._wrapper([np.zeros(2)], stats)
        import torch

        normalized = (raw - np.asarray(stats["observation.state"]["mean"])) \
            / np.asarray(stats["observation.state"]["std"])
        recovered = wrapper._raw_joint_state(
            {"observation.state": torch.tensor(normalized, dtype=torch.float32)})
        self.assertTrue(np.allclose(recovered, raw, atol=1e-5))

    def test_binding_consumes_no_rng(self):
        state = np.zeros(5)
        before = np.random.get_state()[1][:3].copy()
        binding = ref.EeRelativeActBinding()
        binding.observe_new_chunk(state, self.fk)
        binding.decode(np.zeros(2))
        after = np.random.get_state()[1][:3].copy()
        self.assertTrue(np.array_equal(before, after))

    def test_pre_rejects_malformed_action_windows(self):
        import torch

        pre = ref.EeRelativePre(lambda b: b, self.fk)
        with self.assertRaises(ValueError):
            pre({"observation.state": torch.zeros(2, 5), "action": torch.zeros(2, 2)})


if __name__ == "__main__":
    unittest.main()
