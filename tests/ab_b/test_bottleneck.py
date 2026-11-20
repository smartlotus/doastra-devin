"""CPU synthetic structure tests; these do not qualify original GPU parity."""
import copy
import io
from pathlib import Path
import tempfile
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from research.ab_b.bottleneck_model import BottleneckModel, make_head
from research.ab_b.bottleneck_training import train_endpoint, restore_trainable


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.resize = None
        self.do_crop = False
        self.backbone = nn.Conv2d(3, 512, 1)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(512, 64))
        self.out = nn.Linear(64, 64)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.out(self.pool(self.backbone(x))))


def reference():
    return SimpleNamespace(model=SimpleNamespace(config=object(), rgb_encoder=TinyEncoder()),
                           pre=None, features={}, minimum=np.array([.1, -.2], np.float32),
                           span=np.array([.2, .4], np.float32), device="cpu")


class TestBottleneck(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.ref = reference()
        self.images = torch.randn(2, 2, 2, 3, 3, 3)
        self.states = torch.randn(2, 2, 5)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def test_zero_adapter_condition_order_head_and_parameter_counts(self):
        base = BottleneckModel(self.ref, "FTE256", 42)
        visual = BottleneckModel(self.ref, "FTE256-V", 42)
        cached = visual.backbone_features(self.images)
        expected = self.ref.model.rgb_encoder(self.images.flatten(0, 2)).reshape(2, 2, 128)
        expected = torch.cat((self.states, expected), -1).flatten(1)
        self.assertTrue(torch.equal(expected, visual.condition_from_backbone(cached, self.states)))
        self.assertTrue(torch.equal(base(cached, self.states), visual(cached, self.states)))
        self.assertEqual(sum(p.numel() for p in base.parameters() if p.requires_grad), 138252)
        self.assertEqual(sum(p.numel() for p in visual.parameters() if p.requires_grad), 256012)
        self.assertEqual(sum(p.numel() for p in make_head(384, 42).parameters()), 256524)

    def test_gradients_frozen_state_and_exact_reload(self):
        model = BottleneckModel(self.ref, "FTE256-V", 42)
        model.train()
        self.assertFalse(model.frozen_encoder.training)
        original = copy.deepcopy(model.frozen_encoder.state_dict())
        features = model.backbone_features(self.images)
        optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=.01)
        model(features, self.states).square().mean().backward()
        adapter = model.rgb_encoder.adapter
        self.assertGreater(adapter.up.weight.grad.abs().sum().item(), 0)
        self.assertEqual(adapter.down.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.frozen_encoder.parameters()))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        model(features, self.states).square().mean().backward()
        self.assertGreater(adapter.down.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(torch.equal(value, model.frozen_encoder.state_dict()[key]) for key, value in original.items()))
        payload = io.BytesIO()
        torch.save(model.state_dict(), payload)
        payload.seek(0)
        loaded = BottleneckModel(self.ref, "FTE256-V", 999)
        loaded.load_state_dict(torch.load(payload, weights_only=True), strict=True)
        self.assertTrue(torch.equal(model(features, self.states), loaded(features, self.states)))

    def test_rng_isolation_and_shapes(self):
        state = torch.get_rng_state().clone()
        model = BottleneckModel(self.ref, "FTE384", 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(model(model.backbone_features(self.images), self.states).shape, (2, 6, 2))
        with self.assertRaises(ValueError):
            model.backbone_features(self.images[:, :, :1])
        with self.assertRaises(ValueError):
            model.condition_from_backbone(model.backbone_features(self.images), self.states[:, :1])

    def test_chunk_uses_original_conditioning_and_physical_normalization(self):
        model = BottleneckModel(self.ref, "FTE256-V", 42)
        cond = model.condition_from_backbone(model.backbone_features(self.images[:1]), self.states[:1])
        with torch.no_grad():
            expected = ((model.head(cond).reshape(6, 2) + 1) / 2 * model.span + model.minimum).numpy()
        frames = [object(), object()]
        with patch("research.ab_b.bottleneck_model._conditioning", return_value=cond) as original:
            actual = model.chunk(frames)
        self.assertTrue(np.array_equal(actual, expected))
        self.assertEqual(actual.dtype, np.float32)
        self.assertIs(original.call_args.args[0].rgb_encoder, model.rgb_encoder)
        self.assertIs(original.call_args.args[3], frames)


class TrainingFixture(nn.Module):
    def __init__(self, stop=None):
        super().__init__()
        self.head = make_head(256, 23)
        self.frozen = nn.Parameter(torch.ones(1), requires_grad=False)
        self.register_buffer("minimum", torch.tensor([.1, -.2]))
        self.register_buffer("span", torch.tensor([.2, .4]))
        self.calls = 0
        self.stop = stop

    def forward_cached(self, features, states):
        self.calls += 1
        if self.calls == 3 and self.stop is not None:
            self.stop.touch()
        values = torch.cat((states.flatten(1), features.flatten(1)[:, :256]), 1)
        return self.head(values).reshape(-1, 6, 2)


class TestResumableTraining(unittest.TestCase):
    def test_exact_fixed_budget_resume(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                generator = torch.Generator().manual_seed(12)
                data = dict(features=torch.randn(19, 2, 2, 512, 1, 1, generator=generator),
                            states=torch.randn(19, 2, 5, generator=generator),
                            labels=torch.randn(19, 6, 2, generator=generator))
                identity = dict(contract_id="fixture", input_sha256="fixture-data", arm="FTE256", seed=21)
                continuous = TrainingFixture()
                first = train_endpoint(continuous, data, list(range(19)), folder / "full", identity,
                                       total_updates=6, checkpoint_every=2)
                stop = folder / "STOP"
                interrupted = TrainingFixture(stop)
                middle = train_endpoint(interrupted, data, list(range(19)), folder / "split", identity,
                                        total_updates=6, checkpoint_every=2, stop_path=stop)
                self.assertEqual((middle["status"], middle["step"], middle["presentations"]), ("PAUSED", 3, 48))
                stop.unlink()
                resumed = TrainingFixture()
                final = train_endpoint(resumed, data, list(range(19)), folder / "split", identity,
                                       total_updates=6, checkpoint_every=2, resume_path=middle["checkpoint_path"])
                self.assertEqual((final["status"], final["step"], final["presentations"]), ("COMPLETE", 6, 96))
                self.assertTrue(all(torch.equal(a, resumed.state_dict()[key]) for key, a in continuous.state_dict().items()))
                a = torch.load(first["checkpoint_path"], weights_only=False)
                b = torch.load(final["checkpoint_path"], weights_only=False)
                self.assertEqual(a["sampler_cursor"], b["sampler_cursor"])
                self.assertTrue(np.array_equal(a["sampler_permutation"], b["sampler_permutation"]))
                self.assertEqual(a["numpy_rng"], b["numpy_rng"])
                for index, state in a["optimizer"]["state"].items():
                    for key, value in state.items():
                        self.assertTrue(torch.equal(value, b["optimizer"]["state"][index][key]))
                self.assertEqual(a["loss"], b["loss"])
                self.assertTrue((folder / "split/PREVIOUS.json").is_file())
                deployed = TrainingFixture()
                restore_trainable(deployed, b)
                self.assertTrue(all(torch.equal(p, dict(deployed.named_parameters())[name])
                                    for name, p in resumed.named_parameters()))
                with self.assertRaises(ValueError):
                    train_endpoint(TrainingFixture(), data, list(range(19)), folder / "split", identity,
                                   total_updates=7, resume_path=final["checkpoint_path"])
                with self.assertRaises(ValueError):
                    train_endpoint(TrainingFixture(), data, list(range(19)), folder / "split",
                                   dict(identity, input_sha256="different"), total_updates=6,
                                   resume_path=final["checkpoint_path"])
        finally:
            torch.set_num_threads(old_threads)


class TestFormalOrchestration(unittest.TestCase):
    def test_formal_cache_residency_shape_bytes_and_no_training(self):
        from research.ab_b.bottleneck_cloud import resident_formal_cache
        import time
        data = dict(features=torch.zeros(1168, 2, 2, 512, 1, 1),
                    states=torch.zeros(1168, 2, 5), labels=torch.zeros(1168, 6, 2))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            resident = resident_formal_cache(data, "cpu", output, time.monotonic()+60)
            receipt = json.loads((output / "FORMAL_CACHE_RESIDENCY.json").read_bytes())
            self.assertEqual(receipt["total_bytes"], sum(value.numel()*4 for value in data.values()))
            self.assertEqual(receipt["tensor_shapes"]["features"], [1168, 2, 2, 512, 1, 1])
            self.assertEqual(receipt["optimizer_updates"], 0)
            for key in data:
                self.assertTrue(resident[key].is_contiguous())
                self.assertTrue(torch.equal(resident[key], data[key]))
            with self.assertRaises(ValueError):
                resident_formal_cache(dict(data, states=data["states"][:2]), "cpu", output, time.monotonic()+60)
            (output / "STOP.json").write_text("{}", encoding="utf8")
            with self.assertRaises(RuntimeError):
                resident_formal_cache(data, "cpu", output, time.monotonic()+60)

    def test_offline_fit_full_partitions_statistics_without_updates(self):
        from research.ab_b.bottleneck_cloud import offline_fit

        class ConstantModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(0.))
                self.register_buffer("minimum", torch.zeros(2))
                self.register_buffer("span", torch.full((2,), 2.))
            def forward_cached(self, features, states):
                return self.weight.expand(len(features), 6, 2)

        model = ConstantModel().train()
        data = dict(features=torch.zeros(1168, 1), states=torch.zeros(1168, 1),
                    labels=torch.full((1168, 6, 2), .2))
        calls = []
        result = offline_fit(model, data, list(range(945)), lambda: calls.append(1))
        self.assertEqual(len(calls), 60+14)
        self.assertTrue(model.training)
        self.assertIsNone(model.weight.grad)
        self.assertEqual(model.weight.item(), 0.)
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertEqual(result["native_policy_queries"], 0)
        for name, count in (("train", 945), ("validation", 223)):
            row = result["partitions"][name]
            self.assertEqual(row["windows"], count)
            self.assertEqual(row["scalar_xy_elements"], count*12)
            self.assertAlmostEqual(row["normalized_smooth_l1_mean"], .79, places=6)
            self.assertAlmostEqual(row["physical_xy_mae_mm"], 800., places=3)
            expected = __import__("hashlib").sha256(np.zeros((count, 6, 2), np.float32).tobytes()).hexdigest()
            self.assertEqual(row["normalized_predictions_sha256"], expected)
        with self.assertRaisesRegex(RuntimeError, "fixture STOP"):
            offline_fit(model, data, list(range(945)), lambda: (_ for _ in ()).throw(RuntimeError("fixture STOP")))
        self.assertTrue(model.training)
        with self.assertRaises(ValueError):
            offline_fit(model, data, list(range(944)), lambda: None)

    def test_outer_cloud_failure_preserves_partial_qualification_ledger(self):
        module_dir = Path(__file__).resolve().parents[2] / "research/ab_b"
        sys.path.insert(0, str(module_dir))
        try:
            loader = importlib.util.spec_from_file_location("bottleneck_contract_fixture", module_dir / "bottleneck_contract.py")
            contract = importlib.util.module_from_spec(loader)
            loader.loader.exec_module(contract)
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as tmp:
            working = Path(tmp)
            evidence = working / "BOTTLENECK_EVIDENCE"

            def setup(spec, scratch):
                evidence.mkdir()
                (evidence / "LEDGER.json").write_text(json.dumps(dict(
                    counts=dict(optimizer_updates=12, controls=7, fte_queries=43,
                                physics_steps=350, teacher_queries=0, teacher_nfe=0),
                    pending="FTE384 engineering control 2")), encoding="utf8")
                return Path(sys.executable), {}, scratch / "scene", scratch / "teacher.json", None

            native = SimpleNamespace(exact_file=lambda *args: working / "heads/manifest.json")
            runtime = SimpleNamespace(setup=setup)
            signals = SimpleNamespace(SIGALRM=14, signal=lambda *args: None, alarm=lambda *args: None)
            limits = dict(controls=36, optimizer_updates=12, teacher_queries=0, teacher_nfe=0)
            spec = dict(contract_id="fixture", shards=[dict(active_seconds=900, archive_cap_bytes=1024**2, limits=limits)],
                        latest_compute_start_utc=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat(),
                        so100_files={}, heads_manifest_sha256="fixture")
            actual_path = Path
            with patch.dict(sys.modules, {"a02_cloud_native": native, "a02_cloud_runtime": runtime, "signal": signals}), \
                    patch.object(contract, "Path", side_effect=lambda value: working if str(value) == "/kaggle/working" else actual_path(value)), \
                    patch.object(contract, "source_root", working, create=True), \
                    patch.object(contract.subprocess, "run", side_effect=RuntimeError("fixture worker failed")):
                contract.cloud_job(spec)
            result = json.loads((working / "AB_B_B02A_RESULT.json").read_bytes())
            self.assertEqual(result["counts"]["optimizer_updates"], 12)
            self.assertEqual(result["counts"]["controls"], 7)
            self.assertEqual(result["pending"], "FTE384 engineering control 2")
            self.assertEqual(result["failure"], dict(type="RuntimeError"))
            self.assertEqual(result["cost_upper_bounds"], limits)
            self.assertIn("LEDGER.json", {item["path"] for item in result["archive"]["members"]})
            self.assertTrue((working / "AB_B_B02A_NATIVE.tar").is_file())

    def test_qualification_real_training_ledger_and_empty_native_refusal(self):
        from research.ab_b.bottleneck_cloud import qualify, native_qualified
        from research.ab_b.b02a_worker import ScreenLedger
        import time
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            ref = reference()
            base = BottleneckModel(ref, "FTE256", 7)
            data = dict(features=torch.randn(32, 2, 2, 512, 2, 2),
                        states=torch.randn(32, 2, 5), labels=torch.randn(32, 6, 2))
            with torch.no_grad():
                cond = base.condition_from_backbone(data["features"][:1], data["states"][:1])
            with tempfile.TemporaryDirectory() as tmp, \
                    patch("torch.cuda.synchronize"), \
                    patch("research.ab_b.native_policy._conditioning", return_value=cond), \
                    patch("research.ab_b.bottleneck_model._conditioning", return_value=cond):
                output = Path(tmp)
                spec = dict(contract_id="mock", engineering_seed=7, input_manifest_sha256="mock",
                            min_free_bytes=0, shards=[dict(limits=dict(controls=36, physics_steps=1800,
                            teacher_queries=0, teacher_nfe=0, fte_queries=64, resets=3, optimizer_updates=12))])
                ledger = ScreenLedger(output, 1, spec, time.monotonic()+60)
                result = qualify(ref, data, list(range(32)), [None, None], spec, output, time.monotonic()+60, ledger)
                self.assertEqual(result["status"], "BOTTLENECK_MODEL_ONLY_PASS")
                self.assertEqual(ledger.counts["fte_queries"], 41)
                self.assertEqual(ledger.counts["optimizer_updates"], 12)
                self.assertIsNone(ledger.pending)
                rows = [dict(arm=arm, controls=0, status="ACTION_OUT_OF_ENVELOPE")
                        for arm in ("FTE256", "FTE384", "FTE256-V")]
                self.assertFalse(native_qualified(dict(rows=rows), 6))
                for row in rows:
                    row.update(controls=6, status="SUCCESS")
                self.assertTrue(native_qualified(dict(rows=rows), 6))
        finally:
            torch.set_num_threads(old_threads)

    def test_fixed_order_physical_pairing_unique_compressed_traces(self):
        from research.ab_b.bottleneck_cloud import formal
        import time
        calls = []

        class Environment:
            def __init__(self, *args, **kwargs):
                self.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002))
            def close(self):
                pass

        class Model:
            def __init__(self, reference, arm, seed):
                self.arm, self.seed = arm, seed
            def forward_cached(self, *args):
                return None
            def eval(self):
                return self

        def training(model, data, train, destination, identity, **options):
            self.assertEqual(options["total_updates"], 1000)
            self.assertEqual(options["checkpoint_every"], 1000)
            calls.append((model.arm, model.seed))
            destination.mkdir(parents=True)
            checkpoint = destination / "mock.pt"
            checkpoint.write_bytes(b"mock-checkpoint")
            model.forward_cached(None, None)
            return dict(status="COMPLETE", step=1000, presentations=16000, loss=.1,
                        checkpoint_path=str(checkpoint))

        def episode(env, mj, predicate, ledger, root, arm, model, teacher, paired):
            physical = str(root["reset_seed"])
            self.assertIn(paired, (None, physical))
            if ledger.spec.get("active_shard") == 2:
                self.assertEqual(paired, physical)
            self.assertIsNone(teacher)
            ledger.reserve(root["id"], controls=1, physics_steps=50, fte_queries=1, resets=1)
            ledger.finish()
            trace = ledger.output / f"{root['id']}_fte6_TRACE.jsonl"
            trace.write_text('{"mock":true}\n', encoding="utf8")
            return dict(root_id=root["id"], arm=arm, status="TIMEOUT", physical_root_sha256=physical,
                        controls=1, queries=1, trace_bytes=trace.stat().st_size, trace_sha256="mock"), None

        env_module = types.ModuleType("env_gym_ee")
        env_module.PushT = Environment
        helper = types.ModuleType("helper")
        helper.check_xy_pose_match = lambda *args, **kwargs: None
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", {
                "mujoco": types.ModuleType("mujoco"), "env_gym_ee": env_module, "helper": helper}), \
                patch("research.ab_b.bottleneck_model.BottleneckModel", Model), \
                patch("research.ab_b.bottleneck_training.train_endpoint", training), \
                patch("research.ab_b.bottleneck_cloud.offline_fit", return_value={"fixture": True}) as fitting, \
                patch("research.ab_b.b02a_worker.episode", episode):
            output = Path(tmp)
            endpoints = [dict(id=f"ep{i}", arm=arm, seed=seed) for i, (arm, seed) in enumerate(
                ( (arm, seed) for arm in ("FTE256", "FTE384", "FTE256-V") for seed in (1, 2)))]
            spec = dict(contract_id="mock", input_manifest_sha256="mock", endpoints=endpoints,
                        evaluation_roots=[dict(id=f"r{i}", reset_seed=i) for i in range(20)],
                        min_free_bytes=0, shards=[dict(limits=dict(controls=120000, physics_steps=6000000,
                        teacher_queries=0, teacher_nfe=0, fte_queries=20040, resets=120, optimizer_updates=6000))])
            result = formal(None, {}, [], spec, output, output, output, time.monotonic()+60)
            self.assertEqual(result["status"], "COMPLETE")
            self.assertEqual(calls, [(e["arm"], e["seed"]) for e in endpoints])
            self.assertEqual(len(result["evaluations"]), 120)
            self.assertEqual(fitting.call_count, 12)
            self.assertTrue(all(row["initial_fit"] == row["final_fit"] == {"fixture": True}
                                for row in result["endpoints"]))
            self.assertEqual(result["not_run_evaluations"], [])
            self.assertEqual(result["counts"]["teacher_queries"], 0)
            self.assertEqual(len(list(output.glob("*_TRACE.jsonl.gz"))), 120)
            self.assertEqual(len(list(output.glob("*_TRACE.jsonl"))), 120)
            paused_dir = output / "paused"
            paused_dir.mkdir()
            (paused_dir / "STOP.json").write_text("{}", encoding="utf8")
            paused = formal(None, {}, [], spec, paused_dir, output, output, time.monotonic()+60)
            self.assertEqual(paused["status"], "PAUSED")
            self.assertEqual(len(paused["not_run_endpoints"]), 6)
            self.assertEqual(len(paused["not_run_evaluations"]), 120)
            self.assertEqual(paused["counts"]["controls"], 0)
            for shard, seed in enumerate((1, 2), 1):
                shard_dir = output / f"seed-{seed}"
                shard_dir.mkdir()
                selected = [e for e in endpoints if e["seed"] == seed]
                split_shards = [dict(limits={k: v // 2 for k, v in spec["shards"][0]["limits"].items()},
                                     endpoint_ids=[e["id"] for e in endpoints if e["seed"] == group])
                                for group in (1, 2)]
                result_shard = formal(None, {}, [], dict(spec, active_shard=shard, shards=split_shards,
                    expected_paired_roots=result["physical_roots"] if shard == 2 else {}),
                    shard_dir, output, output, time.monotonic()+60)
                self.assertEqual((result_shard["status"], result_shard["shard"]), ("COMPLETE", shard))
                self.assertEqual([r["id"] for r in result_shard["endpoints"]], [e["id"] for e in selected])
                self.assertEqual(result_shard["physical_roots"], result["physical_roots"])
                self.assertEqual(len(result_shard["evaluations"]), 60)
            actual_endpoints = [dict(e, seed=954111001 if e["seed"] == 1 else 954111002) for e in endpoints]
            remaining = [e for e in actual_endpoints if e["seed"] == 954111002]
            endpoint_shards = [dict(limits={k:v//6 for k,v in spec["shards"][0]["limits"].items()},
                                    endpoint_ids=[e["id"]]) for e in remaining]
            for shard, selected in enumerate(remaining, 1):
                endpoint_dir = output / f"endpoint-{shard}"
                endpoint_dir.mkdir()
                endpoint_spec = dict(spec, endpoints=actual_endpoints, shards=endpoint_shards,
                                     partition_mode="endpoint", active_shard=shard,
                                     expected_paired_roots=result["physical_roots"])
                single = formal(None, {}, [], endpoint_spec, endpoint_dir, output, output, time.monotonic()+60)
                self.assertEqual((single["status"], single["shard"]), ("COMPLETE", shard))
                self.assertEqual([row["id"] for row in single["endpoints"]], [selected["id"]])
                self.assertEqual(len(single["evaluations"]), 20)
                self.assertEqual(single["physical_roots"], result["physical_roots"])
                self.assertEqual(single["not_run_evaluations"], [])
                with self.assertRaisesRegex(ValueError, "physical roots"):
                    formal(None, {}, [], dict(endpoint_spec, expected_paired_roots={}),
                           endpoint_dir, output, output, time.monotonic()+60)


if __name__ == "__main__":
    unittest.main()
