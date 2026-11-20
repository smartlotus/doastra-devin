"""Identity, observational purity and reservation limits; no native claim."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[3]
ROOT = TASK.parents[1]
import types
package = types.ModuleType("ab_b")
package.__path__ = [str(HERE), str(TASK / "research/ab_b"), str(ROOT / ".runtime/ops_ab_b/research/ab_b")]
sys.modules["ab_b"] = package
from ab_b import native_loader as loader
spec = importlib.util.spec_from_file_location("ab_b.native_cloud", HERE / "native_worker.py")
worker = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = worker
spec.loader.exec_module(worker)
sys.path.insert(0, str(HERE))
import native_entry


class NativeFixtures(unittest.TestCase):
    def test_actual_accepted_roster_and_child_binding_counterexamples(self):
        previous, manifest = native_entry.models_manifest()
        models = loader.validate_roster(manifest, previous["input_manifest_sha256"])
        self.assertEqual(len(models), 4)
        for model in models:
            payload = dict(schema=model["checkpoint_schema"], binding=copy.deepcopy(model["expected_binding"]),
                           frozen_fingerprint=model["frozen_fingerprint"], step=1000, presentations=16000)
            if model["role"] == "candidate":
                payload.update(step=500, child_step=500, cumulative_step=1500, presentations=24000,
                               additional_presentations=8000)
            loader.validate_payload(payload, model)
            payload["binding"]["lr"] *= 10
            with self.assertRaisesRegex(ValueError, "binding"):
                loader.validate_payload(payload, model)
        broken = copy.deepcopy(manifest)
        child = broken["sources"][-1]["models"][0]
        child["expected_binding"]["identity"]["parent_checkpoint_proof"]["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "parent link"):
            loader.validate_roster(broken, previous["input_manifest_sha256"])

    def test_observer_copies_raw_physics_and_rejects_mutation(self):
        contact = SimpleNamespace(geom1=0, geom2=1, dist=-.01, pos=np.zeros(3), frame=np.arange(9.))
        data = SimpleNamespace(time=.1, qpos=np.arange(4.), qvel=np.arange(3.), xpos=np.zeros((2,3)),
                               xquat=np.zeros((2,4)), site_xpos=np.zeros((1,3)), contact=[contact], ncon=1)
        env = SimpleNamespace(data=data, current_step=1)
        def state(e, _):
            return np.r_[e.data.qpos, e.data.qvel, e.data.time]
        original = copy.deepcopy(data)
        with patch.object(worker, "integration", state):
            row = worker.physical_record(env, None, "control")
            self.assertEqual(row["before_state_sha256"], row["after_state_sha256"])
            np.testing.assert_array_equal(original.qpos, data.qpos)
            np.testing.assert_array_equal(original.qvel, data.qvel)
            row["qpos"][0] = -999
            self.assertEqual(data.qpos[0], 0)
            calls = 0
            def changed(e, mj):
                nonlocal calls
                calls += 1
                if calls == 2:
                    e.data.qpos[0] += 1
                return state(e, mj)
            with patch.object(worker, "integration", changed), self.assertRaisesRegex(ValueError, "changed"):
                worker.physical_record(env, None, "control")

    def test_work_is_reserved_before_execution_and_cannot_exceed_cap(self):
        import time
        parent = ROOT / ".runtime/ab_b_local_20261110"
        limits = dict(controls=1, physics_steps=50, teacher_queries=0, teacher_nfe=0,
                      fte_queries=2, native_policy_queries=1, resets=0, optimizer_updates=0)
        with tempfile.TemporaryDirectory(prefix="native-cpu-fixture-", dir=parent) as temporary:
            folder = Path(temporary)
            spec = dict(contract_id="fixture", min_free_bytes=0, shards=[dict(limits=limits)])
            ledger = worker.NativeLedger(folder, 1, spec, time.monotonic()+10)
            ledger.reserve("historical batch1 parity", fte_queries=1)
            self.assertEqual(ledger.counts["native_policy_queries"], 0)
            with self.assertRaisesRegex(ValueError, "unknown reservation"):
                ledger.reserve("prefix query", fte_queries=1)
            ledger.finish()
            ledger.reserve("prefix query", fte_queries=1)
            self.assertEqual(ledger.counts["native_policy_queries"], 1)
            ledger.finish()
            ledger.reserve("one control", controls=1, physics_steps=50)
            ledger.finish()
            with self.assertRaises(worker.WorkStopped):
                ledger.reserve("over budget", controls=1, physics_steps=50)
            self.assertEqual(ledger.counts["controls"], 1)
            self.assertIsNone(ledger.pending)
            (folder / "STOP.json").write_text("{}")
            with self.assertRaises(worker.WorkStopped):
                ledger.guard()


if __name__ == "__main__":
    unittest.main()
