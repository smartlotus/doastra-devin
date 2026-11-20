"""CPU/mock counter-example tests for the G02 measurement tooling.

Covers: the protocol validator rejects unknown/missing/mutated fields and a
self-authorizing budget; the latency benchmark performs exactly one real
full-chunk forward per measurement with queue pops kept out of the chunk
window and quantiles recomputable from raw samples; authorization, STOP,
source-closure drift, budget exhaustion and receipt tampering all fail closed;
analysis aggregates rates and paired statistics from receipts only.

Everything runs on fake clocks and mock devices - no GPU, no rollout, no
torch import, no real run directory is touched.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import analysis, execution  # noqa: E402
from research.deployment_efficiency import fixed_policy_eval  # noqa: E402
from research.deployment_efficiency import latency_benchmark as lb  # noqa: E402
from research.deployment_efficiency import protocol as protocol_mod  # noqa: E402


def fake_catalog():
    return {
        "schema": "deployment-model-catalog-v2",
        "status": "REVERIFIED_OK",
        "first_round_candidates": ["hist_act_a0", "hist_diffusion"],
        "entries": [
            {"model_id": "hist_act_a0", "weights_path": "C:/x/act",
             "policy_type": "act", "serving_variant": "act_a0",
             "weights_sha256": "a" * 64, "comparable": True, "exists": True,
             "contract": {"n_obs_steps": 1, "chunk_size": 16,
                          "n_action_steps": 6,
                          "normalization_mapping": {"ACTION": "MEAN_STD"}}},
            {"model_id": "hist_diffusion", "weights_path": "C:/x/diff",
             "policy_type": "diffusion", "serving_variant": "diffusion",
             "weights_sha256": "b" * 64, "comparable": True, "exists": True,
             "contract": {"n_obs_steps": 2, "horizon": 16,
                          "n_action_steps": 6, "num_train_timesteps": 100,
                          "normalization_mapping": {"ACTION": "MIN_MAX"}}},
        ],
    }


def make_protocol():
    return protocol_mod.build_peval_v2(fake_catalog(), created_utc="2026-10-02T00:00:00Z")


class ProtocolValidatorTests(unittest.TestCase):
    def setUp(self):
        self.doc = make_protocol()

    def test_valid_document_passes_and_digest_is_stable(self):
        protocol_mod.validate_protocol(copy.deepcopy(self.doc))
        self.assertEqual(protocol_mod.protocol_digest(self.doc),
                         protocol_mod.protocol_digest(copy.deepcopy(self.doc)))

    def expect_reject(self, mutator, message_part):
        doc = copy.deepcopy(self.doc)
        mutator(doc)
        with self.assertRaises(ValueError) as ctx:
            protocol_mod.validate_protocol(doc)
        self.assertIn(message_part, str(ctx.exception))

    def test_unknown_field_rejects(self):
        self.expect_reject(lambda d: d.update({"extra": 1}), "unknown protocol fields")

    def test_missing_field_rejects(self):
        self.expect_reject(lambda d: d.pop("budget"), "missing protocol fields")

    def test_batch_size_not_one_rejects(self):
        self.expect_reject(
            lambda d: d["latency_plan"].update({"batch_size": 4}),
            "primary latency measurement is batch=1")

    def test_self_authorizing_budget_rejects(self):
        self.expect_reject(
            lambda d: d["budget"].update({"prefix_licensed": True}),
            "never self-authorizes")

    def test_episode_arithmetic_rejects(self):
        self.expect_reject(
            lambda d: d["quality_plan"].update({"episodes_total": 999}),
            "episodes_total must equal")

    def test_diffusion_without_noise_timesteps_rejects(self):
        self.expect_reject(
            lambda d: d["models"][1].update({"training_noise_timesteps": None}),
            "training_noise_timesteps")

    def test_changed_conditions_reject(self):
        self.expect_reject(
            lambda d: d["conditions"].update({"ids": ["home"]}),
            "five registered cells")

    def test_changed_success_predicate_rejects(self):
        self.expect_reject(
            lambda d: d["task"].update({"success_predicate": {"max_dxy_m": 0.05}}),
            "predicate, unchanged")

    def test_wrong_timing_fields_reject(self):
        self.expect_reject(
            lambda d: d["latency_plan"].update({"timing_fields": ["chunk_ms"]}),
            "four registered measurements")

    def test_wrong_round_order_rejects(self):
        self.expect_reject(
            lambda d: d.update({"round_order": ["round_1"]}),
            "round_order must enumerate")

    def test_drifted_catalog_cannot_freeze(self):
        catalog = fake_catalog()
        catalog["status"] = "ASSET_DRIFTED"
        with self.assertRaises(ValueError) as ctx:
            protocol_mod.build_peval_v2(catalog, created_utc="x")
        self.assertIn("drifted", str(ctx.exception))

    def test_incomparable_model_cannot_freeze(self):
        catalog = fake_catalog()
        catalog["entries"][0]["comparable"] = False
        with self.assertRaises(ValueError):
            protocol_mod.build_peval_v2(catalog, created_utc="x")


class LatencyBenchmarkTests(unittest.TestCase):
    def run_benchmark(self, chunk_delay_ms=12.5, rounds=2, warmups=2, measurements=5):
        clock = lb.FakeClock(step=1.0)
        device = lb.MockDevice(clock=clock, chunk_delay_ms=chunk_delay_ms,
                               pop_delay_ms=0.4)
        model = {"model_id": "m", "inference_weights_bytes": 1000}
        summary = lb.run_latency_benchmark(
            model, device, clock, rounds=rounds, warmups_per_round=warmups,
            measurements_per_round=measurements,
            observation_ids=[f"o{i}" for i in range(measurements)])
        return summary, device, clock

    def test_one_forward_per_measurement_and_no_queue_mixing(self):
        summary, device, _ = self.run_benchmark()
        self.assertEqual(device.full_chunk_forwards, 2 * (2 + 5))
        self.assertEqual(device.queue_pops, 2 * 5)
        self.assertEqual(device.synchronize_calls, 2 * 5 * 2 + 1)
        self.assertAlmostEqual(summary["chunk_decision_ms"]["p50"], 12.5)
        self.assertAlmostEqual(summary["chunk_decision_ms"]["p95"], 12.5)
        self.assertAlmostEqual(summary["queue_pop_ms"]["p50"], 0.4)
        self.assertAlmostEqual(summary["cold_start_ms"], 850.0)
        self.assertEqual(summary["over_100ms_fraction"], 0.0)
        raw = [s for r in summary["rounds"] for s in r["chunk_decision_ms_raw"]]
        self.assertEqual(len(raw), 10)
        self.assertEqual(summary["chunk_decision_ms"]["n"], 10)

    def test_slow_chunks_are_flagged(self):
        summary, _, _ = self.run_benchmark(chunk_delay_ms=150.0)
        self.assertEqual(summary["over_100ms_fraction"], 1.0)

    def test_quantiles_recompute_from_raw(self):
        summary, _, _ = self.run_benchmark(chunk_delay_ms=30.0)
        raw = sorted(s for r in summary["rounds"] for s in r["chunk_decision_ms_raw"])
        recomputed = lb.quantiles(raw)
        self.assertEqual(recomputed, summary["chunk_decision_ms"])

    def test_forward_accounting_violation_raises(self):
        class LyingDevice(lb.MockDevice):
            def full_chunk(self, prepared):
                if self.full_chunk_forwards >= 1:
                    return {"actions": [], "nfe": 1}  # skips counting
                return super().full_chunk(prepared)

        clock = lb.FakeClock()
        device = LyingDevice(clock=clock)
        with self.assertRaises(AssertionError):
            lb.run_latency_benchmark(
                {"model_id": "m", "inference_weights_bytes": 1}, device, clock,
                rounds=1, warmups_per_round=0, measurements_per_round=3,
                observation_ids=["a", "b", "c"])


def write_auth(run_root, action, digest, **overrides):
    auth = {"schema": "deployment-efficiency-authorization-v1",
            "execution_enabled": True, "authorized_by_user": "user",
            "authorized_actions": [action], "protocol_digest": digest,
            "cap_hours": 1.0}
    auth.update(overrides)
    path = Path(run_root) / "authorization.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(auth), encoding="utf-8")
    return auth


class AuthorizationAndReceiptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "run"
        self.digest = "d" * 64

    def tearDown(self):
        self.tmp.cleanup()

    def test_accepts_well_formed_authorization(self):
        write_auth(self.run, "benchmark-latency", self.digest)
        cap = execution.check_authorization(
            execution.read_json(self.run / "authorization.json"),
            action="benchmark-latency", protocol_digest=self.digest,
            run_root=self.run)
        self.assertEqual(cap, 3600.0)

    def expect_permission_error(self, **overrides):
        write_auth(self.run, "benchmark-latency", self.digest, **overrides)
        with self.assertRaises(PermissionError):
            execution.check_authorization(
                execution.read_json(self.run / "authorization.json"),
                action="benchmark-latency", protocol_digest=self.digest,
                run_root=self.run)

    def test_missing_field_rejects(self):
        write_auth(self.run, "benchmark-latency", self.digest)
        auth = execution.read_json(self.run / "authorization.json")
        del auth["cap_hours"]
        (self.run / "authorization.json").write_text(json.dumps(auth))
        with self.assertRaises(PermissionError):
            execution.check_authorization(auth, action="benchmark-latency",
                                          protocol_digest=self.digest,
                                          run_root=self.run)

    def test_disabled_and_unbound_and_unlisted_reject(self):
        self.expect_permission_error(execution_enabled=False)
        self.expect_permission_error(protocol_digest="other")
        self.expect_permission_error(authorized_actions=["other-action"])
        self.expect_permission_error(cap_hours=0)
        self.expect_permission_error(authorized_by_user=None)

    def test_stop_refuses_dispatch(self):
        write_auth(self.run, "benchmark-latency", self.digest)
        (self.run / "STOP").write_text("", encoding="utf-8")
        with self.assertRaises(PermissionError) as ctx:
            execution.check_authorization(
                execution.read_json(self.run / "authorization.json"),
                action="benchmark-latency", protocol_digest=self.digest,
                run_root=self.run)
        self.assertIn("STOP", str(ctx.exception))

    def test_receipt_roundtrip_and_tamper_detection(self):
        execution.commit_receipt(self.run, "u1", {"kind": "quality", "n": 1})
        self.assertIsNotNone(execution.valid_receipt(self.run, "u1"))
        body = execution.receipt(self.run, "u1")
        body["n"] = 42
        (self.run / "receipts" / "u1.json").write_text(json.dumps(body))
        self.assertIsNone(execution.valid_receipt(self.run, "u1"))


class QualityPlanAndRunStatusTests(unittest.TestCase):
    def setUp(self):
        self.doc = make_protocol()
        self.units = fixed_policy_eval.build_quality_plan(self.doc, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_plan_shape_and_ids_stable_without_catalog(self):
        self.assertEqual(len(self.units), 250)
        with_catalog = fixed_policy_eval.build_quality_plan(self.doc, fake_catalog())
        self.assertEqual([u["unit_id"] for u in with_catalog],
                         [u["unit_id"] for u in self.units])
        seeds = [u["reset_seed"] for u in self.units]
        self.assertEqual(min(seeds), self.doc["seed_policy"]["env_reset_base"])
        self.assertEqual(max(seeds), self.doc["seed_policy"]["env_reset_base"] + 24)

    def test_reentry_skips_committed_units(self):
        outcomes = {u["unit_id"]: {"success": True} for u in self.units[:5]}
        executor = fixed_policy_eval.MockExecutor(outcomes)
        budget = execution.Budget(self.run, cap_seconds=3600.0)
        fixed_policy_eval.execute_quality_plan(self.doc, self.units[:5], executor,
                                               self.run, budget, stop_check=lambda: False)
        self.assertEqual(len(executor.calls), 5)
        fixed_policy_eval.execute_quality_plan(self.doc, self.units[:5], executor,
                                               self.run, budget, stop_check=lambda: False)
        self.assertEqual(len(executor.calls), 5)  # nothing re-executed

    def test_budget_interruption_is_budget_exhausted(self):
        executor = fixed_policy_eval.MockExecutor(
            {u["unit_id"]: {"success": True} for u in self.units[:3]})
        (self.run / "authorization.json").write_text(json.dumps({"cap_hours": 0.001}))
        budget = execution.Budget(self.run, cap_seconds=0.0)
        budget.charge("preload", 10.0)
        status = fixed_policy_eval.execute_quality_plan(
            self.doc, self.units[:5], executor, self.run, budget,
            stop_check=lambda: False)
        self.assertEqual(status["status"], "BUDGET_EXHAUSTED")

    def test_budget_exhausted_is_never_complete(self):
        for index, unit in enumerate(self.units):
            execution.commit_receipt(self.run, unit["unit_id"],
                                     {"kind": "quality", "success": True})
            if index == 2:
                break
        budget_ledger = self.run / "budget_ledger.json"
        budget_ledger.write_text(json.dumps({"spent_seconds": 3600.0, "entries": []}))
        (self.run / "authorization.json").write_text(json.dumps({"cap_hours": 1.0}))
        status = execution.run_status(self.run, [u["unit_id"] for u in self.units])
        self.assertEqual(status["status"], "BUDGET_EXHAUSTED")

    def test_complete_when_every_unit_has_valid_receipt(self):
        for unit in self.units:
            execution.commit_receipt(self.run, unit["unit_id"],
                                     {"kind": "quality", "success": True})
        status = execution.run_status(self.run, [u["unit_id"] for u in self.units])
        self.assertEqual(status["status"], "COMPLETE")


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.doc = make_protocol()
        self.units = fixed_policy_eval.build_quality_plan(self.doc, fake_catalog())
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def commit(self, unit, success, failure=None):
        execution.commit_receipt(self.run, unit["unit_id"],
                                 {"kind": "quality", "protocol_id": "P-EVAL-V2",
                                  "model_id": unit["model_id"],
                                  "condition": unit["condition"],
                                  "reset_seed": unit["reset_seed"],
                                  "success": success,
                                  "failure_type": failure})

    def test_rates_and_paired_statistics(self):
        first, second = self.units[0], self.units[125]
        self.assertEqual(first["condition"], second["condition"])
        self.assertEqual(first["reset_seed"], second["reset_seed"])
        self.commit(first, True)
        self.commit(second, False)
        report = analysis.build_analysis(self.run, self.doc,
                                         expected_unit_ids=[u["unit_id"] for u in self.units])
        key = f"{first['model_id']}|{first['condition']}"
        self.assertEqual(report["quality"]["per_model_condition"][key]["successes"], 1)
        self.assertEqual(report["quality"]["paired"]["pairs"], 1)
        self.assertEqual(report["quality"]["paired"]["first_model_wins"], 1)
        self.assertEqual(report["run_status"]["status"], "INCOMPLETE")
        self.assertEqual(report["missing_units_count"], 248)

    def test_corrupted_receipt_is_counted_not_silently_dropped(self):
        unit = self.units[0]
        self.commit(unit, True)
        path = self.run / "receipts" / f"{unit['unit_id']}.json"
        body = json.loads(path.read_text(encoding="utf-8-sig"))
        body["success"] = not body["success"]
        path.write_text(json.dumps(body), encoding="utf-8")
        report = analysis.build_analysis(self.run, self.doc,
                                         expected_unit_ids=[u["unit_id"] for u in self.units])
        self.assertEqual(report["receipts"]["corrupted"], [unit["unit_id"]])
        self.assertEqual(report["receipts"]["quality"], 0)

    def test_latency_quantiles_match_stored_summary(self):
        summary = {"rounds": [{"chunk_decision_ms_raw": [10.0, 20.0],
                               "queue_pop_ms_raw": [0.4, 0.4]}],
                   "chunk_decision_ms": lb.quantiles([10.0, 20.0])}
        execution.commit_receipt(self.run, "lat1",
                                 {"kind": "latency", "model_id": "m",
                                  "summary": summary})
        report = analysis.build_analysis(self.run, self.doc)
        self.assertTrue(report["latency"]["m"]["stored_quantiles_match"])
        self.assertEqual(report["latency"]["m"]["measurements"], 2)

    def test_source_closure_detects_drift_and_missing(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "a.txt").write_text("one", encoding="utf-8")
            (root / "b.txt").write_text("two", encoding="utf-8")
            closure = {"a.txt": execution.sha256_text(
                execution.canonical("unused")), "b.txt": "0" * 64}
            # both hashes are wrong on purpose; a.txt exists, b.txt exists
            drifted = protocol_mod.check_source_closure(closure, root=root)
            self.assertEqual(sorted(drifted), ["a.txt", "b.txt"])
            closure_ok = {"a.txt": protocol_mod.sha256_file(root / "a.txt")}
            self.assertEqual(protocol_mod.check_source_closure(closure_ok, root=root), [])
            drifted_missing = protocol_mod.check_source_closure(
                {"missing.txt": "0" * 64}, root=root)
            self.assertEqual(drifted_missing, ["missing.txt"])


class CliInterfaceTests(unittest.TestCase):
    def test_real_cli_help(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "dep_eff_cli", ROOT / "scripts" / "deployment_efficiency.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.main([]), 0)

    def test_cli_inspect_models_flags_drifted_catalog(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "dep_eff_cli", ROOT / "scripts" / "deployment_efficiency.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            catalog = fake_catalog()
            catalog["status"] = "ASSET_DRIFTED"
            path = Path(tmp) / "catalog.json"
            path.write_text(json.dumps(catalog), encoding="utf-8")
            self.assertEqual(module.main(["inspect-models", "--catalog", str(path)]), 1)
            catalog["status"] = "REVERIFIED_OK"
            path.write_text(json.dumps(catalog), encoding="utf-8")
            self.assertEqual(module.main(["inspect-models", "--catalog", str(path)]), 0)

    def test_cli_validate_protocol(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "dep_eff_cli", ROOT / "scripts" / "deployment_efficiency.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            doc = make_protocol()
            doc["source_closure"] = {}
            path = Path(tmp) / "p.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            self.assertEqual(module.main(["validate-protocol", "--protocol", str(path)]), 0)

    def test_cli_dispatch_without_authorization_fails_closed(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "dep_eff_cli", ROOT / "scripts" / "deployment_efficiency.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            doc = make_protocol()
            doc["source_closure"] = {}
            protocol_path = Path(tmp) / "p.json"
            protocol_path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(PermissionError):
                module.main(["evaluate-fixed-models", "--protocol",
                             str(protocol_path), "--authorization",
                             str(Path(tmp) / "missing.json"), "--run",
                             str(Path(tmp) / "run"), "--executor", "mock"])


if __name__ == "__main__":
    unittest.main()
