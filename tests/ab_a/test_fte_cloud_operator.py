import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/ab_a"))
import operate_a02_fte as operator
import operate_a02_rng_shadow as rng


class FteCloudOperatorTests(unittest.TestCase):
    def test_explicit_capacity_reconciliation_requires_a_missing_session(self):
        try:
            import kagglesdk
        except ImportError:
            self.skipTest("Requires the existing Kaggle operator environment")
        from requests.exceptions import HTTPError
        temporary_root = Path(__file__).resolve().parents[2] / ".runtime"
        expected = {"ref": "lotus30/exact-private-witness", "kernel_id": 123, "version": 1}
        frozen = {"spec": {"expected_compute": expected}}
        api = SimpleNamespace(config_values={"username": "lotus30"})
        session_status = 404

        def read_api(api, method, request):
            if request.kernel_slug == "exact-private-witness":
                return SimpleNamespace(metadata=SimpleNamespace(id=123, ref=expected["ref"], is_private=True))
            code = 403 if method == "get_kernel" else session_status
            raise HTTPError(response=SimpleNamespace(status_code=code))

        with tempfile.TemporaryDirectory(dir=temporary_root) as folder:
            root = Path(folder)
            (root / "SAVE_RESPONSE.json").write_text(json.dumps({"error": rng.CAPACITY_ERROR}))
            with patch.object(rng, "FOLDER", root), patch(
                    "research.b1_remaining_kaggle_20261025.provider_snapshot.sdk_read", side_effect=read_api):
                proof = rng.reconcile_capacity_rejection(api, frozen)
                self.assertEqual(proof["reads"]["get_kernel_session_status"]["http_status"], 404)
                session_status = 403
                with self.assertRaises(HTTPError):
                    rng.reconcile_capacity_rejection(api, frozen)

    def test_capacity_retry_cannot_replay_an_accepted_or_uncertain_save(self):
        temporary_root = Path(__file__).resolve().parents[2] / ".runtime"
        with tempfile.TemporaryDirectory(dir=temporary_root) as folder:
            root = Path(folder)
            (root / "SAVE_ATTEMPT.json").write_text("{}")
            for response in ({"kernelId": 123, "versionNumber": 1}, {"error": "unknown failure"}):
                (root / "SAVE_RESPONSE.json").write_text(json.dumps(response))
                with patch.object(rng, "FOLDER", root), patch.object(rng, "freeze", return_value={}), \
                        patch.object(rng.publisher, "allowed"):
                    with self.assertRaises(FileExistsError):
                        rng.launch(None, "a" * 40, retry_capacity=True)

    def test_capacity_retry_keeps_the_original_rejection_and_separate_response(self):
        temporary_root = Path(__file__).resolve().parents[2] / ".runtime"
        with tempfile.TemporaryDirectory(dir=temporary_root) as folder:
            root = Path(folder)
            original = {"error": rng.CAPACITY_ERROR}
            (root / "SAVE_RESPONSE.json").write_text(json.dumps(original))
            with patch.object(rng, "FOLDER", root):
                self.assertEqual(rng.saved_response(), original)
                response = {"kernelId": 123, "versionNumber": 1}
                (root / "SAVE_CAPACITY_RETRY_001_RESPONSE.json").write_text(json.dumps(response))
                self.assertEqual(rng.saved_response(), response)
                self.assertEqual(json.loads((root / "SAVE_RESPONSE.json").read_text()), original)

    def test_result_cannot_change_budget_seed_order_or_accepted_input(self):
        spec = {"accepted_compute": {"compute": {"kernel_id": 144293151},
                                     "archive": {"sha256": "a" * 64}},
                "runtime_sources": {"pinned.module": "b" * 64},
                "head_manifest": {"sha256": "c" * 64}, "versions": {"torch": "2.10.0+cu128"}}
        result = {"run_id": operator.RUN_ID, "status": "A02_FTE_SERVING_PARITY_PASS_ENGINEERING_ONLY",
                  "device": "cpu", "conditioning_forwards": 8, "head_forwards": 16,
                  "model_constructions": 1, "encoder_constructions": 1, "denoising_queries": 0,
                  "native_controls": 0, "resets": 0, "optimizer_steps": 0, "rng_unchanged": True,
                  "compute": spec["accepted_compute"]["compute"],
                  "input_archive": spec["accepted_compute"]["archive"],
                  "runtime_sources": spec["runtime_sources"], "head_manifest": spec["head_manifest"],
                  "automatic_replay": False, "a03_open": False, "torch": spec["versions"]["torch"],
                  "rows": [{"window": list(window), "feature_max_abs": 0,
                            "action_max_abs_m": {"6101": 0, "6102": 0}} for window in operator.WINDOWS]}
        operator.validate_result(result, spec)
        for mutate in (lambda value: value.update(native_controls=1),
                       lambda value: value.update(rng_unchanged=False),
                       lambda value: value.update(compute={"kernel_id": 144209649}),
                       lambda value: value["rows"][0].update(window=[0, 1]),
                       lambda value: value["rows"][0].update(feature_max_abs=float("nan")),
                       lambda value: value["rows"][0]["action_max_abs_m"].update({"6102": 1e-6}),
                       lambda value: value["rows"][0]["action_max_abs_m"].pop("6102")):
            bad = copy.deepcopy(result)
            mutate(bad)
            with self.assertRaises(ValueError):
                operator.validate_result(bad, spec)

    def test_sdk_read_requests_target_the_saved_version(self):
        try:
            from kagglesdk.kernels.types.kernels_api_service import (ApiGetKernelRequest,
                ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest)
        except ImportError:
            self.skipTest("Requires the existing Kaggle operator environment")
        for kind in (ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest):
            req = operator.request(kind)
            self.assertEqual((req.user_name, req.kernel_slug, req.version_label),
                             ("lotus30", operator.REF.split("/")[1], "v1"))


if __name__ == "__main__":
    unittest.main()
