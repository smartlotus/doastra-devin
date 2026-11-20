import unittest
from datetime import timedelta
from unittest.mock import patch

from research.ab_a import submit_kaggle_gpu
from research.ab_a.submit_kaggle_gpu import quota_fields, seconds


class _FakeClient:
    class _Kernels:
        class _Api:
            def get_accelerator_quota_statistics(self):
                return type("Quota", (), {"gpu_quota": {
                    "timeUsed": "28642.719.0s",
                    "timeReserved": "0s",
                    "totalTimeAllowed": "21600s",
                }})()

            def save_kernel(self, request):  # pragma: no cover - must remain unreachable
                raise AssertionError("save_kernel must not run under a negative quota")

        kernels_api_client = _Api()

    kernels = _Kernels()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeApi:
    def build_kaggle_client(self):
        return _FakeClient()

    def dataset_status(self, slug):
        return "ready"

    def dataset_list_files(self, slug):
        return {"datasetFiles": [{"name": "model.safetensors", "totalBytes": 1066229968}]}


class KaggleSubmitTests(unittest.TestCase):
    def test_provider_duration_with_extra_fraction_suffix_is_parsed(self):
        self.assertEqual(seconds("25060.718.0s"), 25060.718)
        self.assertEqual(seconds("25104.974014.0s"), 25104.974014)

    def test_invalid_provider_duration_is_rejected(self):
        with self.assertRaises(ValueError):
            seconds("unknown")

    def test_negative_quota_blocks_save_kernel(self):
        with patch.object(submit_kaggle_gpu, "load_api", return_value=_FakeApi()):
            result = submit_kaggle_gpu.run(submit_kaggle_gpu.REPORT / "TEST_ONLY.json")
        self.assertEqual(result["status"], "QUOTA_BLOCKED_NO_SUBMISSION")
        self.assertEqual(result["provider_mutations"], 0)

    def test_bonus_quota_uses_sdk_properties_over_broken_to_dict(self):
        quota = type("Quota", (), {
            "time_used": timedelta(seconds=28642.719),
            "time_reserved": timedelta(0),
            "total_time_allowed": timedelta(hours=30),
            "minimum_time_allowed": timedelta(hours=30),
            "has_ever_run": True,
            "is_pay_to_scale_enabled": False,
        })()
        self.assertEqual(quota_fields(quota)["totalTimeAllowed"], "108000.0s")


if __name__ == "__main__":
    unittest.main()
