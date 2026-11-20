import tempfile
import unittest
from pathlib import Path

from .resource_policy import build_policy, task_slug, validate_policy, write_example


class ResourcePolicyTests(unittest.TestCase):
    def test_task_name_is_descriptive(self):
        self.assertEqual(task_slug("ACT-TIME formal36 / repair"), "act-time-formal36-repair")
        with self.assertRaises(ValueError):
            task_slug("run")

    def test_policy_inherits_colab_lifecycle(self):
        value = build_policy("b1-remaining-cross-process-qual001", purpose="B1 cross-process qualification", lease_seconds=2400, shutdown_reserve_seconds=180, max_total_wall_seconds=3000)
        self.assertEqual(validate_policy(value), [])
        self.assertEqual(value["inherited_colab_workflow"]["source"], "doastra-colab")
        self.assertTrue(value["lifecycle"]["release_after_use"])
        self.assertTrue(value["kaggle_boundary"]["cancel_requires_exact_kernel_session_id"])

    def test_release_and_budget_fail_closed(self):
        value = build_policy("pi0-min-train-kaggle", purpose="Pi0 minimum training", lease_seconds=1200, shutdown_reserve_seconds=120, max_total_wall_seconds=1800)
        value["lifecycle"]["verify_endpoint_released"] = False
        value["inherited_colab_workflow"]["purchase_more_units"] = True
        errors = validate_policy(value)
        self.assertIn("lifecycle.verify_endpoint_released must remain true", errors)
        self.assertIn("inherited Colab rule purchase_more_units must remain false", errors)

    def test_example_write_is_local_only(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "policy.json"
            value = write_example(target)
            self.assertTrue(target.is_file())
            self.assertEqual(validate_policy(value), [])


if __name__ == "__main__":
    unittest.main()
