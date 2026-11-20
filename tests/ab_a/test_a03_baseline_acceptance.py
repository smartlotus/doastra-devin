import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/ab_a"))
import operate_a03_baseline as operator


class BaselineAcceptanceTests(unittest.TestCase):
    def fixture(self):
        arms = ["H6", "H1", "TE", "RDE", "PACE", "H6_shadow"]
        spec = dict(run_id=operator.RUN_ID, binding="b"*64, heads=[6101, 6102], arms=arms,
                    branch_controls=24, active_seconds=1800,
                    limits=dict(controls=288, physics_steps=14400, resets=12, renders=300,
                    restores=0, active_queries=288, shadow_queries=48, optimizer_updates=0))
        episodes = [dict(head=head, arm=arm, native_controls=24,
                    policy_queries=4 if arm in {"H6", "H6_shadow", "PACE"} else 24,
                    shadow_queries=24 if arm == "H6_shadow" else 0, trace_sha256="a"*64)
                    for head in spec["heads"] for arm in arms]
        counts = dict(controls=288, physics_steps=14400, resets=12, renders=300, restores=0,
                      active_queries=168, shadow_queries=48, optimizer_updates=0)
        result = dict(run_id=operator.RUN_ID, binding=spec["binding"], status=operator.PASS,
                      a03_open=False, automatic_replay=False, active_seconds=600, optimizer_updates=0,
                      counts=dict(run_id=operator.RUN_ID, binding=spec["binding"], counts=counts, pending=None),
                      episodes=episodes, shadow_parity=[dict(head=head, equal=True,
                      active_trace_sha256="a"*64, shadow_active_trace_sha256="a"*64) for head in spec["heads"]])
        return spec, result

    def test_native_pass_requires_all_six_schedules_and_reconciled_costs(self):
        spec, result = self.fixture()
        operator.validate_storage_result(result, spec)
        for mutate in (lambda r: r["episodes"].pop(),
                       lambda r: r["episodes"][0].update(policy_queries=5),
                       lambda r: r["counts"]["counts"].update(active_queries=169),
                       lambda r: r["shadow_parity"][0].update(equal=False),
                       lambda r: r["counts"].update(pending="unknown operation"),
                       lambda r: r.update(a03_open=True)):
            bad = copy.deepcopy(result)
            mutate(bad)
            with self.assertRaises(ValueError):
                operator.validate_storage_result(bad, spec)

    def test_failure_can_be_archived_with_pending_reserved_operation(self):
        spec, result = self.fixture()
        result.update(status="CODE_NOT_QUALIFIED")
        result["counts"]["pending"] = "native effect status unknown"
        result.pop("episodes")
        operator.validate_storage_result(result, spec)
        result["binding"] = "foreign"
        with self.assertRaises(ValueError):
            operator.validate_storage_result(result, spec)


if __name__ == "__main__":
    unittest.main()
