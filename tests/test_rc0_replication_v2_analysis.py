"""The S1 analyser must not die on its own key formatting.

``ANALYSIS.json`` is the artifact the chain waits for before S2 can start, and the only writer of it
is the watcher calling ``operations.analyse``.  A ``TypeError`` inside that function's output
formatting therefore does not lose a cosmetic field - it means a finished campaign produces no verdict
at all and the unattended chain waits on S1 forever.  The first version keyed the rate map with
``"|".join(cell_key)``, and the key tuple contains ``optimizer_seed`` as an **int**, so it raised on
the very first cell that had a gate.

The tests here feed the analyser a synthetic campaign whose gate is valid and whose seed is an int -
which is exactly the shape the real campaign produces - and assert the verdict comes back.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
FREEZE = ROOT / "runs" / "l1_rc0_replication_v2_ef603edb6933" / "FREEZE.json"


def load_ops():
    spec = importlib.util.spec_from_file_location(
        "rc0_ops_under_test", str(ROOT / "scripts" / "l1_rc0_replication_v2_operations.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(FREEZE.is_file(), "needs the frozen S1 protocol to supply the gate rule")
class AnalysisFormattingTests(unittest.TestCase):
    """Same gate cells the campaign writes, one valid, seed as an int: the shape that crashed."""

    CELLS = [
        {"id": "queue_a_EE_REL_4411_home", "run": "eval_queue_a_EE_REL_seed4411_home",
         "cohort": "queue_a", "arm": "EE_REL", "optimizer_seed": 4411, "condition": "home"},
        {"id": "queue_a_EE_REL_4411_joint_x_m020",
         "run": "eval_queue_a_EE_REL_seed4411_joint_x_m020", "cohort": "queue_a", "arm": "EE_REL",
         "optimizer_seed": 4411, "condition": "joint_x_m020"},
    ]

    def run_analyser(self, gate_status):
        ops = load_ops()
        cfg, digest = ops.protocol.load_frozen(FREEZE)
        tmp = Path(tempfile.mkdtemp())
        run_root = tmp / "run"
        for cell in self.CELLS:
            directory = tmp / cell["run"]
            directory.mkdir(parents=True)
            if gate_status == "PASS":
                (directory / "gate.json").write_text(json.dumps(
                    {"verdict": "PASS", "valid": 50, "successes": 20,
                     "excluded_reset_seeds": []}), encoding="utf-8")
        with mock.patch.object(ops, "ROOT", tmp), \
                mock.patch.object(ops.protocol, "evaluation_cells",
                                  return_value=self.CELLS), \
                mock.patch.object(ops, "campaign_root", return_value=run_root), \
                mock.patch.object(ops, "evaluate_completeness",
                                  return_value={"complete": True, "missing_training": [],
                                                "missing_evaluation": []}), \
                mock.patch.object(ops.execution_control, "campaign_hours",
                                  return_value={"total_hours": 1.0}):
            return ops, ops.analyse(cfg, digest)

    def test_a_valid_gate_with_an_int_seed_produces_a_verdict_not_a_typeerror(self):
        ops, analysis = self.run_analyser("PASS")
        keys = sorted(analysis["rates"])
        self.assertTrue(keys, "the rate map must carry the cells the analyser counted")
        for key in keys:
            self.assertIsInstance(key, str)
            self.assertNotIn(" ", key)
        self.assertEqual(keys[0], "queue_a|EE_REL|4411|home")
        self.assertIn(analysis["verdict"], ops.protocol.VERDICTS)

    def test_the_verdict_is_still_computed_when_a_gate_is_technically_failed(self):
        ops, analysis = self.run_analyser("TECHNICAL_FAILURE")
        self.assertEqual(analysis["rates"], {})
        self.assertEqual(len(analysis["cells_incomplete"]), len(self.CELLS))
        self.assertIn(analysis["verdict"], ops.protocol.VERDICTS)

    def test_the_verdict_is_a_string_and_never_a_missing_field(self):
        for status in ("PASS", "TECHNICAL_FAILURE"):
            _, analysis = self.run_analyser(status)
            self.assertIsInstance(analysis["verdict"], str)


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))
