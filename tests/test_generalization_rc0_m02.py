"""L1-M02 acceptance: bound RC0 protocol, frozen analysis, authorization interlocks."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from research.generalization import rc0_analysis as analysis
from research.generalization import rc0_protocol as protocol


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = protocol.derive_config()
        protocol.validate(cls.cfg)

    def test_structure_is_complete_and_frozen(self):
        cfg = self.cfg
        self.assertEqual(len(protocol.training_jobs(cfg)), protocol.MODEL_COUNT)
        self.assertEqual(len(protocol.evaluation_cells(cfg)), protocol.CELL_COUNT)
        self.assertFalse(cfg["execution_enabled"])
        self.assertEqual(cfg["status"], "EXECUTABLE_BOUND_NO_LAUNCH")
        self.assertNotIn("UNBOUND", json.dumps(cfg))
        arms = {job["arm"] for job in protocol.training_jobs(cfg)}
        self.assertEqual(arms, set(protocol.ARMS))

    def test_seed_hygiene(self):
        cfg = self.cfg
        self.assertEqual(cfg["optimizer_seeds"], [4411, 4412])
        windows = cfg["evaluation"]["windows"]
        self.assertEqual([[150900, 150949], [150950, 150999]],
                         [[w["seed_base"], w["seed_base"] + w["count"] - 1] for w in windows])
        with self.assertRaises(ValueError):
            protocol.validate(cfg, occupied=[{"range": [4411, 4412],
                                              "source": "test collision"}])
        with self.assertRaises(ValueError):
            protocol.validate(cfg, occupied=[{"range": [150940, 150960],
                                              "source": "test window collision"}])
        protocol.validate(cfg, occupied=[{"range": [160000, 160100],
                                          "source": "harmless"}])

    def test_gates_match_the_plan(self):
        cfg = self.cfg
        self.assertEqual(cfg["gate"]["mean_dG_min_pp"], 5.0)
        self.assertTrue(cfg["gate"]["require_both_dG_positive"])
        self.assertEqual(cfg["gate"]["mean_dH_min_pp"], 0.0)
        self.assertEqual(cfg["gate"]["min_valid_per_cell"], 40)
        self.assertEqual(cfg["budget"]["total_active_hours_cap"], 8.0)
        self.assertAlmostEqual(cfg["budget"]["reference_total_hours"], 3.334, places=2)
        self.assertEqual(set(cfg["verdicts"]), set(protocol.VERDICTS))

    def test_digest_is_stable_and_twin_is_deterministic(self):
        cfg = protocol.derive_config()
        self.assertEqual(protocol.protocol_digest(cfg), protocol.protocol_digest(self.cfg))
        twin = protocol.ensure_ee_rel_bundle()
        self.assertTrue(twin.exists())

    def test_ee_rel_twin_differs_only_in_action_stats(self):
        cfg = self.cfg
        src = protocol.read_json(ROOT / cfg["data"]["bundle_abs"])
        twin = protocol.read_json(ROOT / cfg["data"]["bundle_ee_rel"])
        self.assertEqual(src["catalog"], twin["catalog"])
        self.assertEqual(src["train_ids"], twin["train_ids"])
        self.assertEqual(twin["stats"]["action"]["std"], src["stats"]["action"]["std"])
        self.assertNotEqual(twin["stats"]["action"]["mean"], src["stats"]["action"]["mean"])

    def test_cells_bind_windows_to_seeds_and_checkpoints(self):
        cfg = self.cfg
        cells = protocol.evaluation_cells(cfg)
        for cell in cells:
            expected_window = cfg["evaluation"]["windows"][
                cfg["optimizer_seeds"].index(cell["optimizer_seed"])]
            self.assertEqual(cell["seed_base"], expected_window["seed_base"])
            self.assertEqual(cell["count"], 50)
            self.assertTrue(cell["checkpoint"].endswith("step_005000"))
        conditions = {(cell["arm"], cell["optimizer_seed"], cell["condition"])
                      for cell in cells}
        self.assertEqual(len(conditions), protocol.CELL_COUNT)


def write_gate(directory, arm, seed, condition, valid, successes, digest12, count=50):
    directory.mkdir(parents=True, exist_ok=True)
    gate = {"arm": arm, "optimizer_seed": seed, "condition": condition, "valid": valid,
            "successes": successes, "count": count, "invalid_count": count - valid,
            "excluded_reset_seeds": [], "protocol_digest": digest12 + "0" * 40,
            "jobs_hash": "0" * 64, "verdict": "PASS"}
    (directory / "gate.json").write_text(json.dumps(gate), encoding="utf8")
    return gate


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.cfg = protocol.derive_config()
        protocol.validate(self.cfg)
        self.digest12 = protocol.protocol_digest(self.cfg)[:12]
        self.cells = protocol.evaluation_cells(self.cfg, digest12=self.digest12)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _cell_dir(self, cell):
        return self.root / cell["run"]

    def _populate(self, home_abs=0.30, home_rel=0.30, shift_abs=0.20, shift_rel=0.26,
                  valid=50):
        for cell in self.cells:
            rel = (home_rel if cell["condition"] == "home" else shift_rel)
            absolute = (home_abs if cell["condition"] == "home" else shift_abs)
            rate = rel if cell["arm"] == "EE_REL" else absolute
            write_gate(self._cell_dir(cell), cell["arm"], cell["optimizer_seed"],
                       cell["condition"], valid, round(rate * valid), self.digest12,
                       cell["count"])

    def test_registered_semantics_on_a_synthetic_pass(self):
        self._populate()
        result = analysis.analyse(self.root, self.cfg)
        self.assertAlmostEqual(result["decision"]["mean_dG_pp"], 6.0, places=9)
        self.assertAlmostEqual(result["decision"]["mean_dH_pp"], 0.0, places=9)
        self.assertTrue(result["decision"]["checks"]["both_dG_positive"])
        self.assertEqual(result["decision"]["verdict"], "ADVANCE_TO_RC1_DESIGN")

    def test_shift_gain_without_home_preservation_gets_the_tradeoff_verdict(self):
        self._populate(home_abs=0.30, home_rel=0.20)
        result = analysis.analyse(self.root, self.cfg)
        self.assertAlmostEqual(result["decision"]["mean_dH_pp"], -10.0, places=9)
        self.assertEqual(result["decision"]["verdict"], "OBSERVED_HOME_TRADEOFF")

    def test_no_shift_gain_closes_rc0(self):
        self._populate(shift_rel=0.20)
        result = analysis.analyse(self.root, self.cfg)
        self.assertAlmostEqual(result["decision"]["mean_dG_pp"], 0.0, places=9)
        self.assertEqual(result["decision"]["verdict"], "CLOSE_RC0_AT_THIS_BUDGET")

    def test_empty_inputs_are_refused_not_imputed(self):
        with self.assertRaises(ValueError):
            analysis.analyse(self.root, self.cfg)          # no gate records at all
        self._populate()
        victim = self.cells[0]
        (self._cell_dir(victim) / "gate.json").unlink()    # one cell missing
        with self.assertRaises(ValueError):
            analysis.analyse(self.root, self.cfg)

    def test_ineligible_cell_blocks_the_gate(self):
        self._populate()
        weak = next(c for c in self.cells if c["arm"] == "ABS")
        write_gate(self._cell_dir(weak), weak["arm"], weak["optimizer_seed"],
                   weak["condition"], 30, 10, self.digest12, weak["count"])
        result = analysis.analyse(self.root, self.cfg)
        self.assertEqual(result["decision"]["verdict"], "TECHNICALLY_INADMISSIBLE")
        self.assertEqual(result["decision"]["ineligible_cells"][0]["valid"], 30)

    def test_foreign_digest_is_refused(self):
        self._populate()
        cell = self.cells[0]
        gate_path = self._cell_dir(cell) / "gate.json"
        gate = json.loads(gate_path.read_text(encoding="utf8"))
        gate["protocol_digest"] = "ffff" + gate["protocol_digest"][4:]
        gate_path.write_text(json.dumps(gate), encoding="utf8")
        with self.assertRaises(ValueError):
            analysis.analyse(self.root, self.cfg)


class DriverInterlockTests(unittest.TestCase):
    """The authorization interlock: no marker file, no execution path is reachable."""

    def test_drivers_refuse_without_authorization_marker(self):
        from research.generalization.execution_control import AuthorizationError

        for module_name in ("l1_rc0_train", "l1_rc0_eval", "l1_rc0_operations"):
            script = ROOT / "scripts" / f"{module_name}.py"
            self.assertTrue(script.exists(), module_name)
            source = script.read_text(encoding="utf8")
            self.assertIn("authoriz", source)
        cfg = protocol.derive_config()
        marker = ROOT / protocol.AUTH_MARKER
        if marker.exists():
            # The user's launch instruction is on file: the bound actions must authorize
            # cleanly and the record must carry the current digest and cap.
            record = protocol.require_launch_authorization("train_job", cfg,
                                                           run_root=str(ROOT / ".runtime/tmp"))
            self.assertEqual(record["protocol_digest12"], protocol.protocol_digest(cfg)[:12])
            self.assertEqual(record["cap_hours"], 8.0)
        else:
            with self.assertRaises(AuthorizationError):
                protocol.require_launch_authorization("train_job", cfg,
                                                      run_root=str(ROOT / ".runtime/tmp"))

    def test_prefix_is_inside_the_own_schedule(self):
        cfg = protocol.derive_config()
        self.assertTrue(cfg["budget"]["prefix"]["inside_own_schedule"])
        self.assertEqual(cfg["budget"]["prefix"]["step"], 100)
        self.assertEqual(cfg["training"]["final_step"], 5000)


if __name__ == "__main__":
    unittest.main()
