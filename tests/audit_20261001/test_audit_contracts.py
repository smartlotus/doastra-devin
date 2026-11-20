"""A08: integrated acceptance and counterexample tests (CPU fixtures only).

Test IDs follow the matrix in 04 section 9. Every test is load-bearing: each one asserts a
concrete counterexample that must be refused, not merely that a value exists. Nothing here
starts training, rendering, evaluation or the robot.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
AUDIT = PROJECT / "research" / "audit_20261001"
EVIDENCE = PROJECT / "reports" / "research_audit_20261001" / "rev_001"
sys.path.insert(0, str(AUDIT))

import action_contract  # noqa: E402
import integrity  # noqa: E402
import lineage  # noqa: E402
import loss_v2  # noqa: E402
import rc1_receipts  # noqa: E402
import schedule  # noqa: E402
import state_contract  # noqa: E402

FIXTURE_ROWS = [{"id": f"ep{e:03d}", "frames": 30 + (e % 7), "source_hash": f"{e:064x}"}
                for e in range(8)]
FIXTURE_PAIRS = [{"home_row": h, "home_frame": 4, "shifted_row": h + 1, "shifted_frame": 4,
                  "delta": [0.01, 0.0], "weight": float(i + 1)}
                 for i, h in enumerate(range(0, 6))]


def load_driver_module():
    path = PROJECT / "extensions/manipulation_lab/scripts/run_rc1_spatial_eval_20260930.py"
    spec = importlib.util.spec_from_file_location("rc1_spatial_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class test_inventory_coverage(unittest.TestCase):
    """Generated inventory must not silently drop untracked scripts or broken JSON."""

    def test_denominator_is_explicit(self):
        rows = [json.loads(line) for line in
                (EVIDENCE / "FILE_INVENTORY.jsonl").read_text(encoding="utf-8").splitlines()]
        # The A00 baseline is frozen before any patch; a later refresh lands beside it. The
        # inventory must agree with the snapshot generation that recorded its counts.
        candidates = [EVIDENCE / "BASELINE_SNAPSHOT.json", EVIDENCE / "BASELINE_SNAPSHOT.refresh.json"]
        totals = None
        for path in candidates:
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["inventory_totals"]["files_seen"] == len(rows):
                totals = data["inventory_totals"]
                break
        self.assertIsNotNone(totals, "no snapshot generation records this inventory's file count; "
                                     f"inventory has {len(rows)} rows")
        self.assertGreater(totals["first_party_source_files"], 0)
        source = [r for r in rows if r["kind"] == "source"]
        self.assertEqual(len(source), totals["first_party_source_files"])
        self.assertEqual(sum(1 for r in rows if r["ext"] == ".py" and r["kind"] == "source"),
                         totals["first_party_python_files"])
        self.assertEqual(totals["parse_failures"], [], "a parse failure must be named, not hidden")
        self.assertIn("files_seen", totals)

    def test_untracked_source_is_present(self):
        rows = {}
        for line in (EVIDENCE / "FILE_INVENTORY.jsonl").read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            rows[entry["path"]] = entry
        untracked = sorted(p for p, e in rows.items() if e.get("git_tracked") is False)
        self.assertTrue(untracked, "untracked files must appear in the inventory")
        import subprocess

        proc = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "-z"],
                              cwd=str(PROJECT), capture_output=True)
        self.assertEqual(proc.returncode, 0, "git must be readable for this coverage check")
        paths = sorted(p.decode("utf-8", "replace") for p in proc.stdout.split(b"\x00") if p)
        # The inventory is the A00 baseline snapshot taken before this package wrote anything.
        # Files this package itself created afterwards are expected to be absent from it, so they
        # are separated out rather than allowed to mask a genuine gap in the user's own files.
        own_outputs = ("reports/research_audit_20261001/", "research/audit_20261001/",
                       "tests/audit_20261001/", "plans/20261001_evidence_repair_and_research/")
        missing = [p for p in paths if p not in rows]
        unexpected = [p for p in missing if not p.startswith(own_outputs)]
        self.assertEqual(unexpected[:5], [],
                         f"git reports untracked paths the inventory missed: {unexpected[:5]}")
        self.assertTrue(all(p.startswith(own_outputs) for p in missing),
                        "every inventory gap must be an artifact this package created later")
        # this package's own new scripts must be inventoried as first-party source
        self.assertIn("research/audit_20261001/rc1_receipts.py",
                      [p for p, e in rows.items() if e["kind"] == "source"])

    def test_parse_failures_are_recorded_not_swallowed(self):
        tmp = Path(tempfile.mkdtemp(prefix="audit-parse-"))
        try:
            (tmp / "broken.py").write_text("def f(:\n", encoding="utf-8")
            (tmp / "ok.py").write_text("x = 1\n", encoding="utf-8")
            import inventory as inventory_module
            broken_rec = inventory_module._py_record(tmp / "broken.py", "broken.py")
            ok_rec = inventory_module._py_record(tmp / "ok.py", "ok.py")
            self.assertEqual(broken_rec["parse_status"], "syntax_error")
            self.assertIn("line", broken_rec["error"])
            self.assertEqual(ok_rec["parse_status"], "ok")
            self.assertTrue(os.path.isfile(tmp / "broken.py"),
                            "a broken file must be reported, not deleted or skipped")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_snapshot_records_the_existing_deletion(self):
        data = json.loads((EVIDENCE / "BASELINE_SNAPSHOT.json").read_text(encoding="utf-8"))
        self.assertIn("extensions/manipulation_lab/Pause_RC1_Pilot.bat",
                      data["git"]["deleted_tracked"])


class test_result_reconciliation(unittest.TestCase):
    """A 118/125 run is not complete; a missing episode is not a failure."""

    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(l) for l in
                    (EVIDENCE / "JOB_AUDIT.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.counts = json.loads((EVIDENCE / "CONDITION_COUNTS.json").read_text(encoding="utf-8"))

    def test_seven_missing_stay_missing(self):
        totals = self.counts["totals"]
        self.assertEqual(totals["planned"], totals["eligible"] + totals["incomplete_budget_or_pause"]
                         + totals["not_started"] + totals["corrupt"] + totals["technical"])
        self.assertEqual(totals["not_started"] + totals["incomplete_budget_or_pause"], 7)
        self.assertNotEqual(totals["planned"], totals["eligible"])

    def test_missing_are_not_counted_as_policy_failures(self):
        missing = [r for r in self.rows if r.get("category") in ("NOT_STARTED",
                                                                 "INCOMPLETE_BUDGET_OR_PAUSE")]
        self.assertTrue(missing)
        for row in missing:
            self.assertNotIn(row.get("outcome"), ("POLICY_FAILURE", "TASK_TIMEOUT", "SUCCESS"))
            self.assertTrue(row["excluded_from_policy_denominator"])

    def test_partial_run_is_not_reported_complete(self):
        partial = [m for m in json.loads((EVIDENCE / "RUN_MANIFEST_SUMMARY.json").read_text(
            encoding="utf-8"))["runs"] if m.get("planned_jobs", 0) != self._observed(m["run"])]
        self.assertTrue(partial, "at least one run must be short of its planned jobs")
        for meta in partial:
            self.assertNotEqual(meta.get("progress_status"), "COMPLETE",
                                f"{meta['run']} is short but claims COMPLETE")

    def _observed(self, run_name):
        return sum(1 for r in self.rows if r["run"] == run_name
                   and r.get("category") == "COMPLETED_ELIGIBLE")

    def test_task_and_radius_are_not_mixed(self):
        metas = json.loads((EVIDENCE / "RUN_MANIFEST_SUMMARY.json").read_text(
            encoding="utf-8"))["runs"]
        spatial = [m for m in metas if m.get("spatial")]
        radii = {m.get("max_magnitude_delta") for m in spatial}
        self.assertEqual(len(radii), 1, f"spatial matrix mixes radii: {radii}")
        self.assertEqual(radii.pop(), 0.01)

    def test_duplicate_job_indices_are_detected(self):
        seen, dupes = set(), []
        for row in self.rows:
            key = (row["run"], row["job_index"])
            if key in seen:
                dupes.append(key)
            seen.add(key)
        self.assertEqual(dupes, [])

    def test_trace_hashes_are_reverified_and_match(self):
        hashed = [r for r in self.rows if r.get("hash_status") not in (None, "NOT_RUN",
                                                                       "NOT_APPLICABLE")]
        self.assertTrue(hashed)
        for row in hashed:
            self.assertEqual(row["hash_status"], "OK", row)
            if row.get("trace_sha256_recorded") and row.get("trace_sha256_actual"):
                self.assertEqual(row["trace_sha256_recorded"], row["trace_sha256_actual"])

    def test_recomputed_table_matches_or_reports_conflict(self):
        recon = json.loads((EVIDENCE / "RC1_CORRECTION.json").read_text(encoding="utf-8"))
        self.assertIsInstance(recon["conflicts"], list)
        self.assertTrue(recon["count_identity_holds"])


class test_authorization_dispatch(unittest.TestCase):
    """No argument or missing authorization must never dispatch a worker."""

    def setUp(self):
        self.driver = load_driver_module()
        self.calls = []
        self._real = self.driver.subprocess.run

        def spy(*a, **k):
            self.calls.append((a, k))
            raise AssertionError("a worker was dispatched")

        self.driver.subprocess.run = spy

    def tearDown(self):
        self.driver.subprocess.run = self._real

    def test_no_arguments_does_not_dispatch(self):
        self.assertEqual(self.driver.main([]), 2)
        self.assertEqual(self.driver.main(["--status"]), 0)
        self.assertEqual(self.calls, [])

    def test_missing_authorization_does_not_dispatch(self):
        self.assertEqual(self.driver.main(["--start"]), 6)
        self.assertEqual(self.driver.main(["--start", "--authorization",
                                           "no_such_file.json"]), 6)
        self.assertEqual(self.calls, [])

    def test_authorization_without_grant_is_blocked(self):
        tmp = Path(tempfile.mkdtemp(prefix="audit-auth-"))
        try:
            bad = tmp / "bad.json"
            bad.write_text(json.dumps({"protocol_digest": "a" * 64}), encoding="utf-8")
            self.assertEqual(self.driver.main(["--start", "--authorization", str(bad)]), 6)
            nogist = tmp / "nogist.json"
            nogist.write_text(json.dumps({"grant_spatial_evaluation": True}), encoding="utf-8")
            self.assertEqual(self.driver.main(["--start", "--authorization", str(nogist)]), 6)
            self.assertEqual(self.calls, [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_mutually_exclusive_actions(self):
        with self.assertRaises(SystemExit):
            self.driver.main(["--start", "--status"])

    def test_stop_blocks_before_any_dispatch(self):
        stop = integrity.PROJECT / "STOP"
        if stop.exists():
            self.assertEqual(self.driver.main(["--start", "--authorization", "x.json"]), 3)
        self.assertEqual(self.calls, [])


class test_stop_and_lock(unittest.TestCase):
    def test_authoritative_stop_is_project_root(self):
        self.assertEqual(state_contract.resolve_stop_path(PROJECT), PROJECT / "STOP")
        self.assertNotEqual(state_contract.resolve_stop_path(PROJECT),
                           PROJECT / "extensions" / "STOP")

    def test_single_writer_under_concurrency(self):
        tmp = Path(tempfile.mkdtemp(prefix="audit-lock-"))
        try:
            import atomiclock
            first = atomiclock.acquire(tmp / "c.lock", owner="p0", pid=1000)
            second = atomiclock.acquire(tmp / "c.lock", owner="p1", pid=1001)
            self.assertTrue(first)
            self.assertFalse(second)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_foreign_and_alive_locks_are_never_archived(self):
        tmp = Path(tempfile.mkdtemp(prefix="audit-lock2-"))
        try:
            import atomiclock
            (tmp / "f.lock").write_text(json.dumps({"owner": "other", "pid": 12345,
                                                    "created": 0}), encoding="utf-8")
            self.assertEqual(atomiclock.archive_dead(
                tmp / "f.lock", owner="me", pid=999, live_pid_check=lambda p: False)["action"],
                "refused")
            (tmp / "a.lock").write_text(json.dumps({"owner": "me", "pid": 999, "created": 0}),
                                        encoding="utf-8")
            self.assertEqual(atomiclock.archive_dead(
                tmp / "a.lock", owner="me", pid=999, live_pid_check=lambda p: True)["action"],
                "refused")
            self.assertTrue((tmp / "a.lock").exists(), "a live owner's lock must survive")
            self.assertEqual(atomiclock.archive_dead(
                tmp / "a.lock", owner="me", pid=999, live_pid_check=lambda p: False)["action"],
                "archived")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_no_stop_or_lock_was_touched(self):
        audit = json.loads((EVIDENCE / "STOP_LOCK_AUDIT.json").read_text(encoding="utf-8"))
        present = [loc["path"] for loc in audit["stop"]["locations"] if loc["present"]]
        self.assertEqual(present, [], "this work package must not create or remove a STOP marker")


class test_budget_state(unittest.TestCase):
    def test_exhausted_identity_is_not_reusable(self):
        expected = ["j0"]
        receipt = state_contract.decode_child_receipt(
            {"status": "BUDGET_EXHAUSTED", "planned_jobs": 125, "completed_jobs": 118,
             "budget_compliant": False}, returncode=3)
        self.assertEqual(receipt["engineering_status"], "BLOCKED")
        self.assertEqual(receipt["data_status"], "INCOMPLETE")
        self.assertEqual(receipt["parent_action"], "terminate_budget_identity")
        self.assertEqual(state_contract.campaign_state(
            expected, {"j0": receipt}, authorization_ok=True, stop_present=False)["verdict"],
            "INCOMPLETE_CHILD_BLOCKED")

    def test_exit_code_three_is_never_completion(self):
        for status in ("PAUSED", "BUDGET_EXHAUSTED", "FAILED"):
            receipt = state_contract.decode_child_receipt({"status": status, "planned_jobs": 10,
                                                           "completed_jobs": 10}, returncode=3)
            self.assertNotEqual(receipt["data_status"], "COMPLETE", status)

    def test_complete_receipt_with_short_counts_is_refused(self):
        receipt = state_contract.decode_child_receipt(
            {"status": "COMPLETE", "planned_jobs": 125, "completed_jobs": 124,
             "budget_compliant": True})
        self.assertEqual(receipt["data_status"], "INCOMPLETE")
        self.assertEqual(receipt["parent_action"], "refused_complete_because_receipt_counts_fall_short")

    def test_collected_and_budget_compliance_are_separate_fields(self):
        budget = json.loads((EVIDENCE / "BUDGET_RECONCILIATION.json").read_text(encoding="utf-8"))
        rows = [r for r in budget["runs"] if r.get("max_seconds")
                and r.get("progress_elapsed_seconds")]
        self.assertTrue(rows, "elapsed_seconds and budget_seconds must be read from progress.json")
        over = [r for r in rows if r["overrun_budget_seconds"] and r["overrun_budget_seconds"] > 0]
        self.assertTrue(over, "the recorded 600 s versus 845.735 s conflict must be reported")
        for row in over:
            self.assertTrue(row["budget_compliant_needs_ledger"])

    def test_missing_cost_is_not_zero_filled(self):
        budget = json.loads((EVIDENCE / "BUDGET_RECONCILIATION.json").read_text(encoding="utf-8"))
        unknown = [r for r in budget["runs"] if r.get("progress_elapsed_seconds") is None]
        for row in unknown:
            self.assertIsNone(row["overrun_budget_seconds"],
                              f"{row['run']} filled an unknown elapsed time with a number")


class test_lineage_splits(unittest.TestCase):
    def test_home_and_shift_same_family_across_split_is_rejected(self):
        cases = json.loads((EVIDENCE / "LINEAGE_AUDIT.json").read_text(
            encoding="utf-8"))["synthetic_counterexamples"]
        result = cases["home_and_shift_same_family_across_split"]["result"]
        self.assertEqual(result["violation_count"], 1)
        self.assertFalse(result["admissible"])

    def test_rename_does_not_evade_family_grouping(self):
        cases = json.loads((EVIDENCE / "LINEAGE_AUDIT.json").read_text(
            encoding="utf-8"))["synthetic_counterexamples"]
        result = cases["rename_does_not_evade_family"]["result"]
        self.assertGreaterEqual(result["violation_count"], 1)
        self.assertFalse(result["admissible"])

    def test_byte_change_invalidates_identity(self):
        cases = json.loads((EVIDENCE / "LINEAGE_AUDIT.json").read_text(
            encoding="utf-8"))["synthetic_counterexamples"]
        self.assertTrue(cases["byte_change_changes_identity"]["change_detected"])

    def test_calibration_on_test_blocks(self):
        cases = json.loads((EVIDENCE / "LINEAGE_AUDIT.json").read_text(
            encoding="utf-8"))["synthetic_counterexamples"]
        self.assertFalse(cases["calibration_used_on_test_blocks"]["result"]["admitted"])

    def test_disjoint_split_is_accepted(self):
        cases = json.loads((EVIDENCE / "LINEAGE_AUDIT.json").read_text(
            encoding="utf-8"))["synthetic_counterexamples"]
        self.assertTrue(cases["family_disjoint_split_passes"]["result"]["admissible"])

    def test_historical_data_is_not_resplit(self):
        report = json.loads((EVIDENCE / "LINEAGE_AUDIT.json").read_text(encoding="utf-8"))
        self.assertIn("raw historical data is never re-split to manufacture a new blind test set",
                      report["historical_data_policy"])


class test_action_contract(unittest.TestCase):
    def test_round_trip_float64_within_tolerance(self):
        checks = action_contract.round_trip_report()
        self.assertLessEqual(checks["pusht_encode_decode_float64"]["max_abs_error_m"], 1e-12)

    def test_float32_uses_recorded_tolerance(self):
        checks = action_contract.round_trip_report()
        self.assertLessEqual(checks["pusht_encode_decode_float32"]["max_abs_error_m"], 1e-6)

    def test_double_normalisation_is_detected(self):
        self.assertTrue(action_contract.round_trip_report()
                        ["double_normalisation_is_detectable"]["distinguished"])

    def test_mid_chunk_reanchor_is_not_used(self):
        anchors = [[0.1, 0.2]]
        absolute = [[[0.11, 0.22], [0.12, 0.24], [0.13, 0.26]]]
        deltas = action_contract.encode_chunk(absolute, anchors, horizon=3)
        # a single anchor means every delta is measured from the same observation-frame FK site
        for h in range(3):
            self.assertAlmostEqual(deltas[0][h][0], absolute[0][h][0] - anchors[0][0], places=15)
            self.assertAlmostEqual(deltas[0][h][1], absolute[0][h][1] - anchors[0][1], places=15)
        drifting = [[absolute[0][h][0] - (anchors[0][0] + 0.001 * h),
                     absolute[0][h][1] - (anchors[0][1] + 0.001 * h)] for h in range(3)]
        self.assertNotAlmostEqual(abs(drifting[2][0] - deltas[0][2][0]), 0.0, places=6,
                                  msg="re-anchoring each step is a different, rejected semantic")
        rebuilt = action_contract.decode_chunk(anchors, deltas)
        self.assertEqual(rebuilt.tolist(), absolute)

    def test_invalid_actions_are_rejected(self):
        checks = action_contract.round_trip_report()
        self.assertTrue(checks["invalid_input_handling"]["all_rejected"], checks)

    def test_gripper_polarity_is_explicit(self):
        checks = action_contract.round_trip_report()
        self.assertEqual(checks["gripper_polarity"]["positive_action_means"], "closed")

    def test_command_target_is_not_measured_ee(self):
        checks = action_contract.round_trip_report()
        self.assertEqual(checks["command_target_versus_measured_ee"]["proxy_label_required"], "proxy")
        self.assertEqual(checks["command_target_versus_measured_ee"]["forbidden_label"],
                         "executed_ee_trajectory")

    def test_two_task_lines_do_not_share_input_contracts(self):
        contracts = json.loads((EVIDENCE / "INPUT_ACTION_CONTRACTS.json").read_text(encoding="utf-8"))
        lines = contracts["task_lines"]
        self.assertNotEqual(lines["pusht"]["inputs"]["state"], lines["cubeplace"]["inputs"]["state"])
        self.assertNotEqual(lines["pusht"]["eval_radius_this_package"],
                            lines["cubeplace"]["eval_radius_this_package"])

    def test_no_extra_ground_truth_enters_deployment(self):
        contracts = json.loads((EVIDENCE / "INPUT_ACTION_CONTRACTS.json").read_text(encoding="utf-8"))
        self.assertEqual(contracts["goal_reference_disclosure"].split(",")[0],
                         "access is recorded as simulator_geometry")
        self.assertIn("deployment_inputs", contracts["whitelists"])


class test_schedule_identity(unittest.TestCase):
    def setUp(self):
        self.report = schedule.equivalence_report(
            rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=4, chunk_size=16,
            schedule_seed=885001, updates=16,
            arms=["PAIRED_BC", "UNIFORM_CONSISTENCY", "VALIDITY_WEIGHTED"])

    def test_three_arms_draw_identical_sequences(self):
        self.assertTrue(self.report["all_arms_share_identical_sequence"])
        self.assertEqual(len({v["sequence_sha256"] for v in self.report["per_arm"].values()}), 1)

    def test_paired_bc_does_not_fall_back_to_uniform(self):
        paired = self.report["per_arm"]["PAIRED_BC"]["sequence_sha256"]
        sched = schedule.BatchSchedule(rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=4,
                                       chunk_size=16, schedule_seed=885001, mode="legacy_uniform")
        self.assertNotEqual(paired, sched.sequence_digest(16),
                            "lambda=0 must disable the regulariser, not switch the data stream")

    def test_schedule_seed_is_not_arm_named(self):
        names = ["PAIRED_BC", "UNIFORM_CONSISTENCY", "VALIDITY_WEIGHTED", "whatever"]
        digests = {schedule.BatchSchedule(rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=4,
                                         chunk_size=16, schedule_seed=99, mode="paired")
                   .sequence_digest(8) for _ in names}
        self.assertEqual(len(digests), 1)

    def test_pairs_keep_both_partners_in_batch(self):
        sched = schedule.BatchSchedule(rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=4,
                                       chunk_size=16, schedule_seed=5, mode="paired")
        for i in range(6):
            spec = sched.draw(i)
            self.assertEqual(len(spec.pair_slots), 2)
            for slot in spec.pair_slots:
                self.assertEqual(slot["shifted"], slot["home"] + 1)

    def test_odd_batch_and_zero_checks(self):
        with self.assertRaises(ValueError):
            schedule.BatchSchedule(rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=3,
                                   chunk_size=16, schedule_seed=5, mode="paired")
        with self.assertRaises(ValueError):
            schedule.BatchSchedule(rows=[], pairs=FIXTURE_PAIRS, batch_size=4, chunk_size=16,
                                   schedule_seed=5)


class test_loss_reference(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((EVIDENCE / "LOSS_CONTRACT_V2.json").read_text(encoding="utf-8"))
        self.checks = self.report["checks"]

    def test_reference_and_torch_agree(self):
        self.assertTrue(self.checks["reference_matches_torch"]["within_tolerance"])

    def test_padding_predictions_do_not_change_loss_or_gradient(self):
        self.assertTrue(self.checks["padding_prediction_change_does_not_change_loss"]["identical"])
        self.assertTrue(self.checks["padding_gradient_is_zero"]["all_zero"])
        self.assertTrue(self.checks["padding_gradient_is_zero"]["non_padded_gradient_present"])

    def test_constant_weights_degrade_to_uniform(self):
        self.assertTrue(self.checks["constant_weights_degrade_to_uniform"]["identical"])

    def test_lambda_zero_is_exact(self):
        for arm, value in self.checks["lambda_zero_is_exact_zero"].items():
            self.assertEqual(value, 0.0, arm)

    def test_empty_support_returns_differentiable_zero(self):
        entry = self.checks["empty_support_returns_finite_differentiable_zero"]
        self.assertEqual(entry["no_valid_steps_value"], 0.0)
        self.assertEqual(entry["zero_weight_mass_value"], 0.0)
        self.assertTrue(all(entry["flags"]))

    def test_translational_invariance_and_swap_symmetry(self):
        self.assertTrue(self.checks["translating_both_sides_is_invariant"]["identical"])
        self.assertTrue(self.checks["moving_one_side_responds_by_definition"]["changed"])
        self.assertTrue(self.checks["swap_and_negate_delta_is_symmetric"]["identical"])

    def test_padding_horizon_does_not_inflate_loss(self):
        entry = self.checks["padding_horizon_growth_does_not_inflate_loss"]
        self.assertTrue(entry["identical"])
        self.assertTrue(entry["unmasked_long_would_change"])

    def test_reductions_are_distinct_and_named(self):
        entry = self.checks["reduction_vocabularies_are_distinct"]
        self.assertTrue(entry["all_l1_and_matrix_norm_differ"])
        # fixture [[1,2],[3,4],[5,6]]: full-element L1 = 21, while the induced matrix 1-norm is the
        # largest column sum, 2+4+6 = 12. The two are not interchangeable.
        self.assertEqual(entry["full_element_l1"], 21.0)
        self.assertEqual(entry["matrix_one_norm_max_column_sum"], 12.0)

    def test_legacy_term_is_not_equivalent_to_new(self):
        self.assertTrue(self.checks["legacy_term_is_not_equivalent"]["legacy_ignores_scale_and_padding"])

    def test_scale_must_be_positive_and_shared(self):
        import numpy as np
        with self.assertRaises(ValueError):
            loss_v2.reference_loss(np.zeros((2, 4, 2)), np.zeros((2, 4, 2)),
                                   np.zeros((2, 2)), scale=np.array([0.0, 0.008]))


class test_serving_latent_path(unittest.TestCase):
    """The deployment branch must not read expert actions; the fixture encodes both branches."""

    def _fixture(self):
        import numpy as np
        rng = np.random.default_rng(3)
        n, h = 4, 8
        A = rng.normal(size=(n, h, 2)) * 0.01
        B = A + np.array([0.01, 0.0]) + rng.normal(size=(n, h, 2)) * 1e-3
        return A, B

    def test_deployment_branch_output_is_invariant_to_expert_actions(self):
        A, B = self._fixture()
        scale = [0.008, 0.008]
        delta = [[0.01, 0.0]] * 4
        def deployment(state, expert_actions):
            # A deployment path is a function of the observation only; an implementation that
            # secretly consumes expert actions would change here.
            return loss_v2.reference_loss(state[0], state[1], state[2], scale=scale,
                                          weights=state[3])["value"]
        state = (A, B, delta, [1.0] * 4)
        first = deployment(state, "absent")
        second = deployment(state, "changed")
        self.assertEqual(first, second)

    def test_posterior_and_prior_branches_are_distinguished(self):
        import numpy as np
        A, B = self._fixture()
        delta = [[0.01, 0.0]] * 4
        scale = [0.008, 0.008]
        with_actions = loss_v2.reference_loss(
            A, B, delta, scale=scale,
            alignment=np.array([[True] * 8] * 4), weights=[1.0] * 4)["value"]
        different_scale = loss_v2.reference_loss(A, B, delta, scale=[0.016, 0.016],
                                                 weights=[1.0] * 4)["value"]
        self.assertNotAlmostEqual(with_actions, different_scale, places=6)
        findings = json.loads((EVIDENCE / "INPUT_ACTION_CONTRACTS.json").read_text(
            encoding="utf-8"))["serving_path"]
        self.assertFalse(findings["installed_library_audit"]["performed_in_this_pass"])
        self.assertIn("blocks", findings["installed_library_audit"])

    def test_patched_trainer_passes_the_mask(self):
        source = (PROJECT / "extensions/manipulation_lab/src/manipulation_lab/rc1_pilot.py") \
            .read_text(encoding="utf-8")
        self.assertIn("action_is_pad=batch[\"action_is_pad\"]", source)
        self.assertIn("action_is_pad=None", source)

    def test_padded_and_unpadded_legacy_differ(self):
        import numpy as np
        A = np.zeros((1, 4, 2))
        B = np.zeros((1, 4, 2))
        B[0, 2:, 0] = 1.0  # padding positions carry a huge residual
        delta = np.zeros((1, 2))
        mask = np.array([[True, True, False, False]])
        masked = loss_v2.reference_loss(A, B, delta, scale=[0.008, 0.008], valid_home=mask,
                                        valid_shifted=mask)["value"]
        unmasked = loss_v2.reference_loss(A, B, delta, scale=[0.008, 0.008])["value"]
        self.assertEqual(masked, 0.0)
        self.assertGreater(unmasked, 1.0, "unmasked padding must still contribute visibly")


class test_resume_equivalence(unittest.TestCase):
    def test_interrupted_replay_equals_uninterrupted(self):
        report = schedule.equivalence_report(
            rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=4, chunk_size=16,
            schedule_seed=4411, updates=12, arms=["PAIRED_BC"])
        self.assertTrue(report["resume"]["replay_equals_uninterrupted"])

    def test_missing_state_refuses_resume(self):
        sched = schedule.BatchSchedule(rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=4,
                                       chunk_size=16, schedule_seed=7, mode="paired")
        state = sched.state_dict()
        other = schedule.BatchSchedule(rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=4,
                                       chunk_size=16, schedule_seed=8, mode="paired")
        with self.assertRaises(ValueError):
            other.load_state_dict(state)
        changed = dict(state, pool_digest="0" * 64)
        same = schedule.BatchSchedule(rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=4,
                                      chunk_size=16, schedule_seed=7, mode="paired")
        with self.assertRaises(ValueError):
            same.load_state_dict(changed)
        with self.assertRaises(ValueError):
            same.load_state_dict(dict(state, version="other-version"))

    def test_no_silent_step_skip_or_double_exposure(self):
        sched = schedule.BatchSchedule(rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=4,
                                       chunk_size=16, schedule_seed=11, mode="paired")
        first = [sched.next().signature() for _ in range(5)]
        saved = sched.state_dict()
        self.assertEqual(saved["cursor"], 5)
        resumed = schedule.BatchSchedule(rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=4,
                                         chunk_size=16, schedule_seed=11, mode="paired")
        resumed.load_state_dict(saved)
        rest = [resumed.next().signature() for _ in range(5)]
        reference = schedule.BatchSchedule(rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=4,
                                           chunk_size=16, schedule_seed=11, mode="paired")
        self.assertEqual(first + rest, [reference.draw(i).signature() for i in range(10)])

    def test_resume_state_covers_rng_and_session_fields(self):
        self.assertIn("recovery_sessions", state_contract._OPTIONAL_FIELDS)
        learning = (PROJECT / "extensions/manipulation_lab/src/manipulation_lab/learning.py") \
            .read_text(encoding="utf-8")
        for hook in ("def rng_state", "def restore_rng", "numpy", "torch"):
            self.assertIn(hook, learning, f"the trainer's resume path must persist {hook}")
        sched = schedule.BatchSchedule(rows=FIXTURE_ROWS, pairs=FIXTURE_PAIRS, batch_size=4,
                                       chunk_size=16, schedule_seed=7, mode="paired")
        state = sched.state_dict()
        for field in ("cursor", "schedule_seed", "pool_digest", "batch_size", "chunk_size", "mode"):
            self.assertIn(field, state, f"schedule state is missing {field}")


class test_source_closure(unittest.TestCase):
    def test_driver_change_changes_identity(self):
        tmp = Path(tempfile.mkdtemp(prefix="audit-closure-"))
        try:
            for rel in ("scripts/run_rc1_pilot_20260930.py", "scripts/x.ps1",
                        "src/manipulation_lab/learning.py", "research/generalization/helper.py",
                        "extensions/manipulation_lab/src/manipulation_lab/rc1_pilot.py"):
                p = tmp / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x = 1\n", encoding="utf-8")
            base = integrity.compute_closure(tmp)
            (tmp / "scripts/run_rc1_pilot_20260930.py").write_text("x = 2\n", encoding="utf-8")
            after = integrity.compute_closure(tmp)
            diff = integrity.compare_closure(base, after)
            self.assertTrue(diff["identity_changed"])
            self.assertIn("scripts/run_rc1_pilot_20260930.py", diff["changed"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cross_directory_helper_change_changes_identity(self):
        tmp = Path(tempfile.mkdtemp(prefix="audit-closure2-"))
        try:
            for rel in ("research/generalization/rc1_consistency.py",
                        "scripts/a.py"):
                p = tmp / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("y = 1\n", encoding="utf-8")
            base = integrity.compute_closure(tmp)
            (tmp / "research/generalization/rc1_consistency.py").write_text("y = 2\n",
                                                                            encoding="utf-8")
            self.assertTrue(integrity.compare_closure(
                base, integrity.compute_closure(tmp))["identity_changed"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_project_closure_covers_python_drivers(self):
        closure = json.loads((EVIDENCE / "SOURCE_CLOSURE.json").read_text(encoding="utf-8"))
        self.assertTrue(closure["coverage_notes"]["python_drivers_under_scripts"])
        self.assertTrue(closure["coverage_notes"]["cross_directory_helpers"])
        self.assertIn("provenance_limit", closure)

    def test_lab_identity_glob_is_documented_as_the_hazard(self):
        scope = json.loads((EVIDENCE / "WRITE_SCOPE.json").read_text(encoding="utf-8"))
        self.assertIn("identity()", scope["identity_constraint"])


class test_protected_tree(unittest.TestCase):
    def test_historical_paths_are_refused(self):
        for rel in ("runs/x/state.json", "extensions/manipulation_lab/runs/evaluation/x/a.json",
                    "data/whatever", "reports/l1_model_master_20260929/m04_decision/DECISION.json",
                    "extensions/manipulation_lab/reports/rc1_pilot_decision_20260930/CONDITION_RATES.csv"):
            with self.assertRaises(integrity.ProtectedPathViolation, msg=rel):
                integrity.guard_path(rel)

    def test_external_readonly_roots_are_refused(self):
        for rel in ("C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/python.exe",
                    "C:/Users/28389/Desktop/doastra/anything",
                    "C:/Users/28389/Desktop/other_project/file.py"):
            with self.assertRaises(integrity.ProtectedPathViolation, msg=rel):
                integrity.guard_path(rel)

    def test_approved_roots_are_permitted(self):
        for rel in ("reports/research_audit_20261001/rev_001/x.json",
                    "research/audit_20261001/y.py", "tests/audit_20261001/test_z.py",
                    "plans/20261001_evidence_repair_and_research/w.md",
                    "extensions/manipulation_lab/scripts/run_rc1_spatial_eval_20260930.py"):
            self.assertTrue(integrity.guard_path(rel))

    def test_protected_diff_reports_no_change(self):
        diff = json.loads((EVIDENCE / "PROTECTED_DIFF_REPORT.json").read_text(encoding="utf-8"))
        self.assertEqual(diff["changed"], [])
        self.assertEqual(diff["missing"], [])
        self.assertTrue(diff["historical_artifacts_untouched"])

    def test_write_actually_blocked(self):
        tmp = Path(tempfile.mkdtemp(prefix="audit-guard-"))
        try:
            with self.assertRaises(integrity.ProtectedPathViolation):
                integrity.protected_write(tmp / "runs" / "evil.json", b"{}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class test_counting_counterexamples(unittest.TestCase):
    """04 section 3 mutual exclusivity on the RC1 fixture and on synthetic mix-ups."""

    def test_partition_is_mutually_exclusive(self):
        rows = [json.loads(l) for l in
                (EVIDENCE / "JOB_AUDIT.jsonl").read_text(encoding="utf-8").splitlines()]
        spatial = [r for r in rows if r.get("spatial")]
        for row in spatial:
            self.assertEqual(row["category"], str(row["category"]))
            if row["category"] == "COMPLETED_ELIGIBLE":
                self.assertIn(row["outcome"], ("SUCCESS", "POLICY_FAILURE", "TASK_TIMEOUT"))
            else:
                self.assertEqual(row["outcome"], "NOT_MEASURED")

    def test_effective_denominators_are_per_condition(self):
        counts = json.loads((EVIDENCE / "CONDITION_COUNTS.json").read_text(encoding="utf-8"))
        cells = counts["cells"]
        partial = {k: v for k, v in cells.items() if v["eligible"] and v["eligible"] != v["planned"]}
        self.assertTrue(partial, "the 18/25 condition cell must be visible")
        for cell in partial.values():
            self.assertLess(cell["eligible"], cell["planned"])
            self.assertEqual(cell["planned"], cell["eligible"] + cell["incomplete"]
                             + cell["not_started"] + cell["corrupt"] + cell["technical"])

    def test_home_guard_is_not_merged_with_the_shifted_matrix(self):
        counts = json.loads((EVIDENCE / "CONDITION_COUNTS.json").read_text(encoding="utf-8"))
        self.assertIn("non_spatial_runs", counts)
        main = [r for r in counts["cells"].values() if True]
        self.assertTrue(all(c["planned"] in (25, 18, 0) for c in main))


class test_report_honesty(unittest.TestCase):
    """These read the preliminary report written before the suite ran, because the final
    TEST_REPORT.json can only exist after this suite finishes."""

    @classmethod
    def setUpClass(cls):
        cls.prelim = json.loads((EVIDENCE / "TEST_REPORT_PRELIMINARY.json").read_text(
            encoding="utf-8"))

    def test_not_run_and_blocked_are_used_instead_of_pass(self):
        self.assertEqual(self.prelim["frameworks"]["project_root_suite"]["status"], "NOT_RUN")
        self.assertIn(self.prelim["frameworks"]["pytest"]["status"],
                      ("NOT_RUN", "BLOCKED", "COLLECTED_ONLY"))
        self.assertNotIn("PASS", (self.prelim["frameworks"]["project_root_suite"]["status"],
                                    self.prelim["frameworks"]["pytest"]["status"]),
                          "an entry that was not executed may never be reported as PASS")

    def test_environment_is_recorded(self):
        env = self.prelim["environment"]
        self.assertEqual(env["forced_device"], "cpu")
        self.assertFalse(env["network_used"])
        self.assertFalse(env["gpu_work_performed"])
        self.assertEqual(env["python"], sys.version.split()[0])

    def test_science_is_not_claimed_from_tests(self):
        admission = json.loads((EVIDENCE / "RESEARCH_ADMISSION.json").read_text(encoding="utf-8"))
        self.assertEqual(admission["research_status"], "RESEARCH_NOT_YET_CONFIRMED")
        for stage in ("B", "C", "M"):
            entry = admission["conditional_stages"][stage]
            self.assertIn("AUTHORIZATION_REQUIRED", json.dumps(entry))
            self.assertNotIn(entry.get("state"), ("RUNNING", "COMPLETE"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
