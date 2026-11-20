"""CPU fixture tests for the S2 / C_BASELINE_COMPETENCE_V2 driver.

These tests are load-bearing on purpose: every guard is deliberately broken and the test asserts
that the guard fires.  Nothing here touches the GPU, the network, a real run, a real pool or a real
checkpoint - all evidence is synthetic fixture JSON in a temporary directory, and the heavy code
paths are exercised only through pure functions.

Run (production interpreter, CPU only, no GPU/network/rollout):

    C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/python.exe -B ^
      -m unittest discover -s extensions/manipulation_lab/tests/competence_v2 -t extensions/manipulation_lab

or simply:  python -B extensions/manipulation_lab/tests/competence_v2/test_c_base_competence_v2.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

LAB = Path(__file__).resolve().parents[2]
PROJECT = LAB.parents[1]
DRIVER_PATH = LAB / "scripts/run_c_base_competence_v2_20261001.py"

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def load_driver(name="c_base_driver_under_test"):
    spec = importlib.util.spec_from_file_location(name, DRIVER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = load_driver()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True), encoding="utf8", newline="\n")
    return path


def bundle_document(attempts, episodes, *, purpose="research", split_seed=82001):
    payload = {"schema": 1, "purpose": purpose, "source": "simulation_expert", "split_seed":
               split_seed, "attempts": attempts, "episodes": episodes,
               "splits": {"train": [row["id"] for row in episodes][:-2] or ["x"],
                          "validation": [row["id"] for row in episodes][-2:-1],
                          "test": [row["id"] for row in episodes][-1:]},
               "stats": {}, "stats_from": [], "coverage": {"columns": []}}
    return {"payload": payload, "sha256": D.digest(payload)}


def attempt_row(seed, *, group=None, success=True, base_seed=None):
    return {"index": seed % 100, "seed": seed, "success": success,
            "termination": "success" if success else "timeout",
            "base_seed": base_seed, "condition": "home",
            "group": group or D.digest({"task": {"spec": {"task": "cube_place"}}, "seed": seed})}


def episode_row(seed, *, group=None):
    group = group or D.digest({"task": {"spec": {"task": "cube_place"}}, "seed": seed})
    return {"id": group[:20], "group": group, "seed": seed, "frames": 90,
            "trace_sha256": "0" * 64}


def arm_row(model, arm, seed, conv1, *, reference=None, initial=None, dataset="pool-sha",
            recorded="__auto__"):
    expected = D.ARM_WEIGHT[arm]
    return {"model": model, "arm": arm, "seed": seed, "spec_pretrained": expected,
            "spec_pretrained_backbone_weights": expected if recorded == "__auto__" else recorded,
            "conv1_sha256": conv1,
            "conv1_equals_reference": (conv1 == reference) if reference else (arm
                                                                              == "PRETRAINED_INIT"),
            "reference_sha256": reference, "initial_digest": initial or f"init-{model}",
            "dataset_sha256": dataset, "train_run": f"runs/training/{model}_001"}


def good_rows():
    """The healthy evidence set: four models, two arms per seed, distinct initialisations."""
    reference = "a" * 64
    random_conv1 = "b" * 64
    return [
        arm_row("RANDOM_INIT_seed886101", "RANDOM_INIT", 886101, random_conv1,
                reference=reference, initial="i-1"),
        arm_row("PRETRAINED_INIT_seed886101", "PRETRAINED_INIT", 886101, reference,
                reference=reference, initial="i-2"),
        arm_row("RANDOM_INIT_seed886102", "RANDOM_INIT", 886102, random_conv1,
                reference=reference, initial="i-3"),
        arm_row("PRETRAINED_INIT_seed886102", "PRETRAINED_INIT", 886102, reference,
                reference=reference, initial="i-4"),
    ], {"reference_sha256": reference}


def record(planned, eligible, successes, *, verified=True, status="COMPLETE", partial=0):
    return {"model": f"MODEL_{planned}_{eligible}_{successes}", "arm": "PRETRAINED_INIT",
            "seed": 886101, "successes": successes, "verified_complete": verified,
            "receipt_status": status,
            "partition": D.episode_partition(planned, eligible, partial, technical=False)}


def no_occupancy_collisions():
    """A protocol-rule stand-in that reports no occupancy hits.

    ``protocol_module=None`` makes ``seed_cleanliness`` consult the real frozen protocol, which scans
    the real ``configs/`` directory - so a test about the driver's own block scan went red on any
    machine that has actually run S2 once.  The occupancy rule is covered separately, against
    controlled collisions, by ``TestSeedAuthorshipResolution``.
    """

    class Rule:
        @staticmethod
        def seed_occupancy_check():
            return {"collisions": []}

    return Rule


class TestDriverImportsWithoutTorch(unittest.TestCase):
    def test_importing_the_driver_does_not_import_torch_or_numpy(self):
        """A CPU parent must never pull the heavy stack in; only its children may."""
        program = ("import importlib.util, json, sys;"
                   "spec = importlib.util.spec_from_file_location('d', r'" + str(DRIVER_PATH) + "');"
                   "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
                   "print(json.dumps([k for k in sys.modules"
                   " if k.split('.')[0] in ('torch', 'numpy', 'lerobot', 'mujoco')]))")
        result = subprocess.run([sys.executable, "-B", "-c", program], capture_output=True,
                                text=True, cwd=str(LAB))
        self.assertEqual(result.returncode, 0, result.stderr[-800:])
        self.assertEqual(json.loads(result.stdout.strip()), [],
                         "the driver module must import with stdlib only")


class TestFrozenProtocolBinding(unittest.TestCase):
    def test_no_drift_against_the_frozen_protocol(self):
        self.assertEqual(D.PROTOCOL_IMPORT_ERROR, None)
        self.assertEqual(D.protocol_drift(), [])

    def test_constant_drift_is_caught(self):
        """Break the thing under test: a protocol module whose UPDATES moved must be refused."""
        class Fake:
            pass

        fake = Fake()
        for name, value in D.EXPECTED_PROTOCOL_CONSTANTS.items():
            setattr(fake, name, value)
        fake.UPDATES = 5000                                  # silently halved the recipe
        fake.GATE = dict(D.protocol_numbers()["gate"])
        fake.COST_BASIS = {"overhead_fraction": 0.15}
        fake.PRETRAINED_WEIGHT = {}
        original = D.PROTOCOL_MODULE
        try:
            D.PROTOCOL_MODULE = fake
            problems = D.protocol_drift()
        finally:
            D.PROTOCOL_MODULE = original
        self.assertTrue(any("UPDATES" in item for item in problems), problems)

    def test_digest_binds_the_driver_bytes(self):
        digest12, binding = D.campaign_digest12()
        self.assertEqual(len(digest12), 12)
        self.assertEqual(binding["driver_sha256"], D.sha256_file(DRIVER_PATH))
        self.assertEqual(binding["arm_weights"], D.ARM_WEIGHT)
        self.assertEqual(binding["recipe"]["batch_size"], 4,
                         "the inherited CubePlace 10k recipe is batch 4; see the module docstring")

    def test_digest_changes_when_the_pool_plan_changes(self):
        base, _ = D.campaign_digest12()
        original = D.POOL_SEED_BASE
        try:
            D.POOL_SEED_BASE = original + 1000
            moved, _ = D.campaign_digest12()
        finally:
            D.POOL_SEED_BASE = original
        self.assertNotEqual(base, moved)


class TestAuthorization(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.environment = dict(os.environ)
        # keep the fixture suite inside this process: never relay to another interpreter
        os.environ["C_BASE_V2_CHILD"] = "1"

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.environment)
        self.tmp.cleanup()

    def marker(self, **overrides):
        record = {"protocol": D.PROTOCOL, "execution_enabled": True,
                  "authorized_by_user": "user instruction in the session",
                  "authorized_actions": ["dispatch"],
                  "protocol_digest12": D.campaign_digest12()[0]}
        record.update(overrides)
        path = self.dir / f"marker_{abs(hash(tuple(sorted(overrides))))}.json"
        return write(path, record)

    def test_missing_argument_is_blocked_not_defaulted(self):
        state = D.authorization_state(None)
        self.assertFalse(state["granted"])
        self.assertIn("no --authorization", state["reason"])

    def test_absent_file_is_blocked(self):
        state = D.authorization_state(self.dir / "nope.json")
        self.assertFalse(state["granted"])
        self.assertIn("absent", state["reason"])

    def test_another_stages_marker_is_refused(self):
        """The S1 marker must never be able to dispatch S2."""
        path = write(self.dir / "s1.json", {"protocol": "L1_RC0_COHORT_REPLICATION_V2",
                                           "execution_enabled": True,
                                           "authorized_by_user": "user",
                                           "authorized_actions": ["full_pilot"]})
        state = D.authorization_state(path)
        self.assertFalse(state["granted"])
        self.assertIn("another stage's marker", state["reason"])

    def test_disabled_or_unbound_marker_is_refused(self):
        path = write(self.dir / "off.json", {"protocol": D.PROTOCOL, "execution_enabled": False,
                                            "authorized_by_user": "user",
                                            "authorized_actions": ["dispatch"]})
        self.assertFalse(D.authorization_state(path)["granted"])
        path = write(self.dir / "nousr.json", {"protocol": D.PROTOCOL, "execution_enabled": True,
                                              "authorized_actions": ["dispatch"]})
        self.assertFalse(D.authorization_state(path)["granted"])
        path = write(self.dir / "noact.json", {"protocol": D.PROTOCOL, "execution_enabled": True,
                                              "authorized_by_user": "user",
                                              "authorized_actions": []})
        state = D.authorization_state(path)
        self.assertFalse(state["granted"])
        self.assertIn("do not grant", state["reason"])

    def test_digest_mismatch_is_refused_and_digestless_is_recorded_unbound(self):
        path = self.marker(protocol_digest12="0123456789ab")
        state = D.authorization_state(path)
        self.assertFalse(state["granted"])
        self.assertIn("does not bind", state["reason"])
        path = write(self.dir / "nodigest.json", {"protocol": D.PROTOCOL, "execution_enabled": True,
                                                 "authorized_by_user": "user",
                                                 "authorized_actions": ["dispatch"]})
        state = D.authorization_state(path)
        self.assertTrue(state["granted"])
        self.assertFalse(state["digest_bound"])

    def test_valid_marker_grants(self):
        path = self.marker()
        state = D.authorization_state(path)
        self.assertTrue(state["granted"], state)
        self.assertTrue(state["digest_bound"])

    def test_the_relay_guard_prevents_a_recursive_interpreter_hop(self):
        """Heavy work relays once to the production interpreter and never re-relays itself."""
        class StubStream:
            returncode = 0

        class StubSubprocess:
            def __init__(self):
                self.calls = []

            def run(self, command, **kwargs):
                self.calls.append((list(command), kwargs))
                return StubStream()

        os.environ["C_BASE_V2_CHILD"] = "1"
        self.assertIsNone(D.reexec_under_production(["--dispatch"]),
                          "an already-relayed child must not spawn another interpreter")
        original_same, original_subprocess = D.same_interpreter, D.subprocess
        stub = StubSubprocess()
        try:
            D.same_interpreter = lambda: False
            D.subprocess = stub
            os.environ.pop("C_BASE_V2_CHILD", None)
            self.assertEqual(D.reexec_under_production(["--dispatch", "--authorization", "m"]), 0)
        finally:
            D.same_interpreter, D.subprocess = original_same, original_subprocess
            os.environ["C_BASE_V2_CHILD"] = "1"
        self.assertEqual(len(stub.calls), 1, stub.calls)
        command, kwargs = stub.calls[0]
        self.assertEqual(command[0], str(D.PROD_PY))
        self.assertEqual(command[1:4], ["-B", str(DRIVER_PATH), "--dispatch"])
        self.assertEqual(kwargs["env"]["C_BASE_V2_CHILD"], "1",
                         "the relayed child must carry the recursion guard")
        self.assertEqual(kwargs["cwd"], str(D.LAB))

    def test_no_arguments_prints_help_and_exits_two_without_dispatching(self):
        original = D.run_cli
        try:
            D.run_cli = lambda *a, **k: self.fail("no-args invocation launched a child")
            self.assertEqual(D.main([]), D.EXIT_USAGE)
        finally:
            D.run_cli = original

    def test_dispatch_without_authorization_exits_six_and_launches_nothing(self):
        original = D.run_cli
        try:
            D.run_cli = lambda *a, **k: self.fail("dispatch ran a child without authorization")
            self.assertEqual(D.main(["--dispatch"]), D.EXIT_BLOCKED)
            self.assertEqual(D.main(["--cost-probe"]), D.EXIT_BLOCKED)
            self.assertEqual(D.main(["--collect"]), D.EXIT_BLOCKED)
            self.assertEqual(D.main(["--train", "--arm", "RANDOM_INIT", "--seed", "886101"]),
                             D.EXIT_BLOCKED)
            self.assertEqual(D.main(["--evaluate", "--model", "RANDOM_INIT_seed886101"]),
                             D.EXIT_BLOCKED)
        finally:
            D.run_cli = original

    def test_train_requires_the_arm_and_the_seed(self):
        path = write(self.dir / "ok.json", {"protocol": D.PROTOCOL, "execution_enabled": True,
                                           "authorized_by_user": "user",
                                           "authorized_actions": ["dispatch"]})
        original = D.run_cli
        try:
            D.run_cli = lambda *a, **k: self.fail("a malformed unit launched a child")
            self.assertEqual(D.main(["--train", "--authorization", str(path)]), D.EXIT_USAGE)
            self.assertEqual(D.main(["--evaluate", "--authorization", str(path)]), D.EXIT_USAGE)
        finally:
            D.run_cli = original


class TestSingleFactorArms(unittest.TestCase):
    def test_the_two_arms_differ_only_by_the_weight_knob(self):
        left = D.arm_config("RANDOM_INIT", 886101, max_seconds=1200)
        right = D.arm_config("PRETRAINED_INIT", 886101, max_seconds=1200)
        differences = {key for key in set(left) | set(right) if left.get(key) != right.get(key)}
        self.assertEqual(differences, {"pretrained_backbone_weights"})
        self.assertIsNone(left["pretrained_backbone_weights"])
        self.assertEqual(right["pretrained_backbone_weights"], "ResNet18_Weights.IMAGENET1K_V1")

    def test_recipe_is_the_inherited_one(self):
        spec = D.arm_config("RANDOM_INIT", 886101, max_seconds=1200)
        self.assertEqual(spec["updates"], 10000)
        self.assertEqual(spec["batch_size"], 4)
        self.assertEqual(spec["task_reference"], "goal_position_v1")
        self.assertEqual(spec["purpose"], "research")
        self.assertEqual(spec["dim_model"], 128)

    def test_an_arm_that_would_share_the_initialisation_is_refused(self):
        """Break the thing under test: ask PRETRAINED_INIT for None and expect a hard refusal."""
        with self.assertRaises(ValueError) as caught:
            D.arm_config("PRETRAINED_INIT", 886101, max_seconds=1200,
                         pretrained_backbone_weights=None)
        self.assertIn("same initialisation", str(caught.exception))
        with self.assertRaises(ValueError):
            D.arm_config("RANDOM_INIT", 886101, max_seconds=1200,
                         pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1")
        with self.assertRaises(ValueError):
            D.arm_weight("BIGGER_BATCH")

    def test_unit_table_has_four_models_with_disjoint_fresh_windows(self):
        table = D.units()
        self.assertEqual(len(table), 4)
        windows = [tuple(row["reset_seeds"]) for row in table]
        flat = [seed for window in windows for seed in window]
        self.assertEqual(len(flat), 200)
        self.assertEqual(len(set(flat)), 200, "each home reset must be used once")
        self.assertEqual({row["arm"] for row in table}, set(D.ARM_ORDER))
        for row in table:
            self.assertEqual(len(row["reset_seeds"]), 50)
            self.assertEqual(D.unit_by_id(row["id"]), row)
        with self.assertRaises(ValueError):
            D.unit_by_id("RANDOM_INIT_seed999999")


class TestArmEvidenceCheck(unittest.TestCase):
    def test_the_healthy_case_passes_so_the_check_is_not_vacuous(self):
        rows, weight = good_rows()
        self.assertEqual(D.arm_evidence_check(rows, weight=weight), [])

    def test_silent_shared_backbone_initialisation_is_caught(self):
        """Break the thing under test: both arms resolved to the same visual backbone."""
        rows, weight = good_rows()
        shared = "c" * 64
        for row in rows:
            row["conv1_sha256"] = shared
            row["conv1_equals_reference"] = (shared == weight["reference_sha256"])
        problems = D.arm_evidence_check(rows, weight=weight)
        self.assertTrue(any("identical visual backbone" in item for item in problems), problems)

    def test_identical_initial_model_digest_is_caught(self):
        rows, weight = good_rows()
        for row in rows:
            row["initial_digest"] = "same-for-everyone"
        problems = D.arm_evidence_check(rows, weight=weight)
        self.assertTrue(any("identical initial model digest" in item for item in problems), problems)

    def test_pretrained_arm_that_fell_back_to_random_is_caught(self):
        rows, weight = good_rows()
        for row in rows:
            if row["arm"] == "PRETRAINED_INIT":
                row["conv1_sha256"] = "not-the-reference"
                row["conv1_equals_reference"] = False
        problems = D.arm_evidence_check(rows, weight=weight)
        self.assertTrue(any("silently fell back" in item for item in problems), problems)

    def test_random_arm_carrying_pretrained_weights_is_caught(self):
        rows, weight = good_rows()
        for row in rows:
            if row["arm"] == "RANDOM_INIT":
                row["conv1_sha256"] = weight["reference_sha256"]
                row["conv1_equals_reference"] = True
        problems = D.arm_evidence_check(rows, weight=weight)
        self.assertTrue(any("control is not a random initialisation" in item for item in problems))

    def test_manifest_value_drift_is_caught(self):
        rows, weight = good_rows()
        rows[1]["spec_pretrained_backbone_weights"] = None
        problems = D.arm_evidence_check(rows, weight=weight)
        self.assertTrue(any("must record pretrained_backbone_weights" in item for item in problems),
                        problems)

    def test_pool_bytes_must_be_identical_for_both_arms(self):
        rows, weight = good_rows()
        rows[0]["dataset_sha256"] = "another-pool"
        problems = D.arm_evidence_check(rows, weight=weight)
        self.assertTrue(any("byte-identical pool" in item for item in problems), problems)

    def test_missing_model_and_missing_fields_are_caught(self):
        rows, weight = good_rows()
        problems = D.arm_evidence_check(rows[:3], weight=weight)
        self.assertTrue(any("covers 3 of 4" in item for item in problems), problems)
        rows[0]["conv1_sha256"] = None
        problems = D.arm_evidence_check(rows, weight=weight)
        self.assertTrue(any("arm evidence incomplete" in item for item in problems), problems)


class TestCostCertification(unittest.TestCase):
    def components(self, **overrides):
        base = {
            "collection_per_accepted_attempt": {"status": "MEASURED", "seconds_upper_bound": 4.0,
                                               "basis": "fixture"},
            "training_per_update_at_admitted_recipe": {"status": "MEASURED", "seconds_upper_bound":
                                                       0.07, "basis": "fixture"},
            "closed_loop_evaluation_per_home_reset": {"status": "MEASURED", "seconds_upper_bound":
                                                     3.0, "basis": "fixture"}}
        base.update(overrides)
        return base

    def project(self, components, **kwargs):
        options = {"models": 4, "updates": 10000, "resets_per_model": 50,
                   "planned_attempts": D.POOL_ATTEMPTS, "overhead_fraction": 0.15,
                   "cap_hours": 2.0}
        options.update(kwargs)
        return D.project_cost(components, **options)

    def test_all_three_measured_certifies_and_the_arithmetic_is_its_own(self):
        result = self.project(self.components(), preparation_seconds=60.0, probe_seconds=120.0)
        self.assertTrue(result["certified"], result["reasons"])
        projection = result["projection"]
        self.assertEqual(projection["per_model_training_seconds"], 700.0)
        self.assertEqual(projection["per_model_evaluation_seconds"], 150.0)
        self.assertEqual(projection["campaign_core_seconds"], 3400.0)
        self.assertAlmostEqual(projection["projected_active_hours_excluding_collection"],
                               3400.0 * 1.15 / 3600, places=4)
        self.assertAlmostEqual(projection["projected_active_hours_including_preparation"],
                               (3400.0 * 1.15 + 48 * 4.0 + 60.0 + 120.0 + 300.0) / 3600, places=4)
        self.assertEqual(projection["admitted_per_model_max_seconds"],
                         int((7200 / 1.15 - 4 * 150.0) // 4))
        self.assertIn("10000 updates x 0.070000 s/update", projection["arithmetic"])

    def test_unmeasured_component_refuses_certification(self):
        for name in D.REQUIRED_COST_COMPONENTS:
            components = self.components(**{name: {"status": "NOT_MEASURED", "reason": "fixture"}})
            result = self.project(components)
            self.assertFalse(result["certified"])
            self.assertTrue(any(name in reason for reason in result["reasons"]),
                            f"{name}: {result['reasons']}")

    def test_absent_component_is_not_treated_as_free(self):
        components = self.components()
        del components["training_per_update_at_admitted_recipe"]
        result = self.project(components)
        self.assertFalse(result["certified"])
        self.assertIn("training_per_update_at_admitted_recipe",
                      result["projection"]["missing_or_unmeasured"])
        self.assertNotIn("campaign_core_seconds", result["projection"])

    def test_zero_and_negative_measurements_are_refused_not_flattered(self):
        for bad in (0, -1.0, None, "700", float("nan")):
            components = self.components(
                closed_loop_evaluation_per_home_reset={"status": "MEASURED",
                                                       "seconds_upper_bound": bad})
            result = self.project(components) if bad == bad else None
            if result is None:
                continue
            self.assertFalse(result["certified"], f"{bad!r} accepted")

    def test_projection_above_the_cap_refuses(self):
        result = self.project(self.components(training_per_update_at_admitted_recipe={
            "status": "MEASURED", "seconds_upper_bound": 1.0}))
        self.assertFalse(result["certified"])
        self.assertTrue(any("EXCEEDS the cap" in item or "exceeds the cap" in item
                            for item in result["reasons"]), result["reasons"])

    def test_preparation_cost_can_alone_break_the_plan_04_definition(self):
        """The stricter definition is enforced: collection/preparation cannot be ignored."""
        components = self.components(**{"collection_per_accepted_attempt": {
            "status": "MEASURED", "seconds_upper_bound": 600.0}})
        result = self.project(components, preparation_seconds=600.0)
        self.assertFalse(result["certified"])
        self.assertTrue(result["projection"]["time_admissible_excluding_collection"])
        self.assertFalse(result["projection"]["time_admissible_including_preparation"])

    def test_measured_dataset_preparation_is_reported_not_invented(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = D.LAB
            try:
                D.LAB = root
                self.assertEqual(D.measured_dataset_preparation(planned_attempts=48)["status"],
                                 "NOT_MEASURED")
                write(root / "datasets/pool_one/progress.json",
                      {"stage": "prepare", "status": "COMPLETE", "elapsed_seconds": 40.0,
                       "accepted": 24, "attempted": 24})
                write(root / "datasets/pool_two/progress.json",
                      {"stage": "prepare", "status": "PAUSED", "elapsed_seconds": 9000.0,
                       "accepted": 500, "attempted": 500})
                result = D.measured_dataset_preparation(planned_attempts=48)
            finally:
                D.LAB = original
        self.assertEqual(result["status"], "MEASURED_FROM_HISTORICAL_RECEIPTS")
        self.assertEqual(result["seconds_total"], 80.0, "40 s x (48/24), paused receipts ignored")


class TestCostBasisFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.numbers = D.protocol_numbers()

    def tearDown(self):
        self.tmp.cleanup()

    def components(self):
        return {"collection_per_accepted_attempt": {"status": "MEASURED", "seconds_upper_bound": 4.0},
                "training_per_update_at_admitted_recipe": {"status": "MEASURED",
                                                           "seconds_upper_bound": 0.07},
                "closed_loop_evaluation_per_home_reset": {"status": "MEASURED",
                                                          "seconds_upper_bound": 3.0},
                "dataset_preparation_seconds": {"status": "MEASURED_FROM_HISTORICAL_RECEIPTS",
                                                "seconds_total": 60.0}}

    def written(self, **overrides):
        certification = D.project_cost(self.components(), models=self.numbers["models"],
                                       updates=self.numbers["updates"],
                                       resets_per_model=self.numbers["resets_per_model"],
                                       planned_attempts=D.POOL_ATTEMPTS,
                                       overhead_fraction=self.numbers["overhead_fraction"],
                                       cap_hours=self.numbers["cap_hours"],
                                       preparation_seconds=60.0, probe_seconds=120.0)
        record = {"schema": "c-base-v2-cost-basis-measured-v1", "protocol": D.PROTOCOL,
                  "campaign_digest12": D.campaign_digest12()[0], "components": self.components(),
                  "probe_active_seconds": 120.0, "projection": certification["projection"],
                  "certification": {"certified": certification["certified"],
                                    "reasons": certification["reasons"]}}
        record.update(overrides)
        path = self.dir / f"cost_{abs(hash(json.dumps(overrides, sort_keys=True)))}.json"
        return write(path, record)

    def test_absent_cost_basis_refuses_certification(self):
        read = D.read_cost_basis(self.dir / "absent.json")
        self.assertFalse(read["exists"])
        self.assertFalse(read["certified"])
        self.assertIn("--cost-probe", read["reasons"][0])

    def test_a_measured_basis_certifies(self):
        path = self.written()
        read = D.read_cost_basis(path)
        self.assertTrue(read["certified"], read["reasons"])
        self.assertTrue(read["recompute_matches"])
        self.assertGreater(read["admitted_per_model_max_seconds"], 300)

    def test_a_tampered_projection_is_refused(self):
        """Break the thing under test: rewrite the hours, leave the raw seconds alone."""
        path = self.written()
        record = json.loads(path.read_text(encoding="utf-8"))
        record["projection"]["projected_active_hours_excluding_collection"] = 0.01
        record["projection"]["campaign_core_seconds"] = 36.0
        write(path, record)
        read = D.read_cost_basis(path)
        self.assertFalse(read["certified"])
        self.assertFalse(read["recompute_matches"])
        self.assertTrue(any("does not recompute" in item for item in read["reasons"]),
                        read["reasons"])

    def test_a_cost_basis_for_another_campaign_binding_is_refused(self):
        path = self.written(campaign_digest12="000000000000")
        read = D.read_cost_basis(path)
        self.assertFalse(read["certified"])
        self.assertTrue(any("different campaign binding" in item for item in read["reasons"]))

    def test_an_unmeasured_component_inside_the_file_propagates(self):
        components = self.components()
        components["collection_per_accepted_attempt"] = {"status": "NOT_MEASURED"}
        certification = D.project_cost(components, models=self.numbers["models"],
                                       updates=self.numbers["updates"],
                                       resets_per_model=self.numbers["resets_per_model"],
                                       planned_attempts=D.POOL_ATTEMPTS,
                                       overhead_fraction=self.numbers["overhead_fraction"],
                                       cap_hours=self.numbers["cap_hours"])
        path = write(self.dir / "unmeasured.json",
                     {"campaign_digest12": D.campaign_digest12()[0], "components": components,
                      "projection": certification["projection"],
                      "certification": {"certified": certification["certified"]}})
        read = D.read_cost_basis(path)
        self.assertFalse(read["certified"])
        self.assertFalse(read["recorded_certified"])


class TestEpisodeAccounting(unittest.TestCase):
    def test_categories_partition_the_plan_exactly(self):
        row = D.episode_partition(50, 48, 2, technical=False)
        self.assertTrue(row["sums_to_planned"])
        self.assertEqual(row["completed_eligible"], 48)
        self.assertEqual(row["incomplete_budget_or_pause"], 2)
        self.assertEqual(row["technical_failure_without_valid_outcome"], 0)
        self.assertEqual(row["not_started"], 0)

    def test_a_budget_stop_is_never_relabelled_as_a_policy_failure(self):
        """The plan forbids turning budget exhaustion into policy failures to shrink a denominator."""
        row = D.episode_partition(50, 40, 10, technical=False)
        self.assertEqual(row["technical_failure_without_valid_outcome"], 0)
        self.assertEqual(row["incomplete_budget_or_pause"], 10)
        self.assertEqual(sum(row[key] for key in ("completed_eligible",
                                                  "technical_failure_without_valid_outcome",
                                                  "incomplete_budget_or_pause", "not_started")), 50)

    def test_missing_jobs_stay_visible(self):
        row = D.episode_partition(50, 49, 0, technical=False)
        self.assertEqual(row["not_started"], 1)
        # a run that simply did not finish must never be counted as a policy failure either
        quiet = D.episode_partition(50, 40, 0, technical=False)
        self.assertEqual(quiet["technical_failure_without_valid_outcome"], 0)
        self.assertEqual(quiet["not_started"], 10)
        loud = D.episode_partition(50, 40, 0, technical=True)
        self.assertEqual(loud["technical_failure_without_valid_outcome"], 10)
        self.assertEqual(loud["not_started"], 0)


class TestBudgetPartialEvaluationIsNotComplete(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.original_lab = D.LAB
        D.LAB = self.dir

    def tearDown(self):
        D.LAB = self.original_lab
        self.tmp.cleanup()

    def make_run(self, *, status, done, total, episodes, partial_artifacts=0, elapsed=90.0):
        run = self.dir / "runs/evaluation/fixture_home_001"
        run.mkdir(parents=True, exist_ok=True)
        for index in range(episodes):
            (run / "episodes" / f"{index:03d}").mkdir(parents=True, exist_ok=True)
        for index in range(partial_artifacts):
            (run / f"budget_partial_{index:03d}.npz").write_bytes(b"partial")
        write(run / "progress.json", {"stage": "evaluate", "status": status, "done": done,
                                      "total": total, "elapsed_seconds": elapsed,
                                      "budget_seconds": 600})
        return "runs/evaluation/fixture_home_001"

    def test_complete_receipt_is_complete(self):
        run = self.make_run(status="COMPLETE", done=50, total=50, episodes=50)
        self.assertTrue(D.evaluation_receipt(run)["complete"])

    def test_budget_exhausted_run_is_not_complete(self):
        run = self.make_run(status="BUDGET_EXHAUSTED", done=48, total=50, episodes=48,
                            partial_artifacts=2)
        receipt = D.evaluation_receipt(run)
        self.assertFalse(receipt["complete"])
        self.assertEqual(receipt["status"], "BUDGET_EXHAUSTED")
        self.assertEqual(len(receipt["budget_partial_artifacts"]), 2)

    def test_a_budget_partial_artifact_invalidates_even_a_complete_looking_run(self):
        run = self.make_run(status="COMPLETE", done=50, total=50, episodes=50, partial_artifacts=1)
        self.assertFalse(D.evaluation_receipt(run)["complete"])

    def test_missing_receipt_is_never_an_implicit_pass(self):
        receipt = D.evaluation_receipt("runs/evaluation/does_not_exist")
        self.assertEqual(receipt["status"], "NO_RECEIPT")
        self.assertFalse(receipt["complete"])
        self.assertIsNone(receipt["budget_compliant"])

    def test_done_count_without_committed_directories_is_not_complete(self):
        run = self.make_run(status="COMPLETE", done=50, total=50, episodes=49)
        self.assertFalse(D.evaluation_receipt(run)["complete"])


class TestAnalysisGate(unittest.TestCase):
    def gate(self):
        return D.protocol_numbers()["gate"]

    def rows(self, candidate_a, candidate_b, control_a, control_b, *, verified=True, eligible=None,
             partial=0):
        of = 50
        eligible = of if eligible is None else eligible
        rows = []
        for model, arm, seed, successes in (
                ("RANDOM_INIT_seed886101", "RANDOM_INIT", 886101, control_a),
                ("PRETRAINED_INIT_seed886101", "PRETRAINED_INIT", 886101, candidate_a),
                ("RANDOM_INIT_seed886102", "RANDOM_INIT", 886102, control_b),
                ("PRETRAINED_INIT_seed886102", "PRETRAINED_INIT", 886102, candidate_b)):
            rows.append({"model": model, "arm": arm, "seed": seed, "successes": successes,
                         "verified_complete": verified,
                         "receipt_status": "COMPLETE" if verified else "BUDGET_EXHAUSTED",
                         "partition": D.episode_partition(of, eligible,
                                                          0 if verified else partial,
                                                          technical=False)})
        return rows

    def test_qualified_case(self):
        gate = D.analysis_gate(self.rows(12, 11, 0, 1), gate=self.gate(), arm_problems=[])
        self.assertEqual(gate["verdict"], "BASELINE_QUALIFIED")
        self.assertEqual(gate["scientific_verdict"], "POSITIVE_DEV")
        self.assertFalse(gate["technically_incomplete"])
        self.assertGreaterEqual(gate["mean_advantage_pp"], 10.0)

    def test_min_successes_boundary_is_ten_of_fifty(self):
        qualified = D.analysis_gate(self.rows(10, 10, 0, 0), gate=self.gate(), arm_problems=[])
        self.assertEqual(qualified["verdict"], "BASELINE_QUALIFIED")
        failing = D.analysis_gate(self.rows(10, 9, 0, 0), gate=self.gate(), arm_problems=[])
        self.assertEqual(failing["verdict"], "BASELINE_NOT_QUALIFIED_CLOSE_VERSION")
        self.assertFalse(failing["every_candidate_seed_meets_min_successes"])
        self.assertFalse(failing["technically_incomplete"],
                         "a real negative must not be relabelled as technical incompleteness")

    def test_mean_advantage_boundary_is_ten_pp(self):
        exact = D.analysis_gate(self.rows(25, 25, 20, 20), gate=self.gate(), arm_problems=[])
        self.assertEqual(exact["mean_advantage_pp"], 10.0)
        self.assertEqual(exact["verdict"], "BASELINE_QUALIFIED")
        short = D.analysis_gate(self.rows(24, 25, 20, 20), gate=self.gate(), arm_problems=[])
        self.assertLess(short["mean_advantage_pp"], 10.0)
        self.assertEqual(short["verdict"], "BASELINE_NOT_QUALIFIED_CLOSE_VERSION")
        self.assertEqual(short["scientific_verdict"], "NEGATIVE_VALID")

    def test_a_budget_partial_unit_must_not_produce_a_scientific_negative(self):
        """The zero-success candidate looks like a negative; the missing unit must veto the verdict."""
        rows = self.rows(0, 12, 0, 1, verified=True)
        rows[0]["verified_complete"] = False
        rows[0]["receipt_status"] = "BUDGET_EXHAUSTED"
        rows[0]["successes"] = 0
        rows[0]["partition"] = D.episode_partition(50, 30, 20, technical=False)
        gate = D.analysis_gate(rows, gate=self.gate(), arm_problems=[])
        self.assertEqual(gate["verdict"], "TECHNICALLY_INCOMPLETE")
        self.assertIsNone(gate["scientific_verdict"])
        self.assertTrue(gate["must_not_be_read_as_a_scientific_negative"])
        self.assertNotEqual(gate["verdict"], "BASELINE_NOT_QUALIFIED_CLOSE_VERSION")
        self.assertTrue(any("no complete verified evaluation receipt" in item
                            for item in gate["completeness_problems"]))

    def test_a_shrinking_denominator_is_caught(self):
        rows = self.rows(12, 12, 0, 0)
        rows[1]["partition"] = {"planned": 50, "completed_eligible": 40, "not_started": 0,
                               "technical_failure_without_valid_outcome": 0,
                               "incomplete_budget_or_pause": 0, "sums_to_planned": False}
        gate = D.analysis_gate(rows, gate=self.gate(), arm_problems=[])
        self.assertEqual(gate["verdict"], "TECHNICALLY_INCOMPLETE")
        self.assertTrue(any("do not sum" in item for item in gate["completeness_problems"]),
                        gate["completeness_problems"])

    def test_missing_model_record_is_incomplete_not_negative(self):
        gate = D.analysis_gate(self.rows(12, 12, 0, 0)[:3], gate=self.gate(), arm_problems=[])
        self.assertEqual(gate["verdict"], "TECHNICALLY_INCOMPLETE")
        self.assertTrue(any("3 of 4" in item for item in gate["completeness_problems"]))

    def test_arm_integrity_problems_veto_the_verdict(self):
        rows = self.rows(50, 50, 0, 0)
        gate = D.analysis_gate(rows, gate=self.gate(),
                               arm_problems=["seed 886101: both arms carry an identical visual "
                                             "backbone initialisation"])
        self.assertEqual(gate["verdict"], "TECHNICALLY_INCOMPLETE")
        self.assertTrue(any("single-factor integrity" in item for item in
                            gate["completeness_problems"]))

    def test_matched_control_pairing_is_by_seed(self):
        """A candidate paired against the wrong seed's control must be refused."""
        rows = self.rows(12, 12, 0, 0)
        rows[1]["seed"] = 999999                     # pretends to be another seed
        gate = D.analysis_gate(rows, gate=self.gate(), arm_problems=[])
        self.assertEqual(gate["verdict"], "TECHNICALLY_INCOMPLETE")


class TestStructuredRegistryAndFamilies(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "lab"
        self.original = (D.LAB, D.PROJECT, D.AUTHORED_CONFIGS)
        (self.dir / "datasets/historical_pool/").mkdir(parents=True)

    def tearDown(self):
        D.LAB, D.PROJECT, D.AUTHORED_CONFIGS = self.original
        self.tmp.cleanup()

    def harvest(self):
        return D.harvest_registry([("lab_dataset_bundles", self.dir, "datasets/*/bundle.json"),
                                   ("lab_expert_manifests", self.dir, "runs/expert/*/manifest.json"),
                                   ("lab_configs", self.dir, "configs/**/*.json")])

    def test_a_historical_seed_inside_the_new_pool_block_is_a_collision(self):
        write(self.dir / "datasets/historical_pool/bundle.json",
              bundle_document([attempt_row(D.POOL_SEED_BASE + 3),
                               attempt_row(D.POOL_SEED_BASE + 4)],
                              [episode_row(D.POOL_SEED_BASE + 3),
                               episode_row(D.POOL_SEED_BASE + 4)]))
        registry = self.harvest()
        self.assertEqual(registry["files_scanned"], 1)
        disjoint = D.family_disjointness(registry)
        self.assertFalse(disjoint["disjoint"])
        hit_seeds = {row["seed"] for row in disjoint["seed_plan_collisions"]}
        self.assertIn(D.POOL_SEED_BASE + 3, hit_seeds)

    def test_a_reused_physical_reset_collides_at_the_family_hash_level(self):
        """Renaming cannot create a new family: the group hash is the registry key."""
        shared_group = D.digest({"task": {"spec": {"task": "cube_place"}}, "seed": 1234})
        write(self.dir / "datasets/historical_pool/bundle.json",
              bundle_document([attempt_row(1234, group=shared_group)],
                              [episode_row(1234, group=shared_group)]))
        pool = self.dir / "datasets/c_base_v2_pool_20261001"
        write(pool / "bundle.json", bundle_document([attempt_row(9999, group=shared_group)],
                                                   [episode_row(9999, group=shared_group)]))
        registry = self.harvest()
        disjoint = D.family_disjointness(registry, pool_dataset=pool)
        self.assertFalse(disjoint["disjoint"])
        self.assertTrue(disjoint["pool_collisions"])

    def test_a_clean_new_block_is_disjoint_and_records_every_excluded_family(self):
        for offset in (0, 1, 2):
            write(self.dir / f"datasets/pool_{offset}/bundle.json",
                  bundle_document([attempt_row(700000 + offset)], [episode_row(700000 + offset)]))
        registry = self.harvest()
        disjoint = D.family_disjointness(registry)
        self.assertTrue(disjoint["disjoint"], disjoint["seed_plan_collisions"])
        self.assertEqual(disjoint["excluded_family_count"], 3)
        for row in disjoint["excluded_existing_families"]:
            self.assertIn("exposed", row["excluded_because"])

    def test_duplicate_attempt_seeds_inside_one_pool_are_caught(self):
        pool = self.dir / "datasets/c_base_v2_pool_20261001"
        write(pool / "bundle.json", bundle_document([attempt_row(800001), attempt_row(800001)],
                                                   [episode_row(800001, group="g1"),
                                                    episode_row(800001, group="g2")]))
        registry = self.harvest()
        disjoint = D.family_disjointness(registry, pool_dataset=pool)
        self.assertIn(800001, disjoint["pool_duplicate_attempt_seeds"])
        self.assertFalse(disjoint["disjoint"])

    def test_seed_cleanliness_uses_the_frozen_protocols_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            D.AUTHORED_CONFIGS = Path(tmp) / "authored.json"
            D.LAB, D.PROJECT = self.dir, self.dir
            registry = self.harvest()
            # the protocol rule is exercised by TestSeedAuthorshipResolution against controlled
            # collisions; leaving it None here let it scan the real configs/ directory, so these two
            # tests went red on any machine that has actually run S2
            clean = D.seed_cleanliness(registry, protocol_module=no_occupancy_collisions())
            self.assertTrue(clean["clean"], clean["collisions"])
            self.assertEqual(clean["planned_seed_count"], len(set(
                value for block in D.seed_blocks() for value in block["values"])))

    def test_self_authored_seed_hit_is_benign_only_while_the_hash_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            D.AUTHORED_CONFIGS = root / "authored.json"
            config = root / "configs/c_base_v2_random_init_seed886101_20261001.json"
            write(config, {"seed": 886101, "pretrained_backbone_weights": None})
            registry = D.harvest_registry([("lab_configs", root, "configs/**/*.json")])
            D.register_authored_config(config, "campaign training config")
            clean = D.seed_cleanliness(registry, protocol_module=no_occupancy_collisions())
            self.assertTrue(clean["clean"], clean["collisions"])
            self.assertTrue(clean["self_authored_hits"])
            # now tamper with the registered file: the exemption must disappear
            write(config, {"seed": 886101, "pretrained_backbone_weights": "SomethingElse"})
            registry = D.harvest_registry([("lab_configs", root, "configs/**/*.json")])
            clean = D.seed_cleanliness(registry, protocol_module=no_occupancy_collisions())
            self.assertFalse(clean["clean"])
            self.assertTrue(any("differ from the registered hash" in row["reason"]
                                for row in clean["collisions"]))

    def test_an_authored_config_cannot_be_moved_onto_a_foreign_seed(self):
        """The exemption is bound to the c_base_v2_ prefix, so it cannot launder any file."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            D.AUTHORED_CONFIGS = root / "authored.json"
            config = root / "configs/some_other_campaign.json"
            write(config, {"seed": 886101})
            D.register_authored_config(config, "attempted laundering")
            registry = D.harvest_registry([("lab_configs", root, "configs/**/*.json")])
            clean = D.seed_cleanliness(registry, protocol_module=None)
            self.assertFalse(clean["clean"])

    def test_a_foreign_config_using_a_campaign_seed_is_a_blocker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            D.LAB, D.PROJECT, D.AUTHORED_CONFIGS = root, root, root / "authored.json"
            write(root / "configs/other_campaign.json", {"seed": 886101})
            registry = D.harvest_registry([("lab_configs", root, "configs/**/*.json")])
            clean = D.seed_cleanliness(registry, protocol_module=None)
            self.assertFalse(clean["clean"])
            self.assertTrue(clean["blockers"])

    def test_a_fresh_pool_of_its_own_is_not_flagged_against_itself(self):
        """Guard against the two self-collision false positives in the disjointness proof.

        Once the pool exists it is itself part of the registry: its seeds and its family hashes
        must not come back as collisions against itself, or every real run would be marked
        finished-failed by the checker.
        """
        seeds = D.pool_seeds()
        attempts = [attempt_row(seed) for seed in seeds]
        episodes = [episode_row(seed) for seed in seeds]
        pool = self.dir / "datasets/c_base_v2_pool_20261001"
        write(pool / "bundle.json", bundle_document(attempts, episodes))
        write(self.dir / "runs/expert/c_base_v2_cohort_20261001_001/manifest.json",
              {"identity": {"purpose": "research", "reset_profile": "default",
                            "spec": {"task": "cube_place"}}, "seeds": seeds})
        registry = D.harvest_registry([
            ("lab_dataset_bundles", self.dir, "datasets/*/bundle.json"),
            ("lab_expert_manifests", self.dir, "runs/expert/*/manifest.json")])
        disjoint = D.family_disjointness(registry, pool_dataset=pool)
        self.assertEqual(disjoint["seed_plan_collisions"], [],
                         disjoint["seed_plan_collisions"][:3])
        self.assertEqual(disjoint["pool_collisions"], [], disjoint["pool_collisions"][:3])
        self.assertTrue(disjoint["disjoint"])
        self.assertEqual(disjoint["new_pool"]["accepted"], D.POOL_ATTEMPTS)

    def test_the_pool_still_collides_when_a_historical_seed_reappears(self):
        """The same fixture with one poisoned seed must go red, so the clean case is not vacuous."""
        seeds = D.pool_seeds()
        pool = self.dir / "datasets/c_base_v2_pool_20261001"
        write(pool / "bundle.json", bundle_document([attempt_row(seed) for seed in seeds],
                                                   [episode_row(seed) for seed in seeds]))
        write(self.dir / "datasets/historical_pool/bundle.json",
              bundle_document([attempt_row(seeds[7])], [episode_row(seeds[7],
                                                                    group="historical-group")]))
        registry = D.harvest_registry([("lab_dataset_bundles", self.dir, "datasets/*/bundle.json")])
        disjoint = D.family_disjointness(registry, pool_dataset=pool)
        self.assertFalse(disjoint["disjoint"])
        self.assertIn(seeds[7], [row["seed"] for row in disjoint["seed_plan_collisions"]])

    def test_registry_harvest_reports_its_denominator_and_survives_bad_json(self):
        write(self.dir / "configs/broken.json", {"ok": 1})
        (self.dir / "configs/broken.json").write_text("{ not json", encoding="utf-8")
        registry = self.harvest()
        self.assertEqual(registry["files_unreadable"], 1)
        self.assertEqual(registry["files_scanned"], 0)
        self.assertIn("files_skipped_over_size", registry)


class TestNoShortcutsTaken(unittest.TestCase):
    def setUp(self):
        self.source = DRIVER_PATH.read_text(encoding="utf-8")

    def test_the_driver_never_deletes_or_rewrites_historical_evidence(self):
        for forbidden in ("shutil.rmtree", "os.remove", "rmtree(", ".unlink(missing_ok"):
            self.assertNotIn(forbidden, self.source,
                             f"the driver must never delete evidence: {forbidden}")
        self.assertEqual(self.source.count(".unlink()"), 1,
                         "the only permitted unlink is releasing this driver's own pid lock")
        self.assertIn("def release_campaign_lock", self.source)

    def test_no_network_or_download_path_exists(self):
        for token in ("urllib", "requests", "hf_hub_download", "load_state_dict_from_url",
                      "torch.hub.download_url_to_file"):
            self.assertNotIn(token, self.source)
        self.assertIn('"HF_HUB_OFFLINE": "1"', self.source)
        self.assertIn('"HF_DATASETS_OFFLINE": "1"', self.source)

    def test_the_admitted_weight_file_is_verified_never_fetched(self):
        candidates = D.weight_file_candidates()
        self.assertTrue(candidates["verified"], candidates["candidates"])
        self.assertTrue(all(row.get("match") is not None for row in candidates["candidates"]))
        self.assertIn("never fetched implicitly", candidates["download_policy"])

    def test_stop_is_checked_at_every_launch_site(self):
        self.assertGreaterEqual(self.source.count("halt_on_stop()"), 8,
                                "every child launch site must consult the project STOP file")
        self.assertIn("def halt_on_stop", self.source)

    def test_the_cap_is_read_from_the_frozen_protocol_and_never_scaled(self):
        self.assertEqual(D.protocol_numbers()["cap_hours"], 2.0)
        self.assertIn("the cap is not enlarged", self.source)
        self.assertIn("no budget is enlarged to make a job fit", self.source)


class TestGatesHaltRatherThanProceed(unittest.TestCase):
    """Each halt path must refuse *and* launch nothing, with the reason in the printed verdict."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.originals = {key: getattr(D, key) for key in
                          ("LAB", "STOP", "COST_BASIS", "DATA_VERSION", "ARM_RECEIPTS",
                           "CAP_LEDGER", "AUTHORED_CONFIGS", "REPORT_DIR", "LOG_PATH", "PID_LOCK",
                           "run_cli")}
        D.STOP = self.dir / "STOP"
        D.COST_BASIS = self.dir / "COST_BASIS_MEASURED.json"
        D.DATA_VERSION = self.dir / "DATA_VERSION.json"
        D.ARM_RECEIPTS = self.dir / "ARMS_RECEIPT.json"
        D.CAP_LEDGER = self.dir / "CAP_LEDGER.json"
        D.AUTHORED_CONFIGS = self.dir / "AUTHORED_CONFIGS.json"
        D.REPORT_DIR = self.dir / "reports"
        D.LOG_PATH = self.dir / "campaign_log.jsonl"
        D.PID_LOCK = self.dir / ".runtime/c_base_competence_v2.pid"
        self.calls = []
        D.run_cli = self.fake_run_cli
        self.granted = {"granted": True, "path": "fixture", "sha256": "0" * 64,
                        "digest_bound": True, "digest12": D.campaign_digest12()[0]}

    def tearDown(self):
        for key, value in self.originals.items():
            setattr(D, key, value)
        self.tmp.cleanup()

    def fake_run_cli(self, args, **kwargs):
        self.calls.append([str(item) for item in args])
        return subprocess.CompletedProcess(args=list(args), returncode=1, stdout="",
                                          stderr="Blocked: another compute process is listed by "
                                                 "nvidia-smi")

    def test_dispatch_halts_at_prerequisites_without_launching_work(self):
        code = D.action_dispatch(["--dispatch"], authorization=self.granted)
        self.assertEqual(code, D.EXIT_BLOCKED)
        self.assertEqual(self.calls, [["preflight", "--render"]],
                         f"only the read-only GPU window probe may run, got {self.calls}")

    def test_train_refuses_without_a_certified_cost_basis(self):
        code = D.action_train([], authorization=self.granted, arm="RANDOM_INIT", seed=886101)
        self.assertEqual(code, D.EXIT_BLOCKED)
        self.assertEqual(self.calls, [])

    def test_evaluate_refuses_when_the_model_is_not_trained(self):
        write(D.COST_BASIS, {"campaign_digest12": D.campaign_digest12()[0]})
        code = D.action_evaluate([], authorization=self.granted, model_id="RANDOM_INIT_seed886101")
        self.assertIn(code, (D.EXIT_BLOCKED,))
        self.assertEqual(self.calls, [])

    def test_a_stop_file_pauses_every_dispatch_action(self):
        D.STOP.write_text("paused by the operator", encoding="utf-8")
        for action, kwargs in (("action_cost_probe", {}), ("action_collect", {}),
                               ("action_train", {"arm": "RANDOM_INIT", "seed": 886101}),
                               ("action_evaluate", {"model_id": "RANDOM_INIT_seed886101"}),
                               ("action_dispatch", {})):
            self.assertEqual(getattr(D, action)([], authorization=self.granted, **kwargs),
                             D.EXIT_PAUSED, action)
            self.assertEqual(self.calls, [], action)

    def test_a_missing_authorization_blocks_before_any_filesystem_work(self):
        state = D.authorization_state(self.dir / "absent-marker.json")
        self.assertFalse(state["granted"])
        self.assertEqual(D.action_dispatch([], authorization=state), D.EXIT_BLOCKED)
        self.assertEqual(D.action_collect([], authorization=state), D.EXIT_BLOCKED)
        self.assertEqual(self.calls, [])


class TestLedgerAndCap(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.original = (D.CAP_LEDGER, D.LAB)
        D.CAP_LEDGER = self.dir / "CAP_LEDGER.json"
        D.LAB = self.dir

    def tearDown(self):
        D.CAP_LEDGER, D.LAB = self.original
        self.tmp.cleanup()

    def test_ledger_accumulates_and_flags_overrun(self):
        D.write_cap_ledger_entry({"event": "trained", "model": "A", "active_seconds": 1000.0})
        D.write_cap_ledger_entry({"event": "trained", "model": "B", "active_seconds": 2000.0})
        ledger = json.loads(D.CAP_LEDGER.read_text(encoding="utf-8"))
        self.assertEqual(ledger["active_seconds_recorded"], 3000.0)
        self.assertFalse(ledger["exceeded"])
        D.write_cap_ledger_entry({"event": "trained", "model": "C", "active_seconds": 5000.0})
        ledger = json.loads(D.CAP_LEDGER.read_text(encoding="utf-8"))
        self.assertTrue(ledger["exceeded"])
        self.assertEqual(ledger["cap_seconds"], 7200.0)
        self.assertEqual(ledger["overrun_seconds"], 800.0,
                         "the overrun is recorded, never truncated away")

    def test_reentry_does_not_double_count_the_same_unit(self):
        for _ in range(3):
            D.write_cap_ledger_entry({"event": "trained", "model": "A", "active_seconds": 700.0})
        ledger = json.loads(D.CAP_LEDGER.read_text(encoding="utf-8"))
        self.assertEqual(ledger["active_seconds_recorded"], 700.0)
        self.assertEqual(len(ledger["entries"]), 1)

    def test_remaining_cap_projection_is_conservative(self):
        cost = {"projection": {"per_model_training_seconds": 700.0,
                               "per_model_evaluation_seconds": 150.0}}
        remaining = D.remaining_cap_seconds(cost)
        self.assertAlmostEqual(remaining, 7200.0 - 4 * 850.0, places=3)
        D.write_cap_ledger_entry({"event": "trained", "model": "RANDOM_INIT_seed886101",
                                  "active_seconds": 700.0})
        remaining = D.remaining_cap_seconds(cost)
        self.assertLess(remaining, 7200.0 - 4 * 850.0 + 700.0)

    def test_missing_projection_refuses_to_guess(self):
        self.assertIsNone(D.remaining_cap_seconds({"projection": {}}))


class TestAnalyseEndToEnd(unittest.TestCase):
    """Full analyse path on fixtures only: receipts in, decision + markdown out."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.originals = {key: getattr(D, key) for key in
                          ("LAB", "REPORT_DIR", "DECISION_JSON", "DECISION_MD", "ARM_RECEIPTS",
                           "COST_BASIS", "DATA_VERSION", "CAP_LEDGER", "LOG_PATH", "run_cli")}
        D.LAB = self.dir
        D.REPORT_DIR = self.dir / "reports"
        D.DECISION_JSON = D.REPORT_DIR / "S2_DECISION.json"
        D.DECISION_MD = D.REPORT_DIR / "S2_ANALYSIS.md"
        D.ARM_RECEIPTS = D.REPORT_DIR / "ARMS_RECEIPT.json"
        D.COST_BASIS = D.REPORT_DIR / "COST_BASIS_MEASURED.json"
        D.DATA_VERSION = D.REPORT_DIR / "DATA_VERSION.json"
        D.CAP_LEDGER = D.REPORT_DIR / "CAP_LEDGER.json"
        D.LOG_PATH = D.REPORT_DIR / "campaign_log.jsonl"
        self.reported = {}
        D.run_cli = self.fake_run_cli
        self.granted = {"granted": True, "path": "fixture", "sha256": "0" * 64,
                        "digest_bound": True, "digest12": D.campaign_digest12()[0]}
        pool_sha = "pool" + "0" * 58
        rows, weight = good_rows()
        for row in rows:
            row["dataset_sha256"] = pool_sha
            row["reference_sha256"] = weight["reference_sha256"]
        write(D.ARM_RECEIPTS, {"schema": "c-base-v2-arms-receipt-v1", "protocol": D.PROTOCOL,
                               "models": rows})
        write(D.DATA_VERSION, {"status": "QUALIFIED", "queue_id": D.POOL_QUEUE_ID, "attempted": 48,
                               "accepted": 41, "accepted_fraction": 0.854,
                               "distinct_base_families": 41, "bundle_sha256": pool_sha,
                               "split_counts": {"train": 33, "validation": 4, "test": 4},
                               "reason": None, "family_disjointness": {"excluded_family_count": 11,
                                                                      "disjoint": True}})
        self.certified_cost_basis(pool_sha)

    def tearDown(self):
        for key, value in self.originals.items():
            setattr(D, key, value)
        self.tmp.cleanup()

    def certified_cost_basis(self, pool_sha):
        components = {"collection_per_accepted_attempt": {"status": "MEASURED",
                                                          "seconds_upper_bound": 4.0},
                      "training_per_update_at_admitted_recipe": {"status": "MEASURED",
                                                                 "seconds_upper_bound": 0.07},
                      "closed_loop_evaluation_per_home_reset": {"status": "MEASURED",
                                                                "seconds_upper_bound": 3.0},
                      "dataset_preparation_seconds": {"status": "MEASURED_FROM_HISTORICAL_RECEIPTS",
                                                      "seconds_total": 60.0}}
        numbers = D.protocol_numbers()
        certification = D.project_cost(components, models=numbers["models"],
                                       updates=numbers["updates"],
                                       resets_per_model=numbers["resets_per_model"],
                                       planned_attempts=D.POOL_ATTEMPTS,
                                       overhead_fraction=numbers["overhead_fraction"],
                                       cap_hours=numbers["cap_hours"],
                                       preparation_seconds=60.0, probe_seconds=120.0)
        self.assertTrue(certification["certified"], certification["reasons"])
        write(D.COST_BASIS, {"campaign_digest12": D.campaign_digest12()[0],
                             "components": components, "probe_active_seconds": 120.0,
                             "projection": certification["projection"],
                             "certification": {"certified": True,
                                               "reasons": certification["reasons"]}})

    def fake_run_cli(self, args, **kwargs):
        argv = [str(item) for item in args]
        if argv[:1] != ["evaluation-report"]:
            raise AssertionError(f"analyse must launch only read-only reports, got {argv}")
        run = argv[argv.index("--run") + 1]
        if run not in self.reported:
            raise AssertionError(f"analyse read an evaluation run outside the unit table: {run}")
        info = self.reported[run]
        payload = {"run": run, "purpose": "research", "planned": 50,
                   "completed": info["completed"], "complete": info["completed"] == 50,
                   "conditions": {"home": {"count": info["count"], "successes": info["successes"],
                                           "policy_failures": info["count"] - info["successes"]}},
                   "paired_vs_home": {}}
        return subprocess.CompletedProcess(args=argv, returncode=0,
                                           stdout=json.dumps(payload, indent=1), stderr="")

    def set_successes(self, by_model):
        by_run = {unit["eval_run"]: unit["id"] for unit in D.units()}
        for run, info in self.reported.items():
            model = by_run[run]
            if model in by_model:
                info["successes"] = by_model[model]

    def build_unit_receipts(self, budget_partial=None):
        """Create the training + evaluation receipts analyse reads (COMPLETE unless asked)."""
        self.reported = {}
        budget_partial = budget_partial or {}
        for unit in D.units():
            train = self.dir / unit["train_run"]
            write(train / "manifest.json", {"identity": {"training": {"seed": unit["seed"]}},
                                            "identity_hash": "x"})
            write(train / "progress.json", {"stage": "train", "status": "COMPLETE", "done": 10000,
                                            "total": 10000, "elapsed_seconds": 700.0,
                                            "budget_seconds": 1415})
            (train / "checkpoints/step_010000").mkdir(parents=True, exist_ok=True)
            eval_dir = self.dir / unit["eval_run"]
            for index in range(50):
                (eval_dir / "episodes" / f"{index:03d}").mkdir(parents=True, exist_ok=True)
            partial = budget_partial.get(unit["id"])
            if partial:
                status, done = "BUDGET_EXHAUSTED", 50 - partial
                (eval_dir / f"budget_partial_{done:03d}.npz").write_bytes(b"partial")
                for index in range(done, 50):
                    shutil.rmtree(eval_dir / "episodes" / f"{index:03d}")
            else:
                status, done = "COMPLETE", 50
            write(eval_dir / "manifest.json", {"identity": {"purpose": "research"}})
            write(eval_dir / "progress.json", {"stage": "evaluate", "status": status, "done": done,
                                               "total": 50, "elapsed_seconds": 150.0,
                                               "budget_seconds": 900})
            self.reported[unit["eval_run"]] = {"count": done, "completed": done, "successes": 0}

    def test_a_positive_campaign_writes_the_frozen_verdict_and_the_markdown(self):
        self.build_unit_receipts()
        self.set_successes({"RANDOM_INIT_seed886101": 0, "PRETRAINED_INIT_seed886101": 12,
                            "RANDOM_INIT_seed886102": 1, "PRETRAINED_INIT_seed886102": 14})
        code = D.action_analyse([], authorization=self.granted)
        self.assertEqual(code, D.EXIT_OK)
        decision = json.loads(D.DECISION_JSON.read_text(encoding="utf-8"))
        self.assertEqual(decision["verdict"], "BASELINE_QUALIFIED")
        self.assertEqual(decision["candidate_mean_pp"], 26.0)
        self.assertEqual(decision["control_mean_pp"], 1.0)
        self.assertEqual(decision["mean_advantage_pp"], 25.0)
        self.assertEqual(decision["planned_episodes"], 200)
        self.assertEqual(decision["observed_eligible_episodes"], 200)
        markdown = D.DECISION_MD.read_text(encoding="utf-8")
        self.assertIn("BASELINE_QUALIFIED", markdown)
        self.assertIn("pretrained_backbone_weights", markdown)
        self.assertIn("batch size (inherited 4", markdown)

    def test_a_negative_campaign_is_a_real_negative_not_a_technical_one(self):
        self.build_unit_receipts()
        self.set_successes({"RANDOM_INIT_seed886101": 3, "PRETRAINED_INIT_seed886101": 4,
                            "RANDOM_INIT_seed886102": 2, "PRETRAINED_INIT_seed886102": 5})
        code = D.action_analyse([], authorization=self.granted)
        self.assertEqual(code, D.EXIT_OK)
        decision = json.loads(D.DECISION_JSON.read_text(encoding="utf-8"))
        self.assertEqual(decision["verdict"], "BASELINE_NOT_QUALIFIED_CLOSE_VERSION")
        self.assertEqual(decision["scientific_status"], "NEGATIVE_VALID")
        self.assertFalse(decision["technically_incomplete"])
        self.assertFalse(decision["must_not_be_read_as_a_scientific_negative"])

    def test_a_budget_partial_unit_writes_technical_incompleteness_not_a_negative(self):
        self.build_unit_receipts(budget_partial={"PRETRAINED_INIT_seed886102": 3})
        self.set_successes({"RANDOM_INIT_seed886101": 0, "PRETRAINED_INIT_seed886101": 20})
        code = D.action_analyse([], authorization=self.granted)
        self.assertEqual(code, D.EXIT_FAILED)
        decision = json.loads(D.DECISION_JSON.read_text(encoding="utf-8"))
        self.assertEqual(decision["verdict"], "TECHNICALLY_INCOMPLETE")
        self.assertIsNone(decision["scientific_status"])
        self.assertTrue(decision["must_not_be_read_as_a_scientific_negative"])
        self.assertNotIn("BASELINE_NOT_QUALIFIED_CLOSE_VERSION",
                         json.dumps({"verdict": decision["verdict"]}))
        markdown = D.DECISION_MD.read_text(encoding="utf-8")
        self.assertIn("not a scientific negative", markdown)

    def test_reentry_recomputes_from_the_same_receipts(self):
        """Idempotent analysis: the same receipts give the same verdict, with no new run."""
        self.build_unit_receipts()
        self.set_successes({"RANDOM_INIT_seed886101": 0, "PRETRAINED_INIT_seed886101": 12,
                            "RANDOM_INIT_seed886102": 0, "PRETRAINED_INIT_seed886102": 12})
        self.assertEqual(D.action_analyse([], authorization=self.granted), D.EXIT_OK)
        first = json.loads(D.DECISION_JSON.read_text(encoding="utf-8"))
        self.assertEqual(D.action_analyse([], authorization=self.granted), D.EXIT_OK)
        second = json.loads(D.DECISION_JSON.read_text(encoding="utf-8"))
        for key in ("verdict", "mean_advantage_pp", "candidate_mean_pp", "control_mean_pp",
                    "planned_episodes", "campaign_digest12"):
            self.assertEqual(first[key], second[key], key)
        self.assertEqual(first["verdict"], "BASELINE_QUALIFIED")
        self.assertGreaterEqual(len(self.reported), 4)


class TestPoolIdentityIsSatisfiableAndStrict(unittest.TestCase):
    """The trained-model pool check compared two different definitions of one file.

    ``DATA_VERSION`` stores the bundle's payload digest; a training manifest stores the digest of the
    bundle's file bytes.  The first version compared those two, so it could never succeed: tonight it
    rejected a model that had legitimately trained 10,000 updates on the qualified 48/48 pool.  These
    tests keep the check strict again while making it possible to pass, and the last one is the
    positive control proving the two digests genuinely differ for the same file.
    """

    def setUp(self):
        self.d = D
        self.tmp = Path(tempfile.mkdtemp())

    def _pool(self, name="pool", seed=1):
        attempts, episodes = [attempt_row(seed)], [episode_row(seed)]
        document = bundle_document(attempts, episodes)
        directory = self.tmp / name
        directory.mkdir(parents=True)
        write(directory / "bundle.json", document)
        return str(directory), document

    def test_a_self_consistent_bundle_yields_the_digest_the_campaign_records(self):
        path, document = self._pool()
        self.assertEqual(self.d.pool_identity(path), document["sha256"])

    def test_a_different_pool_does_not_satisfy_the_qualified_record(self):
        good, document = self._pool("qualified", seed=1)
        other, _ = self._pool("other", seed=2)
        self.assertNotEqual(self.d.pool_identity(other), document["sha256"],
                            "a swapped pool must still fail the check; widening it to pass was not "
                            "the point of the fix")

    def test_a_bundle_whose_payload_no_longer_matches_its_declaration_is_refused(self):
        path, document = self._pool()
        tampered = {"payload": {"schema": 1, "episodes": []}, "sha256": document["sha256"]}
        write(Path(path) / "bundle.json", tampered)
        self.assertIsNone(self.d.pool_identity(path))

    def test_absent_dataset_or_bundle_is_refused_not_assumed(self):
        self.assertIsNone(self.d.pool_identity(None))
        self.assertIsNone(self.d.pool_identity(str(self.tmp / "never-created")))

    def test_the_two_digest_definitions_differ_for_one_file(self):
        """Why the old comparison was unsatisfiable - asserted, not narrated."""
        path, document = self._pool()
        file_digest = self.d.sha256_file(Path(path) / "bundle.json")
        self.assertNotEqual(file_digest, document["sha256"],
                            "if these ever agree the fixture stopped representing a real bundle")


class TestSeedAuthorshipResolution(unittest.TestCase):
    """The campaign's own configs must not collide with itself, and must still be auditable.

    ``seed_occupancy_check()`` reports a hit as ``<file>.json.<key>`` - the trailing ``.seed`` is the
    name of the key that held the seed, not a marker file - while the authored registry is keyed by the
    project-relative config path, and the chain runs this driver with cwd inside the lab so the report
    can arrive either relative or absolute.  Compared verbatim, every config the campaign wrote looked
    like foreign occupancy and no second dispatch was possible.  These tests use the campaign's own
    registered configs from disk as the positive control, and cover the ways a resolution could be too
    permissive: unregistered, and not a config path at all.
    """

    class Rule:
        def __init__(self, collisions):
            self._collisions = collisions

        def seed_occupancy_check(self):
            return {"collisions": self._collisions}

    def setUp(self):
        self.registry = D.harvest_registry()
        record, self.authored = D.authored_config_index()
        self.registered = [row["path"] for row in record.get("files", [])
                           if row["path"].startswith(
                               f"extensions/manipulation_lab/configs/{D.TAG}_")]

    def test_the_campaigns_own_registered_configs_are_not_collisions(self):
        self.assertTrue(self.registered, "needs at least one config authored by this campaign on disk")
        collisions = [{"seed": 886101, "path": str(D.PROJECT / rel) + ".seed"}
                      for rel in self.registered]
        clean = D.seed_cleanliness(self.registry, protocol_module=self.Rule(collisions))
        self.assertTrue(clean["clean"], clean["collisions"])
        # the campaign's own scan contributes further self-authored entries, so assert containment of
        # what was injected rather than an exact count of everything recognised
        recognised = {item.get("resolved_config") for item in clean["self_authored_hits"]}
        for rel in self.registered:
            self.assertIn(rel, recognised,
                          f"{rel} is registered and hash-matched yet was not recognised as self-authored")

    def test_relative_reports_resolve_the_same_as_absolute_ones(self):
        self.assertTrue(self.registered, "needs a campaign config on disk")
        rel = self.registered[0]
        absolute = D.seed_cleanliness(self.registry,
                                      protocol_module=self.Rule(
                                          [{"seed": 886101, "path": str(D.PROJECT / rel) + ".seed"}]))
        relative_form = D.seed_cleanliness(
            self.registry, protocol_module=self.Rule([{"seed": 886101, "path": rel + ".seed"}]))
        self.assertEqual(absolute["clean"], relative_form["clean"])
        self.assertTrue(relative_form["clean"], relative_form["collisions"])

    def test_an_unregistered_config_is_never_laundered_as_self_authored(self):
        entry, resolved = D.authored_entry_for_reported_path(
            self.authored, str(D.PROJECT / "extensions/manipulation_lab/configs"
                               / "c_base_v2_someone_elses_seed999999.json") + ".seed")
        self.assertIsNone(entry)
        self.assertEqual(resolved, "extensions/manipulation_lab/configs/c_base_v2_someone_elses_seed999999.json")

    def test_a_report_without_a_json_boundary_resolves_to_nothing(self):
        self.assertEqual(D.authored_entry_for_reported_path(self.authored, "run_manifest.seed"),
                         (None, None))

    def test_the_registered_hash_binding_is_what_makes_benign_not_blind(self):
        """A registry entry whose bytes no longer match must collide again."""
        self.assertTrue(self.registered, "needs a campaign config on disk")
        record, authored = D.authored_config_index()
        tampered = {key: dict(value, matches=False) for key, value in authored.items()}
        collisions = [{"seed": 886101, "path": str(D.PROJECT / self.registered[0]) + ".seed"}]
        with mock.patch.object(D, "authored_config_index", return_value=(record, tampered)):
            clean = D.seed_cleanliness(self.registry, protocol_module=self.Rule(collisions))
        self.assertFalse(clean["clean"],
                         "the hash check is the difference between recognising authorship and trusting "
                         "any path that happens to be listed")


class TestInitialisationEvidenceSource(unittest.TestCase):
    """The single-factor guard has to read the initialisation, not the trained checkpoint.

    Reading `checkpoints/step_010000` and demanding its conv1 equal the pretrained reference is
    unsatisfiable for any model that trained at all: it voided a completed S2 campaign whose arms were
    in fact correctly initialised.  These tests pin both the call site and the discrimination, using the
    campaign's own committed checkpoints read-only where they exist on this machine.
    """

    runs = sorted((LAB / "runs" / "training").glob("c_base_v2_pretrained_init_seed*_001"))

    def test_the_evidence_is_taken_from_the_initial_checkpoint_not_the_final_one(self):
        source = DRIVER_PATH.read_text(encoding="utf-8")
        self.assertIn('init_checkpoint = f"{train_run}/checkpoints/step_000000"', source)
        self.assertIn("extract_initialisation_evidence(init_checkpoint)", source)
        # a call passing the FINAL checkpoint; the definition's parameter is itself named `checkpoint`,
        # so the search has to exclude the def line rather than the whole file
        calls = re.findall(r'(?m)^\s*(?<!def )extract_initialisation_evidence\(\s*checkpoint\s*\)',
                           source)
        self.assertEqual(calls, [],
                         "the evidence moved back to the final checkpoint: conv1 there has been "
                         "trained and can never equal the pretrained reference")

    @unittest.skipUnless(runs, "needs S2 campaign checkpoints on this machine (read-only)")
    def test_step_zero_matches_the_reference_and_the_final_step_does_not(self):
        initial = [D.extract_initialisation_evidence(
            f"{(LAB / 'runs' / 'training' / run.name).relative_to(LAB).as_posix()}/checkpoints/step_000000")
            for run in self.runs]
        final = [D.extract_initialisation_evidence(
            f"{(LAB / 'runs' / 'training' / run.name).relative_to(LAB).as_posix()}/checkpoints/step_010000")
            for run in self.runs]
        for row in initial:
            self.assertIsNone(row.get("error"), row.get("error"))
            self.assertTrue(row["conv1_equals_reference"],
                            "a committed initialisation that does not match the reference means the "
                            "pretrained arm really did fall back")
        for row in final:
            self.assertIsNone(row.get("error"), row.get("error"))
            self.assertFalse(row["conv1_equals_reference"],
                             "the trained conv1 should not equal the reference; if it did, the old "
                             "final-checkpoint reading would not have been unsatisfiable")


if __name__ == "__main__":
    unittest.main(verbosity=2)
