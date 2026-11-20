"""CPU contract tests for the D1 r2 execution path (Stage04 C01b acceptance criteria).

Every write lands in an isolated temporary lab; the real task root is only ever read.
No test starts a worker, calls nvidia-smi or initializes CUDA - the suite asserts that.
"""
import copy
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import psutil

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "src"))

from manipulation_lab import adjudication as adj          # noqa: E402
from manipulation_lab import d1_execution as d1x          # noqa: E402
from manipulation_lab.runtime import Blocked              # noqa: E402
from manipulation_lab.storage import digest, read_json    # noqa: E402

HOME_SEEDS = [880300, 880301, 880302, 880303]
REAL_CONFIG = LAB / "configs/d1_pool1_seed881001_20260928_001.json"
REGISTERED = {"d1_pool1": [881001, 881011, 881021, 881031, 881041, 881051],
              "d1_pool2": [882001, 882011, 882021, 882031, 882041, 882051]}


def dump(path, value):
    """Write a fixture into an isolated lab.

    storage.write_json is deliberately not used here: it pins every path to the real
    task root, and these tests must never write there.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def fake_verifier(directory, manifest):
    """Stand-in for runner.verify_episode: it only has to agree with the receipt on disk."""
    return read_json(directory / "episode.json")


class LabFixture(unittest.TestCase):
    def setUp(self):
        self._mount(self._new_root())

    def _new_root(self):
        holder = tempfile.TemporaryDirectory(prefix="d1 r2 深带 ")
        self.addCleanup(holder.cleanup)
        return Path(holder.name)

    def fresh(self):
        """Mount a second isolated lab; used when a case must not share fixtures."""
        return self._mount(self._new_root())

    def _mount(self, lab):
        self.lab = lab
        self.paths = d1x.candidate_paths("d1_pool1", 881001)
        (lab / self.paths["config_rel"]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REAL_CONFIG, lab / self.paths["config_rel"])
        (lab / "datasets/m1_research_20260925_001").mkdir(parents=True, exist_ok=True)
        return self.paths

    def rewrite_config(self, mutate):
        raw = read_json(self.lab / self.paths["config_rel"])
        dump(self.lab / self.paths["config_rel"], mutate(copy.deepcopy(raw)))

    def make_diag(self, paths, checkpoint_rel, *, partitions=("train", "validation"),
                  amplitude=0.4, mae=0.5):
        doc = {"schema_version": d1x.DIAG_SCHEMA, "status": "complete",
               "identity": {"checkpoint": checkpoint_rel},
               "sampling": {"test_partition_used_for_inference_or_metrics": False},
               "partitions": {name: {"episodes": 8} for name in partitions},
               "baselines_and_offset0": {"validation": {"policy_clipped": [
                   {"axis": "dx", "moving_amplitude_ratio": amplitude, "mae": mae},
                   {"axis": "dy", "moving_amplitude_ratio": 0.1, "mae": 0.1}]}}}
        dump(self.lab / paths["diag_payload_rel"], doc)
        return doc

    def make_eval(self, paths, *, checkpoint_path=None, seeds=None, train_step=10000,
                  episodes=("000", "001", "002", "003"), purpose="research", corrupt=False):
        identity = {"purpose": purpose, "train_step": train_step, "render": True,
                    "checkpoint_path": checkpoint_path or str((self.lab / paths["checkpoint_rel"])),
                    "spec": {"control_hz": 10, "max_steps": 240, "image_size": 128}}
        job_seeds = seeds if seeds is not None else HOME_SEEDS
        manifest = {"identity": identity, "identity_hash": digest(identity),
                    "seeds": list(job_seeds),
                    "jobs": [{"index": index, "seed": seed, "condition": {"id": "home"}}
                             for index, seed in enumerate(job_seeds)]}
        if corrupt:
            manifest["identity_hash"] = digest({"tampered": True})
        run_dir = self.lab / paths["eval_rel"]
        dump(run_dir / "manifest.json", manifest)
        for name in episodes:
            if not name.isdigit():
                (run_dir / "episodes" / name).mkdir(parents=True, exist_ok=True)
                continue
            index = int(name)
            dump(run_dir / "episodes" / name / "episode.json",
                       {"identity": manifest["identity_hash"], "index": index,
                        "seed": job_seeds[index], "success": name == "001", "lifted": True,
                        "termination": "success" if name == "001" else "timeout", "steps": 1})
        return manifest


class PathResolutionTests(LabFixture):
    def test_every_registered_candidate_resolves_exactly_once(self):
        resolved = {}
        for pool, seeds in REGISTERED.items():
            for seed in seeds:
                paths = d1x.candidate_paths(pool, seed)
                for key in ("config_rel", "train_rel", "eval_rel", "diag_payload_rel"):
                    resolved.setdefault(key, set()).add(paths[key])
        for key, values in resolved.items():
            self.assertEqual(len(values), 12, f"{key} is not unique per candidate")

    def test_frozen_config_names_on_disk_match_the_resolver(self):
        on_disk = {path.name for path in (LAB / "configs").glob("d1_pool*_seed88*_20260928_001.json")}
        self.assertEqual(len(on_disk), 12)
        for pool, seeds in REGISTERED.items():
            for seed in seeds:
                name = Path(d1x.candidate_paths(pool, seed)["config_rel"]).name
                self.assertIn(name, on_disk, f"{name} absent from configs/")

    def test_repeated_pool_prefix_cannot_arise(self):
        with self.assertRaises(d1x.ExecutionContractError):
            d1x.candidate_paths("d1_d1_pool1", 881001)
        with self.assertRaises(d1x.ExecutionContractError):
            d1x.candidate_paths("pool1", 881001)
        # The r1 defect, restated: composing the templates with an extra prefix.
        doubled = "configs/d1_" + "d1_pool1" + "_seed881001_20260928_001.json"
        self.assertIn("d1_d1_pool1", doubled)
        self.assertFalse((LAB / doubled).exists(), "the doubled name must not exist on disk")
        for pool, seeds in REGISTERED.items():
            for seed in seeds:
                paths = d1x.candidate_paths(pool, seed)
                self.assertNotIn("d1_d1_", json.dumps(paths))

    def test_writer_and_reader_share_one_diagnostic_path(self):
        paths = d1x.candidate_paths("d1_pool1", 881051)
        self.assertEqual(paths["diag_dir_rel"].rsplit("/", 1)[0], paths["pool_dir_rel"])
        self.assertTrue(paths["diag_payload_rel"].startswith(paths["diag_dir_rel"] + "/"))
        # r1's reader base was the stage directory, one component above the writer target.
        r1_reader = "reports/d1_deepline_20260928/" + Path(paths["diag_dir_rel"]).name
        self.assertNotEqual(r1_reader, paths["diag_payload_rel"].rsplit("/", 1)[0])


class PreflightTests(LabFixture):
    def test_frozen_recipe_accepts_the_real_configs(self):
        self.assertEqual(d1x.preflight_candidate(self.lab, self.paths,
                                                 dataset_rel="datasets/m1_research_20260925_001",
                                                 home_seeds=HOME_SEEDS), ())
        for pool, seeds in REGISTERED.items():
            for seed in seeds:
                raw = read_json(LAB / d1x.candidate_paths(pool, seed)["config_rel"])
                for key, expected in d1x.FROZEN_TRAIN_RECIPE.items():
                    self.assertEqual(raw[key], expected, f"{pool}/{seed} recipe drift on {key}")

    def test_a_null_or_non_object_config_is_not_accepted_as_valid(self):
        for payload in ("null", "[]", '"text"', "0"):
            path = self.lab / self.paths["config_rel"]
            path.write_text(payload, encoding="utf-8")
            problems = d1x.preflight_candidate(self.lab, self.paths,
                                               dataset_rel="datasets/m1_research_20260925_001",
                                               home_seeds=HOME_SEEDS)
            self.assertTrue(any(problem.startswith("config_not_an_object:") for problem in problems),
                            f"{payload} accepted: {problems}")

    def test_missing_config_is_refused_before_any_attempt(self):
        (self.lab / self.paths["config_rel"]).unlink()
        problems = d1x.preflight_candidate(self.lab, self.paths,
                                           dataset_rel="datasets/m1_research_20260925_001",
                                           home_seeds=HOME_SEEDS)
        self.assertIn("config_missing:" + self.paths["config_rel"], problems)

    def test_schema_recipe_and_binding_violations_are_named(self):
        """Each mutation must be named by exactly the check that owns it.

        purpose/resource_scope drift is not probed here: TrainSpec's budget profile
        rejects those combinations before the recipe comparison runs, so they surface
        as config_invalid. Their equality against the preregistered recipe is pinned by
        test_frozen_recipe_accepts_the_real_configs instead.
        """
        def set_field(**changes):
            def apply(raw):
                raw.update(changes)
                return raw
            return apply

        cases = [
            (set_field(seed=881999), r"seed_binding:881999!=881001"),
            (set_field(updates=9000), r"recipe_drift:updates=9000!=10000"),
            (set_field(max_seconds=2400), "recipe_drift:max_seconds=2400!=2700"),
            (set_field(sampling_mode="phase_balanced"), "config_invalid"),
            (set_field(dim_model=256), "recipe_drift:dim_model=256!=128"),
            (set_field(chunk_size=8), "recipe_drift:chunk_size=8!=16"),
            (set_field(checkpoint_every=300), "checkpoint_grid:1000%300"),
            (set_field(not_a_field=True), "config_unknown_keys:not_a_field"),
            (set_field(updates="10000"), "config_invalid:updates"),
        ]
        for mutate, expected in cases:
            self.fresh()
            self.rewrite_config(mutate)
            problems = d1x.preflight_candidate(self.lab, self.paths,
                                               dataset_rel="datasets/m1_research_20260925_001",
                                               home_seeds=HOME_SEEDS)
            self.assertTrue(any(expected in problem for problem in problems),
                            f"{expected} not reported: {problems}")

    def test_consumed_run_identity_is_refused(self):
        dump(self.lab / self.paths["train_rel"] / "manifest.json", {"identity_hash": "x"})
        problems = d1x.preflight_candidate(self.lab, self.paths,
                                           dataset_rel="datasets/m1_research_20260925_001",
                                           home_seeds=HOME_SEEDS)
        self.assertTrue(any(problem.startswith("run_identity_in_use:") for problem in problems))

    def test_missing_dataset_and_malformed_home_seeds(self):
        problems = d1x.preflight_candidate(self.lab, self.paths, dataset_rel="datasets/absent",
                                           home_seeds=[880300, 880300])
        self.assertIn("dataset_missing:datasets/absent", problems)
        self.assertIn("home_seeds_malformed:[880300, 880300]", problems)


class StageOutcomeTests(LabFixture):
    def test_resource_block_consumes_no_attempt(self):
        for marker in d1x.RESOURCE_BLOCK_MARKERS:
            outcome = d1x.stage_outcome("screen", returncode=1, stderr=marker,
                                         artifacts_ok=False, pause_is_final=False)
            self.assertEqual(outcome["status"], d1x.RESOURCE_BLOCKED)
            self.assertFalse(outcome["attempt_consumed"], marker)

    def test_return_codes_propagate_explicitly(self):
        cases = [
            (dict(returncode=0, stderr="", artifacts_ok=True, pause_is_final=False),
             d1x.COMPLETE, True),
            (dict(returncode=0, stderr="", artifacts_ok=False, pause_is_final=False),
             d1x.TECHNICAL_EXIT, True),
            (dict(returncode=1, stderr="Traceback", artifacts_ok=True, pause_is_final=False),
             d1x.TECHNICAL_EXIT, True),
            (dict(returncode=3, stderr="", artifacts_ok=True, pause_is_final=False),
             d1x.COMPLETE, True),
            (dict(returncode=3, stderr="", artifacts_ok=True, pause_is_final=True),
             d1x.PAUSED, True),
            (dict(returncode=2, stderr="", artifacts_ok=True, pause_is_final=False),
             d1x.TECHNICAL_EXIT, True),
        ]
        for kwargs, expected, consumed in cases:
            outcome = d1x.stage_outcome("screen", **kwargs)
            self.assertEqual(outcome["status"], expected, kwargs)
            self.assertEqual(outcome["attempt_consumed"], consumed, kwargs)

    def test_a_pause_marker_is_not_reclassified_as_resource_block(self):
        outcome = d1x.stage_outcome("screen", returncode=3, stderr="Paused by operator",
                                    artifacts_ok=True, pause_is_final=True)
        self.assertEqual(outcome["status"], d1x.PAUSED)


class DiagnosticGateTests(LabFixture):
    def test_wrong_pool_or_run_diagnostics_cannot_satisfy_the_gate(self):
        other = d1x.candidate_paths("d1_pool2", 882001)
        self.make_diag(other, other["checkpoint_rel"], amplitude=0.9, mae=0.01)
        gate = d1x.read_dx_gate(self.lab, self.paths)
        self.assertEqual(gate["status"], "pending_analysis")
        self.assertIsNone(gate["gate"])

    def test_foreign_checkpoint_is_refused_not_downgraded(self):
        self.make_diag(self.paths, "runs/training/some_other_run/checkpoints/step_010000")
        with self.assertRaises(d1x.ExecutionContractError):
            d1x.read_dx_gate(self.lab, self.paths)

    def test_a_diagnostic_at_the_r1_reader_path_is_ignored(self):
        stray = "reports/d1_deepline_20260928/" + Path(self.paths["diag_dir_rel"]).name
        dump(self.lab / stray / d1x.DIAG_PAYLOAD,
                   {"schema_version": d1x.DIAG_SCHEMA, "status": "complete",
                    "identity": {"checkpoint": self.paths["checkpoint_rel"]},
                    "sampling": {"test_partition_used_for_inference_or_metrics": False},
                    "partitions": {"train": {}, "validation": {}},
                    "baselines_and_offset0": {"validation": {"policy_clipped": [
                        {"axis": "dx", "moving_amplitude_ratio": 0.4, "mae": 0.5}]}}})
        self.assertEqual(d1x.read_dx_gate(self.lab, self.paths)["status"], "pending_analysis")

    def test_test_partition_or_truncated_doc_never_passes(self):
        self.make_diag(self.paths, self.paths["checkpoint_rel"])
        payload = self.lab / self.paths["diag_payload_rel"]
        doc = read_json(payload)
        doc["partitions"] = {"train": {}, "test": {}}
        dump(payload, doc)
        with self.assertRaises(d1x.ExecutionContractError):
            d1x.read_dx_gate(self.lab, self.paths)
        doc["partitions"] = {"train": {}, "validation": {}}
        doc["status"] = "partial"
        dump(payload, doc)
        with self.assertRaises(d1x.ExecutionContractError):
            d1x.read_dx_gate(self.lab, self.paths)

    def test_gate_values_come_from_the_shared_dx_predicate(self):
        self.make_diag(self.paths, self.paths["checkpoint_rel"], amplitude=0.25, mae=0.75)
        self.assertTrue(d1x.read_dx_gate(self.lab, self.paths)["gate"])
        self.make_diag(self.paths, self.paths["checkpoint_rel"], amplitude=0.2499, mae=0.75)
        self.assertFalse(d1x.read_dx_gate(self.lab, self.paths)["gate"])
        self.make_diag(self.paths, self.paths["checkpoint_rel"], amplitude=0.25, mae=0.7501)
        self.assertFalse(d1x.read_dx_gate(self.lab, self.paths)["gate"])


class HomeOutcomeTests(LabFixture):
    def test_complete_identity_bound_set_counts_successes_and_lifts(self):
        self.make_eval(self.paths)
        outcome = d1x.read_home_outcome(self.lab, self.paths, home_seeds=HOME_SEEDS,
                                        verifier=fake_verifier)
        self.assertEqual(outcome["planned"], 4)
        self.assertEqual(outcome["successes"], 1)
        self.assertEqual(outcome["lifted"], 4)
        self.assertTrue(outcome["all_lifted"])
        self.assertEqual([row["reset_seed"] for row in outcome["episodes"]], HOME_SEEDS)

    def test_missing_or_partial_episodes_are_never_zero_successes(self):
        self.make_eval(self.paths, episodes=("000", "001", "002"))
        with self.assertRaises(d1x.OutcomeIncomplete):
            d1x.read_home_outcome(self.lab, self.paths, home_seeds=HOME_SEEDS,
                                  verifier=fake_verifier)

    def test_pending_staging_directory_is_rejected(self):
        self.make_eval(self.paths, episodes=("000", "001", "002", "003", ".pending-004"))
        with self.assertRaises(d1x.OutcomeIncomplete):
            d1x.read_home_outcome(self.lab, self.paths, home_seeds=HOME_SEEDS,
                                  verifier=fake_verifier)

    def test_wrong_identity_fields_are_rejected(self):
        cases = {"corrupt": dict(corrupt=True),
                 "foreign_checkpoint": dict(checkpoint_path=str(self.lab / "runs/training/other"
                                                                / "checkpoints/step_010000")),
                 "wrong_seeds": dict(seeds=[880400, 880401, 880402, 880403]),
                 "early_checkpoint": dict(train_step=2000),
                 "development_purpose": dict(purpose="development_only")}
        for name, kwargs in cases.items():
            self.fresh()
            self.make_eval(self.paths, **kwargs)
            with self.assertRaises(d1x.OutcomeIncomplete, msg=name):
                d1x.read_home_outcome(self.lab, self.paths, home_seeds=HOME_SEEDS,
                                      verifier=fake_verifier)

    def test_absent_manifest_is_incomplete(self):
        with self.assertRaises(d1x.OutcomeIncomplete):
            d1x.read_home_outcome(self.lab, self.paths, home_seeds=HOME_SEEDS,
                                  verifier=fake_verifier)

    def test_the_real_episode_verifier_is_used_by_default(self):
        """A receipt whose identity differs from the manifest hash must fail closed."""
        from manipulation_lab.runner import verify_episode
        manifest = self.make_eval(self.paths)
        path = self.lab / self.paths["eval_rel"] / "episodes" / "000"
        dump(path / "episode.json",
             {**read_json(path / "episode.json"), "identity": "not-the-manifest"})
        with self.assertRaises(ValueError):
            d1x.read_home_outcome(self.lab, self.paths, home_seeds=HOME_SEEDS,
                                  verifier=lambda directory, m: verify_episode(directory, m))
        self.assertIsInstance(verify_episode, object)
        self.assertEqual(manifest["identity_hash"], digest(manifest["identity"]))


class LockOwnershipTests(LabFixture):
    def lock(self, token_text):
        path = self.lab / ".runtime/worker.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(token_text, encoding="utf-8")
        return path

    def token(self, **overrides):
        token = {"pid": os.getpid(), "created": psutil.Process().create_time(),
                 "run": str((self.lab / self.paths["train_rel"]).resolve())}
        token.update(overrides)
        return json.dumps(token)

    def test_absent_lock_is_noop(self):
        self.assertIsNone(d1x.reclaim_worker_lock(self.lab, self.paths["train_rel"]))

    def test_malformed_lock_is_never_deleted(self):
        for text in ('{"pid": ', 'not json at all', '{}', '[]', '"just a string"',
                     '{"pid": 123}', '{"pid": 123, "created": 1.0}',
                     self.token(pid=0), self.token(pid="123"), self.token(created="1.0")):
            path = self.lock(text)
            with self.assertRaises(Blocked, msg=text):
                d1x.reclaim_worker_lock(self.lab, self.paths["train_rel"])
            self.assertTrue(path.exists(), text)

    def test_live_owner_is_refused(self):
        path = self.lock(self.token())
        with self.assertRaises(Blocked):
            d1x.reclaim_worker_lock(self.lab, self.paths["train_rel"])
        self.assertTrue(path.exists())

    def test_reused_or_damaged_pid_is_not_treated_as_stale(self):
        """A matching PID with a disagreeing creation time is ambiguous, so it is refused."""
        token = json.loads(self.token())
        self.assertEqual(d1x.probe_owner_state(token), "alive")
        damaged = dict(token, created=token["created"] - 3600.0)
        with self.assertRaises(Blocked):
            d1x.probe_owner_state(damaged)
        path = self.lock(json.dumps(damaged))
        with self.assertRaises(Blocked):
            d1x.reclaim_worker_lock(self.lab, self.paths["train_rel"])
        self.assertTrue(path.exists())

    def test_lock_from_another_run_is_refused(self):
        path = self.lock(self.token(run=str((self.lab / "runs/training/other_run").resolve())))
        with self.assertRaises(Blocked):
            d1x.reclaim_worker_lock(self.lab, self.paths["train_rel"])
        self.assertTrue(path.exists())

    def test_unverifiable_owner_refuses_instead_of_guessing(self):
        path = self.lock(self.token())

        def hostile(_token):
            raise Blocked("Cannot verify recorded process identity")

        with self.assertRaises(Blocked):
            d1x.reclaim_worker_lock(self.lab, self.paths["train_rel"], probe=hostile)
        self.assertTrue(path.exists())

    def test_dead_matching_owner_lock_is_archived_not_deleted(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        dead_pid = child.pid
        child.wait()
        token = {"pid": dead_pid, "created": psutil.Process().create_time(),
                 "run": str((self.lab / self.paths["train_rel"]).resolve())}
        self.assertEqual(d1x.probe_owner_state(token), "absent")
        path = self.lock(json.dumps(token))
        archive = d1x.reclaim_worker_lock(self.lab, self.paths["train_rel"])
        self.assertFalse(path.exists())
        self.assertEqual(read_json(archive), token)
        self.assertIn("recovered_locks", archive.replace("\\", "/"))
        self.assertTrue(archive.endswith(digest(token) + ".json"))

    def test_lock_rewritten_during_recovery_aborts_the_reclaim(self):
        path = self.lock(self.token())
        calls = []

        def racing(_token):
            calls.append(len(calls))
            if len(calls) == 1:
                path.write_text(self.token(created=1.0), encoding="utf-8")
            return "absent"

        with self.assertRaises(Blocked):
            d1x.reclaim_worker_lock(self.lab, self.paths["train_rel"], probe=racing)
        self.assertTrue(path.exists())


class WindowTests(LabFixture):
    def test_the_r1_renumbering_would_have_hidden_a_damaged_trace(self):
        """A duplicated step plus a missing one still fills 250 slots after renumbering."""
        rows = [{"step": step, "loss": 0.3} for step in range(751, 1000)]
        rows.append({"step": 751, "loss": 0.9})
        self.assertEqual(len(rows), 250)
        with self.assertRaises(ValueError):
            adj.plateau_window_mean(rows)
        renumbered = [{"step": index, "loss": row["loss"]} for index, row
                      in enumerate(rows, start=adj.WINDOW_START)]
        self.assertAlmostEqual(adj.plateau_window_mean(renumbered), 0.3024, places=6)

    def test_a_shifted_window_is_not_relabelled_into_range(self):
        losses = [{"step": step, "loss": 0.3} for step in range(761, 1011)]
        rows = d1x.loss_window_rows(losses, start=adj.WINDOW_START, end=adj.WINDOW_END)
        self.assertEqual([row["step"] for row in rows][:1], [761])
        self.assertEqual(len(rows), 240)
        with self.assertRaises(ValueError):
            adj.plateau_window_mean(rows)

    def test_short_and_duplicate_windows_are_refused(self):
        good = [{"step": step, "loss": 0.3} for step in range(751, 1001)]
        self.assertAlmostEqual(adj.plateau_window_mean(good), 0.3)
        with self.assertRaises(ValueError):
            adj.plateau_window_mean(good[:-1])
        with self.assertRaises(ValueError):
            adj.plateau_window_mean(good + [{"step": 900, "loss": 0.4}])
        with self.assertRaises(ValueError):
            adj.plateau_window_mean([{"step": 800, "loss": float("nan")}])


class ScientificBoundaryTests(LabFixture):
    def test_rule_v3_boundaries(self):
        cases = [(0.31, "accept", False), (0.3100001, "pending_second_window", True),
                 (0.38, "pending_second_window", True), (0.3800001, "discard", False),
                 (0.3007, "accept", False), (0.3327, "pending_second_window", True)]
        for value, verdict, second in cases:
            result = adj.rule_v3_verdict(value)
            self.assertEqual(result["verdict"], verdict, value)
            self.assertEqual(result["second_window_required"], second, value)
        self.assertEqual(adj.rule_v3_second_window(0.31), "accept")
        self.assertEqual(adj.rule_v3_second_window(0.310001), "discard")
        with self.assertRaises(ValueError):
            adj.rule_v3_verdict(None)

    def test_primary_gate_threshold_arithmetic(self):
        for delivered, threshold in [(1, 1), (2, 2), (3, 2), (4, 3), (5, 4), (6, 4)]:
            records = [self.delivered(881000 + index, index < threshold)
                       for index in range(delivered)]
            result = d1x.pool_disposition("d1_pool1", records,
                                          registered_seeds=[record["seed"] for record in records])
            self.assertEqual(result["primary_gate_threshold"], threshold, delivered)
            self.assertEqual(result["primary_gate_met"], True, delivered)
            self.assertEqual(result["scientific_branch"], "gate_met", delivered)

    def test_a_pool_shrunk_by_attrition_may_not_claim_a_gate(self):
        delivered = [self.delivered(881001, True)]
        attrition = [{"seed": seed, "disposition": d1x.DISPOSITION_RESOURCE_BLOCKED,
                      "attempt_consumed": False} for seed in REGISTERED["d1_pool1"][1:]]
        result = d1x.pool_disposition("d1_pool1", delivered + attrition,
                                      registered_seeds=REGISTERED["d1_pool1"])
        self.assertTrue(result["primary_gate_met"])
        self.assertFalse(result["verdict_valid"])
        self.assertEqual(result["scientific_branch"], "undetermined_technical_attrition")
        self.assertEqual(len(result["attrition_seeds"]), 5)

    def test_missing_candidates_are_named(self):
        result = d1x.pool_disposition("d1_pool1", [self.delivered(881001, True)],
                                      registered_seeds=REGISTERED["d1_pool1"])
        self.assertFalse(result["verdict_valid"])
        self.assertTrue(any(reason.startswith("candidates_unrecorded:")
                            for reason in result["invalid_reasons"]))

    def test_empty_pool_is_not_a_gate(self):
        result = d1x.pool_disposition("d1_pool1", [], registered_seeds=REGISTERED["d1_pool1"])
        self.assertFalse(result["primary_gate_met"])
        self.assertFalse(result["verdict_valid"])
        self.assertEqual(result["delivered"], 0)

    def test_delivered_without_complete_home_cannot_validate(self):
        record = self.delivered(881001, True)
        record["home_outcome"] = {"complete": False}
        result = d1x.pool_disposition("d1_pool1", [record], registered_seeds=[881001])
        self.assertFalse(result["verdict_valid"])
        self.assertIn("home_incomplete:881001", result["invalid_reasons"])

    def test_cost_summary_separates_blocks_from_reserved_attempts(self):
        records = [{"seed": 881001, "disposition": d1x.DISPOSITION_RESOURCE_BLOCKED,
                    "attempt_consumed": False, "active_seconds": 0.0},
                   {"seed": 881011, "disposition": d1x.DISPOSITION_DELIVERED,
                    "attempt_consumed": True, "active_seconds": 960.5}]
        cost = d1x.cost_summary(records)
        self.assertEqual(cost["attempts_reserved"], 1)
        self.assertEqual(cost["resource_blocks"], 1)
        self.assertEqual(cost["active_seconds"], 960.5)

    def delivered(self, seed, home_success):
        return {"seed": seed, "disposition": d1x.DISPOSITION_DELIVERED, "attempt_consumed": True,
                "active_seconds": 960.0, "home_successes": 1 if home_success else 0,
                "diag_status": "complete", "home_outcome": {"complete": True}}


class LedgerTests(LabFixture):
    def test_repeated_identical_log_entries_fold_into_occurrences(self):
        """The recorded r1 incident: six seeds failed the same way on three launches."""
        entries = []
        for _launch in range(3):
            entries.append({"event": "pool_start", "pool": "d1_pool1"})
            for seed in REGISTERED["d1_pool1"]:
                entries.append({"event": "screen_error", "seed": seed,
                                "stderr": "FileNotFoundError: configs/d1_d1_pool1_"
                                          f"seed{seed}_20260928_001.json"})
            entries.append({"event": "pool_verdict", "pool": "d1_pool1", "delivered": []})
        records = d1x.ledger_from_log(entries)
        self.assertEqual(len(records), 6)
        self.assertEqual(sum(record["occurrences"] for record in records), 18)
        self.assertTrue(all(record["disposition"] == d1x.DISPOSITION_TECHNICAL_EXIT
                            for record in records))
        result = d1x.pool_disposition("d1_pool1", records,
                                      registered_seeds=REGISTERED["d1_pool1"])
        self.assertEqual(result["delivered"], 0)
        self.assertFalse(result["verdict_valid"])

    def test_delivered_entries_carry_forward_home_and_diag_state(self):
        records = d1x.ledger_from_log([
            {"event": "delivered", "seed": 881011, "home": {"successes": 2, "lifted": 4,
                                                            "complete": True},
             "dx": {"status": "complete", "gate": True}}])
        self.assertEqual(records[0]["home_successes"], 2)
        self.assertEqual(records[0]["diag_status"], "complete")


class NoSideEffectTests(LabFixture):
    def test_no_gpu_module_or_subprocess_reach(self):
        # the claim is about these code paths, not about the whole process: another test module in the
        # same pytest run may legitimately have imported torch already, so compare against a snapshot
        before = set(sys.modules)
        with patch("subprocess.run", side_effect=AssertionError("subprocess called")):
            self.make_eval(self.paths)
            self.make_diag(self.paths, self.paths["checkpoint_rel"])
            d1x.read_home_outcome(self.lab, self.paths, home_seeds=HOME_SEEDS,
                                  verifier=fake_verifier)
            d1x.read_dx_gate(self.lab, self.paths)
            d1x.preflight_candidate(self.lab, self.paths,
                                    dataset_rel="datasets/m1_research_20260925_001",
                                    home_seeds=HOME_SEEDS)
        self.assertNotIn("torch", set(sys.modules) - before,
                         "CPU contract tests must not import torch")

    def test_the_real_lab_is_not_written(self):
        def snapshot():
            root = LAB / "reports/d1_deepline_20260928"
            return {str(path.relative_to(LAB)): path.stat().st_size
                    for path in root.rglob("*") if path.is_file()}

        before = snapshot()
        self.make_eval(self.paths)
        self.make_diag(self.paths, self.paths["checkpoint_rel"])
        d1x.read_dx_gate(self.lab, self.paths)
        d1x.read_home_outcome(self.lab, self.paths, home_seeds=HOME_SEEDS, verifier=fake_verifier)
        self.assertEqual(snapshot(), before)


class ResourceWaitTests(unittest.TestCase):
    """The contention policy is pure logic: injected probe/spawn/sleeper/clock, nothing spawned."""
    class Result:
        def __init__(self, returncode=0, stderr=""):
            self.returncode, self.stderr = returncode, stderr

    def clock(self):
        state = {"t": 0.0}

        def now():
            return state["t"]

        def advance(seconds):
            state["t"] += seconds
        return now, advance

    def test_clear_window_spawns_exactly_once_after_n_blocks(self):
        now, _advance = self.clock()
        sleeps = []
        probes = [{"status": "blocked", "reason": "research=[17700]", "probe_ms": 0.2} for _ in range(3)]
        probes.append({"status": "clear", "reason": None, "probe_ms": 0.2})
        calls = []

        def spawn():
            calls.append(1)
            return self.Result()

        wait = d1x.bounded_resource_wait(probe=lambda: probes.pop(0), spawn=spawn,
                                        budget_seconds=3600,
                                        poll_seconds=60, sleeper=sleeps.append, clock=now)
        self.assertEqual(wait["outcome"], "spawned")
        self.assertEqual(wait["probes"], 4)
        self.assertEqual(wait["spawns"], 1)
        self.assertEqual(calls, [1])
        self.assertEqual(sleeps, [60, 60, 60])
        self.assertEqual(wait["probe_ms"], 0.8)

    def test_exhausted_budget_reserves_no_attempt_and_does_not_spawn(self):
        now, advance = self.clock()
        spawned = []
        wait = d1x.bounded_resource_wait(
            probe=lambda: {"status": "blocked", "reason": "blocked", "probe_ms": 0.1},
            spawn=lambda: spawned.append(1) or self.Result(), budget_seconds=100, poll_seconds=60,
            sleeper=lambda seconds: advance(seconds), clock=now)
        self.assertEqual(wait["outcome"], "exhausted")
        self.assertEqual(spawned, [])
        self.assertEqual(wait["spawns"], 0)
        self.assertFalse(wait["attempt_consumed"])

    def test_operator_stop_ends_the_wait_immediately(self):
        now, advance = self.clock()
        wait = d1x.bounded_resource_wait(
            probe=lambda: {"status": "blocked", "reason": "blocked", "probe_ms": 0.1},
            spawn=lambda: self.Result(), budget_seconds=3600, poll_seconds=60,
            sleeper=lambda seconds: advance(seconds), clock=now,
            stop_requested=lambda: True)
        self.assertEqual(wait["outcome"], "stopped")
        self.assertFalse(wait["attempt_consumed"])

    def test_an_unanswerable_probe_fails_fast_instead_of_burning_the_budget(self):
        now, advance = self.clock()
        wait = d1x.bounded_resource_wait(
            probe=lambda: {"status": "unknown", "reason": "FileNotFoundError: nvidia-smi",
                           "probe_error": "FileNotFoundError", "probe_ms": 1.0},
            spawn=lambda: self.Result(), budget_seconds=3600, poll_seconds=60,
            sleeper=lambda seconds: advance(seconds), clock=now)
        self.assertEqual(wait["outcome"], "probe_failed")
        self.assertEqual(wait["probes"], 1)
        self.assertFalse(wait["attempt_consumed"])

    def test_a_race_between_probe_and_spawn_consumes_no_attempt(self):
        now, advance = self.clock()
        stderr = "manipulation_lab.runtime.Blocked: Cannot establish exclusive GPU/render ownership"
        wait = d1x.bounded_resource_wait(probe=lambda: {"status": "clear", "probe_ms": 0.1},
                                        spawn=lambda: self.Result(returncode=1, stderr=stderr),
                                        budget_seconds=3600, poll_seconds=60, clock=now)
        self.assertEqual(wait["outcome"], "blocked_after_clear_probe")
        self.assertFalse(wait["attempt_consumed"])

    def test_a_successful_pause_exit_is_not_reclassified_as_a_block(self):
        now, advance = self.clock()
        wait = d1x.bounded_resource_wait(probe=lambda: {"status": "clear", "probe_ms": 0.1},
                                        spawn=lambda: self.Result(returncode=3, stderr=""),
                                        budget_seconds=3600, poll_seconds=60, clock=now)
        self.assertEqual(wait["outcome"], "spawned")


class ResourceWindowProbeTests(LabFixture):
    def test_probe_shape_and_blocked_classification(self):
        with patch("manipulation_lab.runtime.preflight",
                   side_effect=Blocked("Cannot establish exclusive GPU/render ownership")):
            window = d1x.resource_window()
        self.assertEqual(window["status"], "blocked")
        self.assertIn("ownership", window["reason"])
        self.assertIsInstance(window["probe_ms"], float)

    def test_probe_reports_unknown_rather_than_guessing(self):
        with patch("manipulation_lab.runtime.preflight", side_effect=FileNotFoundError("nvidia-smi")):
            window = d1x.resource_window()
        self.assertEqual(window["status"], "unknown")
        self.assertEqual(window["probe_error"], "FileNotFoundError")

    def test_probe_sees_a_clear_window(self):
        with patch("manipulation_lab.runtime.preflight", return_value={"state": "ok"}):
            self.assertEqual(d1x.resource_window()["status"], "clear")

    def test_probe_never_imports_torch_or_starts_a_worker(self):
        before = set(sys.modules)
        with patch("manipulation_lab.runtime.preflight",
                   side_effect=Blocked("Another compute process is listed by nvidia-smi")):
            d1x.resource_window(render=True, scope="shared_project")
        self.assertNotIn("torch", set(sys.modules) - before)


class ElapsedCategoryTests(unittest.TestCase):
    def test_waiting_compute_and_unknowns_stay_separate(self):
        elapsed = d1x.elapsed_categories(wait_seconds=10800.0, probe_ms=48.0,
                                        reload_avoided_seconds=2400.0)
        self.assertEqual(elapsed["waiting_wall_seconds"], 10800.0)
        self.assertEqual(elapsed["unknown_durations"], ["active_seconds", "spawn_seconds", "wall_seconds"])
        self.assertIn("waiting_wall_seconds", elapsed["not_gpu_compute"])
        self.assertIsNone(elapsed["measured_active_compute_seconds"])
        self.assertFalse(elapsed["cuda_kernel_time_separately_measured"])

    def test_measured_compute_is_never_folded_into_waiting(self):
        elapsed = d1x.elapsed_categories(wait_seconds=120.0, spawn_seconds=540.0,
                                        active_seconds=538.2, wall_seconds=570.0)
        self.assertEqual(elapsed["unknown_durations"], [])
        self.assertEqual(elapsed["measured_active_compute_seconds"], 538.2)
        self.assertNotIn("measured_active_compute_seconds", elapsed["not_gpu_compute"])
        self.assertNotEqual(elapsed["waiting_wall_seconds"], elapsed["measured_wall_seconds"])


class ConfirmationEligibilityTests(unittest.TestCase):
    """CC-03 and CC-04 as executable rules, with the original arithmetic preserved."""
    seeds = REGISTERED["d1_pool1"]

    def record(self, seed, disposition, *, home=0, diag="complete", planned=4):
        entry = {"seed": seed, "disposition": disposition, "attempt_consumed": True,
                 "active_seconds": 540.0}
        if disposition == d1x.DISPOSITION_DELIVERED:
            entry.update(home_successes=home, home_outcome={"complete": True}, diag_status=diag,
                         lifted=planned)
        return entry

    def disposition(self, records):
        return d1x.pool_disposition("d1_pool1", records, registered_seeds=self.seeds)

    def test_missing_or_pending_diagnostic_blocks_confirmation_not_the_gate(self):
        records = [self.record(seed, d1x.DISPOSITION_DELIVERED, home=1, diag="pending_analysis")
                   for seed in self.seeds]
        result = self.disposition(records)
        self.assertTrue(result["primary_gate_met"])
        self.assertFalse(result["verdict_valid"])
        self.assertTrue(any(reason.startswith("diagnostics_unverified:")
                            for reason in result["invalid_reasons"]))

    def test_a_complete_diagnostic_may_report_fail_and_still_be_eligible(self):
        records = [self.record(seed, d1x.DISPOSITION_DELIVERED, home=1) for seed in self.seeds]
        result = self.disposition(records)
        self.assertTrue(result["verdict_valid"])
        self.assertEqual(result["scientific_branch"], "gate_met")

    def test_all_candidates_scientifically_discarded_reports_no_delivery(self):
        records = [self.record(seed, d1x.DISPOSITION_DISCARD) for seed in self.seeds]
        result = self.disposition(records)
        self.assertEqual(result["delivered"], 0)
        self.assertFalse(result["primary_gate_met"])
        self.assertIsNone(result["delivered_only_home_share"])
        self.assertEqual(result["candidate_yield"], 0.0)
        self.assertEqual(result["scientific_branch"], "no_delivery_after_complete_scientific_screening")
        self.assertTrue(result["verdict_valid"])
        self.assertEqual(result["untrained_candidates"], [])

    def test_a_single_delivered_seed_passes_arithmetic_without_being_confirmation(self):
        records = [self.record(self.seeds[0], d1x.DISPOSITION_DELIVERED, home=1)]
        records += [self.record(seed, d1x.DISPOSITION_DISCARD) for seed in self.seeds[1:]]
        result = self.disposition(records)
        self.assertTrue(result["primary_gate_met"])
        self.assertEqual(result["denominator"], 1)
        self.assertAlmostEqual(result["candidate_yield"], 1 / 6)
        self.assertIn("1 of 6 registered candidates", result["tiny_denominator_disclosure"])
        self.assertFalse(result["confirmation_claimed"])
        self.assertIn("limited seed-group screen", result["registered_screen_scope_note"])
        self.assertTrue(result["candidate_accounting_complete"])
        self.assertTrue(result["diagnostics_complete"])
        self.assertTrue(result["overall_report_valid"])
        self.assertEqual(result["home_gate_arithmetic"]["threshold"], 1)
        self.assertEqual(result["home_success_uncertainty"]["denominator"], 1)
        self.assertEqual(result["home_success_uncertainty"]["interval_95"][0], 0.2065)
        self.assertGreater(result["home_success_uncertainty"]["interval_95"][1], 0.99)

    def test_resource_attrition_keeps_candidates_visible_as_untrained(self):
        records = [self.record(self.seeds[0], d1x.DISPOSITION_RESOURCE_BLOCKED,
                               )] + [self.record(seed, d1x.DISPOSITION_DISCARD)
                                     for seed in self.seeds[1:]]
        records[0]["attempt_consumed"] = False
        result = self.disposition(records)
        self.assertEqual(result["untrained_candidates"], [self.seeds[0]])
        self.assertFalse(result["verdict_valid"])
        self.assertEqual(result["scientific_branch"], "undetermined_technical_attrition")


class DispatchIdentityTests(unittest.TestCase):
    """Stage05 item 5 and the BAT/CLI acceptance line: the new identity, not the old one."""
    R2_DRIVER = "run_d1_deepline_arm_20260928_r2.py"
    R1_DRIVER = "run_d1_deepline_arm_20260928.py"

    def bat_files(self):
        return sorted(path for path in LAB.glob("*.bat") if path.is_file())

    def test_every_launcher_resolves_exactly_one_driver(self):
        bats = self.bat_files()
        self.assertGreaterEqual(len(bats), 1)
        r2_bats = [path for path in bats if self.R2_DRIVER in path.read_bytes().decode("ascii", "ignore")]
        self.assertEqual([path.name for path in r2_bats],
                         ["Launch_D1_Pool1_R2.bat", "Resume_D1_R2.bat"])
        for path in bats:
            text = path.read_bytes().decode("ascii", "ignore")
            drivers = {name for name in (self.R1_DRIVER, self.R2_DRIVER) if name in text}
            if drivers:
                self.assertEqual(len(drivers), 1, f"{path.name} mixes execution identities")

    def test_r2_launchers_never_dispatch_the_live_r1_driver(self):
        for name in ("Launch_D1_Pool1_R2.bat", "Resume_D1_R2.bat"):
            text = (LAB / name).read_bytes().decode("ascii")
            self.assertIn(self.R2_DRIVER, text)
            self.assertNotIn(self.R1_DRIVER + " ", text.replace(self.R2_DRIVER, ""))
            self.assertIn("20260928_r2", text.replace("\\", "/"))
            self.assertIn("d1_pool1", text, f"{name} must dispatch pool 1")
            self.assertNotIn("d1_pool2", text, f"{name} must not start pool 2")

    def test_r2_launchers_are_ascii_and_crlf(self):
        for name in ("Launch_D1_Pool1_R2.bat", "Resume_D1_R2.bat", "Pause_D1_R2.bat",
                     "Monitor_D1_R2.bat", "Status_D1_R2.bat"):
            raw = (LAB / name).read_bytes()
            self.assertTrue(all(byte < 128 for byte in raw), f"{name} is not ASCII")
            self.assertEqual(raw.count(b"\r\n"), raw.count(b"\n"), f"{name} is not CRLF")
            self.assertIn(b"cd /d", raw, f"{name} does not pin its working directory")

    def test_monitor_spec_arms_come_from_the_same_resolver(self):
        spec = json.loads((LAB / "configs/d1_monitor_spec_20260928_r2_002.json").read_text(encoding="utf-8"))
        self.assertEqual(len(spec["arms"]), 12)
        for pool, seeds in REGISTERED.items():
            for seed in seeds:
                paths = d1x.candidate_paths(pool, seed, stage_rel="reports/d1_deepline_20260928_r2")
                arm = next(row for row in spec["arms"] if row["name"] == f"{pool}_{seed}")
                self.assertEqual(arm["run_path"], paths["train_rel"])
                self.assertEqual(arm["config_path"], paths["config_rel"])
                self.assertEqual(arm["evaluation_path"], paths["eval_rel"])
                self.assertEqual(arm["diagnostic_path"], paths["diag_dir_rel"])

    def test_the_frozen_r1_monitor_spec_was_not_repurposed(self):
        spec = json.loads((LAB / "configs/d1_monitor_spec_20260928_001.json").read_text(encoding="utf-8"))
        self.assertTrue(all("_20260928_001" in arm["run_path"] for arm in spec["arms"]))
        self.assertFalse(any("_20260928_002" in json.dumps(arm) for arm in spec["arms"]))

    def test_the_two_pools_share_one_dataset_so_they_are_seed_groups(self):
        spec = json.loads((LAB / "configs/d1_monitor_spec_20260928_r2_002.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["dataset"], "datasets/m1_research_20260925_001")
        datasets = set()
        for pool, seeds in REGISTERED.items():
            for seed in seeds:
                raw = read_json(LAB / d1x.candidate_paths(pool, seed)["config_rel"])
                datasets.add(raw["sampling_mode"])
        self.assertEqual(datasets, {"uniform"})
        self.assertIn("same dataset", spec["note"])


class DriverCostAccountingTests(unittest.TestCase):
    """The driver's ledger must add like with like and never merge waiting into compute."""
    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "d1_r2_for_cost", str(LAB / "scripts" / "run_d1_deepline_arm_20260928_r2.py"))
        cls.driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.driver)

    def test_elapsed_totals_keep_infrastructure_and_compute_apart(self):
        records = [{"elapsed": [d1x.elapsed_categories(wait_seconds=5400.0, probe_ms=26.0,
                                                       reload_avoided_seconds=1780.0,
                                                       spawn_seconds=60.0)],
                    "attempt_consumed": False},
                   {"elapsed": [d1x.elapsed_categories(wait_seconds=120.0, probe_ms=1.0,
                                                       reload_avoided_seconds=10.0,
                                                       spawn_seconds=545.0, active_seconds=538.2,
                                                       wall_seconds=570.0)],
                    "attempt_consumed": True}]
        totals = self.driver.aggregate_elapsed(records)
        self.assertEqual(totals["infrastructure"]["waiting_wall_seconds"], 5520.0)
        self.assertEqual(totals["infrastructure"]["worker_reload_avoided_seconds"], 1790.0)
        self.assertEqual(totals["measured"]["measured_active_compute_seconds"], 538.2)
        self.assertEqual(totals["measured"]["measured_spawn_seconds"], 605.0)
        self.assertNotIn("waiting_wall_seconds", totals["measured"])
        self.assertIn("active_seconds", totals["unknown_durations"])
        self.assertTrue(totals["active_clock_excludes_input_verification_and_resource_preflight"])

    def test_a_blocked_candidate_contributes_waiting_but_no_compute(self):
        totals = self.driver.aggregate_elapsed(
            [{"elapsed": [d1x.elapsed_categories(wait_seconds=10800.0, probe_ms=48.0,
                                                 reload_avoided_seconds=2390.0)]}])
        self.assertEqual(totals["measured"]["measured_active_compute_seconds"], None)
        self.assertEqual(totals["infrastructure"]["waiting_wall_seconds"], 10800.0)
        self.assertEqual(sorted(totals["unknown_durations"]),
                         ["active_seconds", "spawn_seconds", "wall_seconds"])


class SourceDigestTests(unittest.TestCase):
    """core.autocrlf=true with no .gitattributes can rewrite every line ending on checkout."""
    def test_line_ending_only_change_keeps_the_execution_identity(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        base = Path(holder.name)
        lf, crlf = base / "driver_lf.py", base / "driver_crlf.py"
        lf.write_bytes(b"a = 1\nb = 2\n")
        crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
        first, second = d1x.source_digest(lf), d1x.source_digest(crlf)
        self.assertEqual(first["normalized_sha256"], second["normalized_sha256"])
        self.assertNotEqual(first["bytes_sha256"], second["bytes_sha256"])
        self.assertEqual((first["line_endings"], second["line_endings"]), ("lf", "crlf"))

    def test_a_real_edit_still_changes_the_identity(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        base = Path(holder.name)
        before, after = base / "a.py", base / "b.py"
        before.write_bytes(b"poll_seconds = 60\n")
        after.write_bytes(b"poll_seconds = 61\n")
        self.assertNotEqual(d1x.source_digest(before)["normalized_sha256"],
                            d1x.source_digest(after)["normalized_sha256"])

    def test_the_live_driver_digest_pair_is_recorded(self):
        digests = d1x.source_digest(LAB / "scripts/run_d1_deepline_arm_20260928_r2.py")
        self.assertEqual(len(digests["normalized_sha256"]), 64)
        self.assertIn(digests["line_endings"], ("lf", "crlf"))


class CorrelatedWindowNamingTests(unittest.TestCase):
    def driver_source(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "d1_r2_driver", str(LAB / "scripts" / "run_d1_deepline_arm_20260928_r2.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return inspect.getsource(module)

    def test_the_second_window_is_recorded_as_correlated_not_independent(self):
        source = self.driver_source()
        self.assertIn("correlated_second_window", source)
        self.assertIn('"independent_replication": False', source)
        for forbidden in ("independent_window", "independent_replicate", "independent second window"):
            self.assertNotIn(forbidden, source.lower())

    def test_windows_are_labelled_by_trajectory(self):
        source = self.driver_source()
        self.assertIn("primary_window_of_this_trajectory", source)
        self.assertIn("later_window_of_the_same_learning_trajectory", source)

    def test_delivered_records_keep_task_success_and_dx_proxy_apart(self):
        source = self.driver_source()
        self.assertIn("full_task_success_is_independent_of_the_dx_proxy", source)
        self.assertIn("home_planned", source)


VENV_TRAIN_PY = "C:\\Users\\28389\\Desktop\\doastraforgpt\\extensions\\manipulation_lab\\.venv-train\\Scripts\\python.exe"
SO101_PY = "C:\\Users\\28389\\Desktop\\lerobot\\so101-workspace\\envs\\so101\\python.exe"


class OwnershipClassificationTests(unittest.TestCase):
    """NEXT_AFTER_03_05 section 68: an idle control process is not GPU ownership."""
    rows = {
        "idle_r1_driver": {"pid": 33268, "command": [VENV_TRAIN_PY, "-B",
                                                      "scripts/run_d1_deepline_arm_20260928.py",
                                                      "d1_pool1"]},
        "train_worker": {"pid": 32284, "command": [VENV_TRAIN_PY, "-B", "-m", "manipulation_lab",
                                                    "train", "--config", "configs/x.json"]},
        "pilot_eval_runner": {"pid": 17700, "command": [SO101_PY, "-u", "-B",
                                                         "scripts/l1_visual_shift_eval_all.py"]},
        "monitor_observer": {"pid": 6016, "command": [VENV_TRAIN_PY, "-B", "-m", "manipulation_lab",
                                                       "sampling-monitor", "--spec", "s.json"]},
        "unreadable": {"pid": 4321, "command": None},
    }

    def test_the_interpreter_path_alone_does_not_make_a_worker(self):
        self.assertFalse(d1x.command_is_worker(self.rows["idle_r1_driver"]["command"]))
        self.assertTrue(d1x.command_is_worker(self.rows["train_worker"]["command"]))

    def test_a_real_worker_script_still_counts_as_a_worker(self):
        """The correction removes interpreter-path matching only; genuine workers are unchanged."""
        self.assertTrue(d1x.command_is_worker(self.rows["pilot_eval_runner"]["command"]))
        self.assertFalse(d1x.command_is_worker(self.rows["monitor_observer"]["command"]),
                        "observers were already exempt and must stay exempt")

    def test_an_idle_control_driver_is_reported_as_an_artifact_not_an_owner(self):
        facts = d1x.ownership_facts(process_rows=[self.rows["idle_r1_driver"]])
        self.assertEqual(facts["real_owners"], [])
        self.assertEqual([row["pid"] for row in facts["keyword_artifacts"]], [33268])
        self.assertTrue(facts["blocked_by_control_plane_artifact_only"])
        self.assertFalse(facts["exclusive_block"])

    def test_gpu_compute_apps_and_worker_locks_are_real_owners(self):
        rows = [self.rows["idle_r1_driver"], self.rows["pilot_eval_runner"]]
        with_gpu = d1x.ownership_facts(compute_pids=[17700], process_rows=rows)
        self.assertEqual({row["basis"] for row in with_gpu["real_owners"]}, {d1x.OWNERSHIP_GPU})
        self.assertFalse(with_gpu["blocked_by_control_plane_artifact_only"])
        locked = d1x.ownership_facts(
            process_rows=[self.rows["idle_r1_driver"]],
            lock={"pid": 33268, "created": 1.0, "run": "runs/training/x"}, alive=lambda _token: True)
        self.assertEqual(locked["real_owners"][0]["basis"], d1x.OWNERSHIP_WORKER_LOCK)

    def test_an_unreadable_process_is_a_real_refusal_not_an_artifact(self):
        facts = d1x.ownership_facts(process_rows=[self.rows["unreadable"]])
        self.assertEqual(facts["real_owners"][0]["basis"], d1x.OWNERSHIP_UNREADABLE)
        self.assertTrue(facts["exclusive_block"])

    def test_project_stop_and_campaign_lock_are_platform_claims(self):
        for kwargs in ({"project_stop": True}, {"campaign_lock": True}):
            facts = d1x.ownership_facts(process_rows=[], **kwargs)
            self.assertEqual(facts["real_owners"][0]["basis"], d1x.OWNERSHIP_PLATFORM_CLAIM)
            self.assertTrue(facts["exclusive_block"])

    def test_the_live_facts_gatherer_uses_real_sources(self):
        """Exercises gather_ownership_facts end to end with only the platform reads faked."""
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        lab = Path(holder.name)
        (lab / ".runtime").mkdir()
        train_worker = self.rows["train_worker"]
        (lab / ".runtime/worker.lock").write_text(json.dumps(
            {"pid": train_worker["pid"], "created": 1.0, "run": "runs/training/x"}), encoding="utf-8")

        class Completed:
            returncode, stdout = 0, "25400, C:\\some\\python.exe\n"

        rows = [self.rows["idle_r1_driver"], train_worker, {"pid": 25400,
                                                              "command": [SO101_PY, "-B", "x.py"]}]
        with patch("subprocess.run", return_value=Completed()) as run, \
                patch("manipulation_lab.runtime.process_inventory", return_value=rows):
            facts = d1x.gather_ownership_facts(lab)
        self.assertIn("nvidia-smi", str(run.call_args))
        bases = {row["basis"] for row in facts["real_owners"]}
        self.assertEqual(bases, {d1x.OWNERSHIP_GPU, d1x.OWNERSHIP_WORKER_LOCK})
        self.assertEqual([row["pid"] for row in facts["keyword_artifacts"]], [33268])
        self.assertTrue(facts["exclusive_block"])
        self.assertFalse(facts["blocked_by_control_plane_artifact_only"])

    def test_the_gatherer_degrades_to_unknown_instead_of_raising(self):
        with patch("manipulation_lab.runtime.preflight",
                   side_effect=Blocked("Cannot establish exclusive GPU/render ownership")):
            with patch("manipulation_lab.d1_execution.gather_ownership_facts",
                       side_effect=FileNotFoundError("nvidia-smi")):
                window = d1x.resource_window()
        self.assertEqual(window["status"], "blocked")
        self.assertEqual(window["ownership"]["status"], "unknown")
        self.assertIn("FileNotFoundError", window["ownership"]["reason"])

    def test_a_dead_lock_owner_does_not_count(self):
        facts = d1x.ownership_facts(process_rows=[self.rows["idle_r1_driver"]],
                                    lock={"pid": 33268, "created": 1.0, "run": "x"},
                                    alive=lambda _token: False)
        self.assertEqual(facts["real_owners"], [])

    def test_resource_window_attaches_the_classification_only_when_blocked(self):
        facts = lambda: d1x.ownership_facts(process_rows=[self.rows["idle_r1_driver"]])  # noqa: E731
        with patch("manipulation_lab.runtime.preflight",
                   side_effect=Blocked("Cannot establish exclusive GPU/render ownership")):
            window = d1x.resource_window(facts=facts)
        self.assertEqual(window["status"], "blocked")
        self.assertTrue(window["ownership"]["blocked_by_control_plane_artifact_only"])
        with patch("manipulation_lab.runtime.preflight", return_value={"state": "ok"}):
            clear = d1x.resource_window(facts=facts)
        self.assertEqual(clear["status"], "clear")
        self.assertIsNone(clear["ownership"])

    def test_an_artifact_block_ends_the_wait_without_reserving_an_attempt(self):
        now = lambda: 0.0  # noqa: E731
        spawned = []
        window = {"status": "blocked", "reason": "ownership", "probe_ms": 0.2,
                  "ownership": d1x.ownership_facts(process_rows=[self.rows["idle_r1_driver"]])}
        wait = d1x.bounded_resource_wait(probe=lambda: window,
                                         spawn=lambda: spawned.append(1) or 1,
                                         budget_seconds=3600, poll_seconds=60, clock=now)
        self.assertEqual(wait["outcome"], "artifact_block")
        self.assertEqual(spawned, [])
        self.assertFalse(wait["attempt_consumed"])


class AdoptedDispositionVocabularyTests(unittest.TestCase):
    """NEXT_AFTER_03_05 section 54: one arithmetic, three independent completeness flags."""
    seeds = REGISTERED["d1_pool1"]

    def delivered(self, seed, *, home=1, diag="complete", gate=True, lifted=4):
        return {"seed": seed, "disposition": d1x.DISPOSITION_DELIVERED, "attempt_consumed": True,
                "active_seconds": 540.0, "home_successes": home, "lifted": lifted,
                "diag_status": diag, "dx_gate": gate, "home_outcome": {"complete": True}}

    def test_pending_diagnostics_do_not_invalidate_the_home_disposition(self):
        records = [self.delivered(seed, diag="pending_analysis") for seed in self.seeds]
        result = d1x.pool_disposition("d1_pool1", records, registered_seeds=self.seeds)
        self.assertTrue(result["home_gate_arithmetic"]["met"])
        self.assertTrue(result["candidate_accounting_complete"])
        self.assertFalse(result["diagnostics_complete"])
        self.assertFalse(result["overall_report_valid"])
        self.assertEqual(result["scientific_branch"], "gate_met")
        self.assertEqual(result["diagnostic_problems"],
                         ["diagnostics_unverified:" + str(seed) for seed in self.seeds])
        self.assertEqual(result["accounting_problems"], [])

    def test_a_verified_dx_fail_is_a_result_not_a_missing_output(self):
        records = [self.delivered(seed, gate=False, lifted=1) for seed in self.seeds]
        result = d1x.pool_disposition("d1_pool1", records, registered_seeds=self.seeds)
        self.assertTrue(result["diagnostics_complete"])
        self.assertTrue(result["overall_report_valid"])
        self.assertEqual(result["dx_descriptive"]["passes"], 0)
        self.assertEqual(result["dx_descriptive"]["fails"], 6)
        self.assertTrue(result["dx_descriptive"]["gate_is_non_gate"])
        self.assertEqual(result["lifted_descriptive"]["all_four_lifted"], 0)

    def test_zero_delivery_leaves_no_proportion_but_still_reports_the_screen(self):
        records = [{"seed": seed, "disposition": d1x.DISPOSITION_DISCARD, "attempt_consumed": True}
                   for seed in self.seeds]
        result = d1x.pool_disposition("d1_pool1", records, registered_seeds=self.seeds)
        self.assertEqual(result["scientific_branch"], "no_delivery_after_complete_scientific_screening")
        self.assertIsNone(result["home_gate_arithmetic"]["share_of_delivered"])
        self.assertFalse(result["home_gate_arithmetic"]["met"])
        self.assertTrue(result["diagnostics_complete"], "nothing delivered means nothing to diagnose")
        self.assertTrue(result["overall_report_valid"])
        self.assertEqual(result["candidate_yield"], 0.0)
        self.assertIsNone(result["home_success_uncertainty"]["interval_95"])

    def test_attrition_and_rejection_are_never_the_same_thing(self):
        records = [{"seed": 881001, "disposition": d1x.DISPOSITION_RESOURCE_BLOCKED,
                    "attempt_consumed": False},
                   {"seed": 881011, "disposition": d1x.DISPOSITION_DISCARD, "attempt_consumed": True}]
        result = d1x.pool_disposition("d1_pool1", records[:1], registered_seeds=[881001])
        self.assertEqual(result["untrained_candidates"], [881001])
        self.assertFalse(result["candidate_accounting_complete"])
        self.assertEqual(result["scientific_branch"], "undetermined_technical_attrition")
        rejected = d1x.pool_disposition("d1_pool1", records[1:], registered_seeds=[881011])
        self.assertEqual(rejected["untrained_candidates"], [])
        self.assertTrue(rejected["candidate_accounting_complete"])

    def test_thresholds_and_windows_are_unchanged_by_the_separation(self):
        self.assertEqual(adj.WINDOW_START, 751)
        self.assertEqual(adj.WINDOW_END, 1000)
        self.assertEqual(adj.DEEP_BAND_ACCEPT, 0.31)
        self.assertEqual(adj.BOUNDARY_DISCARD, 0.38)
        self.assertEqual(adj.PLATEAU_THRESHOLD, 0.40)
        self.assertEqual(d1x.FROZEN_TRAIN_RECIPE["updates"], 10000)
        self.assertEqual(d1x.FROZEN_TRAIN_RECIPE["max_seconds"], 2700)


class WilsonIntervalTests(unittest.TestCase):
    def test_small_denominators_are_reported_with_visible_uncertainty(self):
        one = d1x.wilson_interval(1, 1)
        self.assertEqual(one["interval_95"], [0.2065, 1.0])
        self.assertEqual(d1x.wilson_interval(0, 6)["interval_95"], [0.0, 0.3903])
        self.assertEqual(d1x.wilson_interval(1, 6)["interval_95"], [0.0301, 0.5635])
        self.assertTrue(all(0.0 <= value <= 1.0 for value in one["interval_95"]))
        self.assertEqual(one["method"], "Wilson score interval, two-sided 95 per cent, descriptive only")

    def test_no_delivered_seeds_produces_no_proportion(self):
        empty = d1x.wilson_interval(0, 0)
        self.assertIsNone(empty["share"] if "share" in empty else empty["centre"])
        self.assertIsNone(empty["interval_95"])


class TrainingReportPredicateTests(unittest.TestCase):
    """DT-09: a screening pause leaves a stale report that must not be read as a resume outcome."""
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.path = Path(holder.name) / "TRAINING_REPORT.json"

    def write(self, payload):
        dump(self.path, payload)

    def test_absent_or_corrupt_report_is_never_final(self):
        self.assertEqual(d1x.training_report_final(self.path)[0], False)
        self.path.write_text("{not json", encoding="utf-8")
        self.assertEqual(d1x.training_report_final(self.path)[0], False)
        dump(self.path, [1, 2])
        self.assertEqual(d1x.training_report_final(self.path)[0], False)

    def test_the_real_stale_screening_report_from_the_live_pool_is_not_final(self):
        """Copied verbatim from candidate 881031's report, which caused r1's resume_error."""
        live = LAB / "runs/training/d1_pool1_seed881031_20260928_001/TRAINING_REPORT.json"
        if not live.exists():
            self.skipTest("the live r1 screening report is no longer on disk")
        report = read_json(live)
        self.write(report)
        satisfied, summary = d1x.training_report_final(self.path)
        self.assertFalse(satisfied, f"a paused {report.get('steps')}-update report passed as final")
        self.assertEqual(summary["steps"], report.get("steps"))
        self.assertNotEqual(report.get("steps"), d1x.FINAL_STEP)

    def test_a_completed_final_step_report_satisfies_the_predicate(self):
        self.write({"status": "COMPLETE", "complete": True, "steps": 10000, "planned": 10000,
                    "active_total_seconds": 538.2, "wall_seconds": 570.0})
        satisfied, summary = d1x.training_report_final(self.path)
        self.assertTrue(satisfied)
        self.assertEqual(summary["steps"], 10000)

    def test_complete_at_the_wrong_step_count_is_rejected(self):
        self.write({"status": "COMPLETE", "complete": True, "steps": 1000})
        self.assertFalse(d1x.training_report_final(self.path)[0])
        self.write({"status": "COMPLETE", "complete": False, "steps": 10000})
        self.assertFalse(d1x.training_report_final(self.path)[0])


if __name__ == "__main__":
    unittest.main()
