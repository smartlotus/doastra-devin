"""CPU-only fixtures for the B02a independent aggregate."""
from collections import Counter
import ast
import base64
import copy
import importlib.util
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import zlib

import numpy as np

from research.ab_b.b02a_worker import ScreenLedger, reserve_teacher, WorkStopped
from research.ab_b import b02a_worker as worker

from research.ab_b.b02a_analysis import COST_FIELDS, summarize

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/ab_b"))
import b02a_contract as contract_module
sys.path.pop(0)


def digest(value):
    return sha256(value.encode("ascii")).hexdigest()


class DeliveryAdmissionTests(unittest.TestCase):
    def test_probe_must_refresh_before_admitting_and_redacts_transport_details(self):
        drive = SimpleNamespace(access_token="existing", expiry=time.time() + 3599, session=MagicMock())
        binding = {"folder_id": "private-folder-id", "folder_name": "doastra-ab-b-fixture"}
        relay = SimpleNamespace(drive_session=MagicMock(return_value=drive), probe_folder=MagicMock())
        with patch.object(contract_module, "relay_module", return_value=relay):
            contract_module.verify_refreshable_delivery(Path("."), binding)
            self.assertEqual(drive.access_token, "")
            relay.probe_folder.assert_called_once_with(drive, binding["folder_id"], binding["folder_name"])
            relay.probe_folder.side_effect = OSError("private transport detail")
            with self.assertRaisesRegex(contract_module.DeliveryUnavailable, r"probe failed \(OSError\)$"):
                contract_module.verify_refreshable_delivery(Path("."), binding)

    def test_exact_save_binding_rejects_a_different_provider_version(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            notebook = folder / "notebook.ipynb"
            notebook.write_bytes(b"fixture")
            contract = {"contract_id": digest("delivery-fixture")}
            ref = f"lotus30/doastra-ab-b-b02a-20261110-s01-{contract['contract_id'][:10]}"
            prepared = dict(contract_id=contract["contract_id"], ref=ref, shard=1,
                            notebook=contract_module.proof(notebook), automatic_replay=False)
            for name in ("SHARD_PREPARED.json", "SAVE_ATTEMPT.json"):
                (folder / name).write_text(json.dumps(prepared), encoding="utf8")
            saved = folder / "SAVE_RESPONSE.json"
            saved.write_text(json.dumps(dict(ref=ref, kernelId=42, versionNumber=1)), encoding="utf8")
            self.assertEqual(contract_module.saved_shard(contract, 1, folder), (ref, 42, digest("fixture")))
            saved.write_text(json.dumps(dict(ref=ref, kernelId=42, versionNumber=2)), encoding="utf8")
            with self.assertRaises(ValueError):
                contract_module.saved_shard(contract, 1, folder)

    def test_expired_unsent_preparation_is_preserved_under_same_frozen_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            target = project / contract_module.B02A / "shard_01"
            target.mkdir(parents=True)
            notebook = target / "notebook.ipynb"
            notebook.write_bytes(b"previous exact source")
            frozen = {"contract_id": digest("unchanged-contract")}
            ref = f"lotus30/doastra-ab-b-b02a-20261110-s01-{frozen['contract_id'][:10]}"
            old = dict(contract_id=frozen["contract_id"], shard=1, ref=ref, automatic_replay=False,
                       latest_compute_start_utc="2000-01-01T00:00:00+00:00", notebook=contract_module.proof(notebook))
            old_path = target / "SHARD_PREPARED.json"
            old_path.write_text(json.dumps(old), encoding="utf8")
            before = old_path.read_bytes()

            def replacement(_, spec, shard, staging):
                self.assertIs(spec, frozen)
                self.assertEqual(shard, 1)
                staging.mkdir()
                source = staging / "notebook.ipynb"
                source.write_bytes(b"new time bound")
                value = dict(old, latest_compute_start_utc="2999-01-01T00:00:00+00:00",
                             notebook=contract_module.proof(source))
                (staging / "SHARD_PREPARED.json").write_text(json.dumps(value), encoding="utf8")
                return value

            (target / "SAVE_ATTEMPT.json").write_text("{}", encoding="utf8")
            with patch.object(contract_module, "build_notebook", side_effect=replacement) as build:
                with self.assertRaisesRegex(RuntimeError, "prior intent"):
                    contract_module.refresh_unsent_shard(project, frozen, 1, target)
                build.assert_not_called()
                (target / "SAVE_ATTEMPT.json").unlink()
                result = contract_module.refresh_unsent_shard(project, frozen, 1, target)
                with self.assertRaisesRegex(RuntimeError, "still valid"):
                    contract_module.refresh_unsent_shard(project, frozen, 1, target)
            history = target.parent / result["expired_preparation"]
            self.assertEqual((history / "SHARD_PREPARED.json").read_bytes(), before)
            self.assertEqual((history / "notebook.ipynb").read_bytes(), b"previous exact source")
            self.assertEqual(notebook.read_bytes(), b"new time bound")
            self.assertEqual(result["ref"], ref)


class GraphPreparationTests(unittest.TestCase):
    def test_independent_proposal_preserves_science_and_explicit_budget(self):
        root = Path(__file__).resolve().parents[2]
        graph = json.loads((root / "reports/ab_b/B02a/GRAPH_DRAFT.json").read_text())
        legacy = json.loads((root / "plans/ab_b/B02A_DRAFT.json").read_text())
        self.assertEqual(contract_module.validate(legacy)["teacher_nfe"], 101000)
        self.assertEqual(contract_module.validate(graph)["teacher_nfe"], 101024)
        bad = copy.deepcopy(graph)
        bad["shards"][0]["limits"]["teacher_nfe"] -= 4
        with self.assertRaises(ValueError):
            contract_module.validate(bad)
        bad = copy.deepcopy(graph)
        bad["screen"]["teacher_min_successes"] = 11
        with self.assertRaisesRegex(ValueError, "scientific semantics"):
            contract_module.validate(bad)
        self.assertFalse({r["reset_seed"] for r in graph["roots"]} & {r["reset_seed"] for r in legacy["roots"]})

    def test_prepare_cost_reserved_before_query_and_unknown_not_replayed(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = dict(contract_id=digest("graph-ledger"), teacher_backend="cuda_graph_unet",
                min_free_bytes=0, shards=[dict(limits=dict(teacher_queries=2, teacher_nfe=54,
                    teacher_preparation_nfe=4))])
            ledger = ScreenLedger(Path(tmp), 1, spec, time.monotonic()+60)
            teacher = SimpleNamespace(preparation_nfe=4)
            reserve_teacher(ledger, teacher, "first query")
            self.assertEqual(ledger.counts["teacher_nfe"], 29)
            self.assertEqual(ledger.counts["teacher_preparation_nfe"], 4)
            self.assertEqual(json.loads(ledger.path.read_text())["pending"], "first query")
            with self.assertRaisesRegex(ValueError, "unknown reservation"):
                reserve_teacher(ledger, teacher, "cannot replay")
            ledger.finish()
            teacher.preparation_nfe = 0
            reserve_teacher(ledger, teacher, "second query")
            self.assertEqual(ledger.counts["teacher_nfe"], 54)
            ledger.finish()
            with self.assertRaises(WorkStopped):
                reserve_teacher(ledger, teacher, "third query")
            self.assertEqual(ledger.counts["teacher_queries"], 2)

    def test_graph_aggregate_counts_preparation_outside_rollout_nfe(self):
        contract, results = fixture()
        contract["teacher_backend"] = "cuda_graph_unet"
        for result in results:
            for row in result["episodes"]:
                row["teacher_preparation_nfe"] = 0
                row["attempts"]["teacher_preparation_nfe"] = 0
            first = result["episodes"][0]
            first["teacher_preparation_nfe"] = first["attempts"]["teacher_preparation_nfe"] = 4
            first["attempts"]["teacher_nfe"] += 4
            result["counts"]["teacher_nfe"] += 4
            result["counts"]["teacher_preparation_nfe"] = 4
        summary = summarize(contract, results)
        self.assertEqual(summary["teacher_screen"]["status"], "PASS")
        self.assertEqual(summary["accounting"]["teacher_preparation_nfe"], 8)
        self.assertEqual(summary["reported_costs"]["teacher_nfe"], 25*summary["reported_costs"]["teacher_queries"]+8)
        self.assertEqual(summary["caps"]["teacher_nfe"], 101024)
        results[0]["counts"]["teacher_preparation_nfe"] = 0
        self.assertEqual(summarize(contract, results)["teacher_screen"]["status"], "INCONCLUSIVE")

    def test_missing_graph_acceptance_cannot_admit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(contract_module, "GRAPH_MODE", True), patch.object(contract_module, "B01", Path("mesa")):
                with self.assertRaisesRegex(RuntimeError, "accepted"):
                    contract_module.admitted_parent(Path(tmp))

    def test_graph_ref_is_separate_and_legacy_ref_retained(self):
        frozen = dict(contract_id=digest("ref"))
        self.assertIn("-b02a-20261110-", contract_module.shard_ref(frozen, 1))
        frozen["teacher_backend"] = "cuda_graph_unet"
        self.assertIn("-b02a-graph-20261110-", contract_module.shard_ref(frozen, 1))

    def test_graph_notebook_uses_exact_existing_relay_output_profile(self):
        task = Path(__file__).resolve().parents[2]
        project = task.parents[1]  # Existing isolated B02a worktree under project/.runtime.
        shared = project / contract_module.SHARED_RELAY
        descriptor = importlib.util.spec_from_file_location("b02a_profile_fixture", shared / "drive_relay_worker.py")
        relay = importlib.util.module_from_spec(descriptor)
        descriptor.loader.exec_module(relay)
        names = ("GRAPH_MODE", "DRAFT", "B01", "B02A", "FILES", "OUTPUT", "ARCHIVE")
        with patch.multiple(contract_module, **{name: getattr(contract_module, name) for name in names}):
            c = contract_module
            c.configure_graph()
            upstream = c.read(project / c.B01 / "FREEZE.json")
            paths = c.source_paths(project)
            with tempfile.TemporaryDirectory(dir=task / "reports/ab_b/B02a") as tmp:
                fixture = Path(tmp)
                parent = fixture / c.B01
                parent.mkdir(parents=True)
                (parent / "notebook.ipynb").write_bytes((project / c.B01 / "notebook.ipynb").read_bytes())
                (parent / "ACCEPTANCE.json").write_text("{}")
                spec = c.read(c.DRAFT)
                spec.update(schema="ab-b-b02a-graph-frozen-v1", execution_enabled=True,
                    B01_acceptance=c.proof(parent / "ACCEPTANCE.json"),
                    sources_sha256={n: sha256(p.read_text(encoding="utf8").encode()).hexdigest() for n,p in paths.items()})
                spec["contract_id"] = sha256(json.dumps(spec,sort_keys=True,separators=(",", ":")).encode()).hexdigest()
                accepted = dict(publication=dict(uploaded=dict(sha256=digest("fixture-not-acceptance"))))
                with patch.object(c, "admitted_parent", return_value=(upstream, accepted)), patch.object(c, "source_paths", return_value=paths):
                    c.build_notebook(fixture, spec, 1, fixture / "package")
                code = "".join(c.read(fixture / "package/notebook.ipynb")["cells"][0]["source"])
                compile(code, "graph-notebook-fixture", "exec")
                calls = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call)
                         and isinstance(n.func, ast.Name) and n.func.id == "cloud_job"]
                self.assertEqual(len(calls), 1)
                embedded = ast.literal_eval(calls[0].args[0])
                profile = relay.output_profile(f"ab-b-b02a-{spec['contract_id'][:12]}-s01")
                self.assertEqual(profile[0], "B02A")
                self.assertEqual((embedded["result_name"], embedded["archive_name"]), profile[1:3])
                self.assertIn("libEGL_mesa.so.0", code)


def episode(root, arm, status, controls):
    queries = (controls + 5) // 6
    return dict(root_id=root, arm=arm, status=status, controls=controls, queries=queries,
                nfe=25 * queries if arm == "ddim25" else 0,
                physical_root_sha256=digest(root), trace_sha256=digest(f"{root}:{arm}"))


def draw(seed, x, *, legal=True):
    # Deliberately out of bounds on the unserved raw first and last lanes.
    raw = [[8.0, 8.0]] + [[x, 0.0] for _ in range(6)] + [[9.0, 9.0] for _ in range(9)]
    values = struct.pack("<32f", *(v for xy in raw for v in xy))
    return dict(seed=seed, raw=raw, legal=legal, raw_sha256=sha256(values).hexdigest(),
                served_sha256=sha256(values[8:56]).hexdigest())


def fixture():
    roots = []
    contract = dict(contract_id=digest("frozen-plan"), roots=roots,
                    action_bounds_m=[[-1.0, -1.0], [1.0, 1.0]])
    results = [dict(contract_id=contract["contract_id"], shard=i, episodes=[], samples=[],
                    pending=None, automatic_replay=False) for i in (1, 2)]
    for i in range(24):
        root = f"r{i:02}"
        seeds = [1000 + 4 * i + j for j in range(4)] if i < 8 else []
        roots.append(dict(id=root, reset_seed=2000 + i, shard=1 + i % 2,
                          arm_order=["ddim25", "fte6"] if i % 2 == 0 else ["fte6", "ddim25"],
                          draw_at_step=120 if seeds else None, sample_seeds=seeds))
        result = results[i % 2]
        result["episodes"].extend((
            episode(root, "ddim25", "SUCCESS", 201) if i < 14 else episode(root, "ddim25", "TIMEOUT", 1000),
            episode(root, "fte6", "SUCCESS", 120 if i == 0 else 121) if i < 8 or 14 <= i < 18
            else episode(root, "fte6", "TIMEOUT", 1000),
        ))
        if i == 0:
            result["samples"].append(dict(root_id=root, status="CUT_UNAVAILABLE", step=120, draws=[]))
        elif seeds:
            result["samples"].append(dict(
                root_id=root, status="COMPLETE", step=120, physical_root_sha256=digest(root),
                observation_sha256=digest(f"{root}:obs"), integration_sha256=digest(f"{root}:state"),
                draws=[draw(seed, 2.0 if j == 3 and i == 1 else j / 8, legal=not (j == 3 and i == 1))
                       for j, seed in enumerate(seeds)],
            ))
    for result in results:
        update_accounting(result)
    return contract, results


def update_accounting(result):
    sampled = {row["root_id"]: len(row["draws"]) for row in result["samples"]}
    total = Counter()
    for row in result["episodes"]:
        controls, queries = row["controls"], row["queries"]
        teacher = row["arm"] == "ddim25"
        draws = 0 if teacher else sampled.get(row["root_id"], 0)
        row["attempts"] = dict(controls=controls, physics_steps=50 * controls,
                               teacher_queries=(queries if teacher else 0) + draws,
                               teacher_nfe=row["nfe"] + 25 * draws, fte_queries=0 if teacher else queries,
                               resets=1, optimizer_updates=0)
        total.update(row["attempts"])
    result["counts"] = dict(total)


class B02aSummaryTest(unittest.TestCase):
    def test_clean_pair_screen_and_query_only_samples(self):
        contract, results = fixture()
        result = summarize(contract, reversed(results))
        self.assertEqual(result, summarize(contract, results))
        self.assertEqual(result["teacher_screen"]["status"], "PASS")
        self.assertEqual(result["paired"]["cells"],
                         dict(both_success=8, teacher_only=6, student_only=4, both_failure=6))
        self.assertEqual(result["paired"]["difference_planned_bounds"], [2 / 24, 2 / 24])
        self.assertAlmostEqual(result["paired"]["mcnemar_two_sided_descriptive"], 0.75390625)
        lo, hi = result["paired"]["paired_bootstrap_95_descriptive"]
        self.assertLess(lo, 0)
        self.assertGreater(hi, 2 / 24)
        self.assertEqual(result["rng"]["cut_counts"], dict(COMPLETE=7, CUT_UNAVAILABLE=1,
                                                          TECHNICAL_UNKNOWN=0, NOT_RUN=0))
        self.assertEqual(result["rng"]["observed_draws"], 28)
        self.assertEqual(result["rng"]["legal_draws"], 27)
        first_complete = result["rng"]["cuts"][1]
        self.assertEqual(len(first_complete["within_cut_legal_pairs"]), 3)
        self.assertEqual(first_complete["within_cut_legal_pairs"][0]["rms_m"], 0.125)
        self.assertEqual(result["rng"]["between_complete_cut_means_rms_m"]["pairs"], 21)
        self.assertEqual(result["accounting"]["issues"], [])
        self.assertEqual(result["reported_costs"]["teacher_queries"],
                         result["accounting"]["attempted_costs"]["teacher_queries"])
        self.assertEqual(result["accounting"]["attempted_costs"]["optimizer_updates"], 0)

    def test_clean_miss_and_inclusive_half_threshold(self):
        contract, results = fixture()
        for shard in results:
            for row in shard["episodes"]:
                if row["arm"] == "ddim25" and row["root_id"] in {"r12", "r13"}:
                    row.update(episode(row["root_id"], "ddim25", "TIMEOUT", 1000))
            update_accounting(shard)
        miss = summarize(contract, results)
        self.assertEqual(miss["teacher_screen"]["status"], "MISS")
        self.assertEqual(miss["teacher_screen"]["reasons"], ["no_positive_paired_difference"])
        for row in results[1]["episodes"]:
            if row["arm"] == "fte6" and row["root_id"] == "r15":
                row.update(episode("r15", "fte6", "TIMEOUT", 1000))
        update_accounting(results[1])
        self.assertEqual(summarize(contract, results)["teacher_screen"]["status"], "PASS")

    def test_known_members_constrain_missing_bounds(self):
        contract, results = fixture()
        for row in results[0]["episodes"]:
            if (row["root_id"], row["arm"]) == ("r08", "fte6"):
                row["status"] = "TECHNICAL_UNKNOWN"
            if (row["root_id"], row["arm"]) == ("r22", "ddim25"):
                row.update(status="INELIGIBLE_INITIAL", controls=0, queries=0, nfe=0)
        results[1]["episodes"] = [row for row in results[1]["episodes"]
                                  if (row["root_id"], row["arm"]) != ("r23", "ddim25")]
        for shard in results:
            update_accounting(shard)
        result = summarize(contract, results)
        self.assertEqual(result["teacher_screen"]["status"], "INCONCLUSIVE")
        self.assertEqual(result["paired"]["complete"], 21)
        self.assertEqual(result["paired"]["difference_planned_bounds"], [1 / 24, 4 / 24])
        self.assertEqual(result["arms"]["ddim25"]["status_counts"]["INELIGIBLE_INITIAL"], 1)
        self.assertEqual(result["arms"]["ddim25"]["status_counts"]["NOT_RUN"], 1)
        self.assertEqual(result["arms"]["fte6"]["status_counts"]["TECHNICAL_UNKNOWN"], 1)

    def test_mid_chunk_envelope_refusal_is_valid_failure_and_blocks_gate(self):
        contract, results = fixture()
        for row in results[0]["episodes"]:
            if (row["root_id"], row["arm"]) == ("r08", "fte6"):
                row.update(episode("r08", "fte6", "ACTION_OUT_OF_ENVELOPE", 5))
        update_accounting(results[0])
        result = summarize(contract, results)
        self.assertEqual(result["paired"]["complete"], 24)
        self.assertEqual(result["teacher_screen"]["status"], "INCONCLUSIVE")
        self.assertIn("episode_action_envelope_refusal", result["teacher_screen"]["reasons"])

    def test_cut_availability_must_match_fte_terminal_boundary(self):
        contract, results = fixture()
        for row in results[0]["episodes"]:
            if (row["root_id"], row["arm"]) == ("r00", "fte6"):
                row.update(episode("r00", "fte6", "SUCCESS", 121))
        update_accounting(results[0])
        result = summarize(contract, results)
        self.assertEqual(result["teacher_screen"]["status"], "INCONCLUSIVE")
        self.assertEqual(result["rng"]["unaccounted_cut_roots"], ["r00"])

    def test_pending_and_unexplained_reservations_block_clean_result(self):
        contract, results = fixture()
        results[0]["pending"] = "fte6 control"
        results[0]["counts"]["controls"] += 1
        results[0]["counts"]["physics_steps"] += 50
        result = summarize(contract, results)
        self.assertEqual(result["teacher_screen"]["status"], "INCONCLUSIVE")
        self.assertEqual({issue["issue"] for issue in result["accounting"]["issues"]},
                         {"pending_reservation", "shard_attempt_mismatch"})
        self.assertEqual(result["accounting"]["attempted_costs"]["controls"],
                         result["reported_costs"]["controls"] + 1)
        self.assertEqual(set(result["accounting"]["attempted_costs"]), set(COST_FIELDS))

    def test_empty_inputs_preserve_all_planned_denominators(self):
        contract, _ = fixture()
        result = summarize(contract, [])
        self.assertEqual(result["teacher_screen"]["status"], "INCONCLUSIVE")
        self.assertEqual(result["missing_shards"], [1, 2])
        self.assertEqual(result["paired"]["difference_planned_bounds"], [-1, 1])
        self.assertIsNone(result["paired"]["difference_complete"])
        self.assertEqual(result["rng"]["cut_counts"]["NOT_RUN"], 8)

    def test_pre_worker_failure_does_not_invent_attempted_cost(self):
        contract, results = fixture()
        results[0].update(episodes=[], samples=[], counts={}, pending="worker_not_committed",
                          failure={"type": "TimeoutError"})
        result = summarize(contract, results)
        self.assertEqual(result["teacher_screen"]["status"], "INCONCLUSIVE")
        self.assertEqual(result["accounting"]["shards_with_attempted_counts"], [2])
        self.assertEqual({issue["issue"] for issue in result["accounting"]["issues"]},
                         {"pending_reservation", "shard_worker_failure", "attempted_counters_unavailable"})

    def test_rejects_mismatched_physical_pair_and_replayed_shard(self):
        contract, results = fixture()
        results[0]["episodes"][0]["physical_root_sha256"] = digest("different physical reset")
        with self.assertRaisesRegex(ValueError, "mismatched or reused"):
            summarize(contract, results)
        with self.assertRaisesRegex(ValueError, "duplicate shard"):
            summarize(contract, [results[0], results[0]])

    def test_rejects_rng_chunk_substitution(self):
        contract, results = fixture()
        results[1]["samples"][0]["draws"][0]["raw"][1][0] = 0.5
        with self.assertRaisesRegex(ValueError, "chunk bytes or envelope"):
            summarize(contract, results)


class StudentStateDiagnosticTests(unittest.TestCase):
    def test_plateau_cut_and_single_capture_budget_are_fixed(self):
        task = Path(__file__).resolve().parents[2]
        proposal = json.loads((task / "reports/ab_b/B02a/GRAPH_STUDENT_STATE_DIAGNOSIS_DRAFT.json").read_bytes())
        limits = contract_module.validate_student_state(proposal)
        self.assertEqual((limits["controls"], limits["teacher_queries"], limits["teacher_nfe"]), (6992, 500, 12504))
        changed = copy.deepcopy(proposal)
        changed["root_order"][0]["cut_after_executed_control"] = 120
        with self.assertRaisesRegex(ValueError, "cut or original deadline"):
            contract_module.validate_student_state(changed)
        changed = copy.deepcopy(proposal)
        changed["limits"]["teacher_preparation_nfe"] = 0
        with self.assertRaisesRegex(ValueError, "finite budget"):
            contract_module.validate_student_state(changed)

    @staticmethod
    def environment(step=0):
        env = SimpleNamespace(current_step=step, mocap_id=0,
                              data=SimpleNamespace(mocap_pos=np.zeros((1, 3), dtype=np.float64)))

        def advance(action):
            env.current_step += 1
            env.data.mocap_pos[0, :2] = action
            return {"index": env.current_step}, 0, False, env.current_step == 1000, dict(dxy=.1, dyaw=10.)

        env.step = advance
        return env

    def history(self, previous, current, *, previous_step, current_step):
        self.assertEqual(previous_step, max(0, current_step - 1))
        self.assertEqual(current["index"], current_step)
        return [previous, current], f"obs-{current_step}"

    def test_reset_query_uses_duplicated_frame_zero_and_cut_queue_is_empty(self):
        env = self.environment()
        ledger = SimpleNamespace(spec={"action_bounds_m": [[.075, -.17], [.39, .17]]},
                                 guard=MagicMock(), reserve=MagicMock(), finish=MagicMock())
        policy = SimpleNamespace(chunk=MagicMock(return_value=np.tile(np.array([.2, 0], np.float32), (6, 1))))
        trace = io.StringIO()
        with patch.object(worker, "prepare_history", side_effect=self.history), patch.object(
                worker, "integration", side_effect=lambda e, _: np.array([e.current_step], np.int64)):
            _, pending, status = worker.diagnostic_advance(
                env, None, ledger, policy, None, "fte6", [{"index": 0}, {"index": 0}], 6, trace)
        self.assertEqual((env.current_step, len(pending), status), (6, 0, "CUT_REACHED"))
        self.assertEqual(policy.chunk.call_count, 1)
        self.assertEqual(sum(json.loads(s)["kind"] == "control" for s in trace.getvalue().splitlines()), 6)

    def test_reference_query_difference_stops_before_any_control(self):
        env = self.environment()
        ledger = SimpleNamespace(spec={"action_bounds_m": [[.075, -.17], [.39, .17]]},
                                 guard=MagicMock(), reserve=MagicMock(), finish=MagicMock())
        policy = SimpleNamespace(chunk=lambda _: np.tile(np.array([.2, 0], np.float32), (6, 1)))
        reference = {"queries": {"0": dict(raw_sha256="wrong")}, "controls": []}
        with patch.object(worker, "prepare_history", side_effect=self.history):
            with self.assertRaises(worker.ReplayMismatch) as error:
                worker.diagnostic_advance(env, None, ledger, policy, None, "fte6",
                                          [{"index": 0}, {"index": 0}], 6, io.StringIO(), reference)
        self.assertEqual(error.exception.details["field"], "raw_sha256")
        self.assertEqual(env.current_step, 0)
        ledger.finish.assert_called_once()

    def test_last_query_executes_only_remaining_original_deadline_lanes(self):
        env = self.environment(996)
        ledger = SimpleNamespace(spec={"action_bounds_m": [[.075, -.17], [.39, .17]]},
                                 guard=MagicMock(), reserve=MagicMock(), finish=MagicMock())
        raw = np.tile(np.array([.2, 0], np.float32), (6, 1))
        raw[4:] = 10  # Terminal padding has no executed lane.
        policy = SimpleNamespace(chunk=lambda _: raw)
        trace = io.StringIO()
        with patch.object(worker, "prepare_history", side_effect=self.history), patch.object(
                worker, "integration", side_effect=lambda e, _: np.array([e.current_step], np.int64)):
            _, pending, status = worker.diagnostic_advance(
                env, None, ledger, policy, None, "fte6", [{"index": 995}, {"index": 996}], 1000, trace)
        self.assertEqual((env.current_step, len(pending), status), (1000, 0, "TIMEOUT"))
        self.assertEqual(json.loads(trace.getvalue().splitlines()[0])["eligible_lanes"], 4)

    def test_trace_creation_error_preserves_first_failure_and_result(self):
        task = Path(__file__).resolve().parents[2]
        raw = json.dumps({"r1": {}}).encode()
        with tempfile.TemporaryDirectory(dir=task / "reports/ab_b/B02a") as temporary:
            output = Path(temporary)
            (output / "r1_DIAGNOSTIC_TRACE.jsonl").mkdir()
            ledger = SimpleNamespace(output=output, counts={}, pending=None, spec=dict(
                roots=[dict(root_id="r1", cut_after_executed_control=120)],
                reference_rows_zlib_base64=base64.b64encode(zlib.compress(raw)).decode(),
                reference_rows_sha256=sha256(raw).hexdigest()))
            rows = worker.student_state_episodes(None, None, None, ledger, None, None)
            self.assertEqual(len(rows), 1)
            self.assertIn(rows[0]["failure"]["type"], ("PermissionError", "IsADirectoryError"))
            self.assertIsNone(rows[0]["trace_sha256"])
            self.assertEqual(rows[0]["fte_replay_status"], "TECHNICAL_UNKNOWN")
            self.assertTrue((output / "r1_DIAGNOSTIC.json").is_file())

    def test_cloud_failure_collects_committed_diagnosis_and_keeps_untouched_roots(self):
        task = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=task / "reports/ab_b/B02a") as temporary:
            working = Path(temporary) / "working"
            working.mkdir()
            evidence = working / "B02A_EVIDENCE"

            def setup(spec, scratch):
                evidence.mkdir()
                (evidence / "r1_DIAGNOSTIC.json").write_text(json.dumps(dict(
                    root_id="r1", teacher_status="SUCCESS", fte_replay_status="EXACT_ARCHIVED_REPLAY")))
                (evidence / "LEDGER.json").write_text(json.dumps(dict(
                    counts=dict(controls=1880, teacher_queries=147), pending="r2 reset")))
                return Path(sys.executable), {}, scratch / "scene", scratch / "teacher.json", None

            native = SimpleNamespace(digest=lambda p: sha256(p.read_bytes()).hexdigest(),
                                     exact_file=lambda *a: working / "heads/AB_A_FTE_MANIFEST.json")
            runtime = SimpleNamespace(setup=setup)
            signals = SimpleNamespace(SIGALRM=14, signal=MagicMock(), alarm=MagicMock())
            spec = dict(contract_id=digest("diagnostic-cloud-fixture"), diagnostic_type="student_state_correction",
                        roots=[dict(root_id=f"r{i}") for i in range(1, 5)],
                        shards=[dict(active_seconds=4000, archive_cap_bytes=1024**2)],
                        latest_compute_start_utc=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
                        so100_files={}, heads_manifest_sha256=digest("heads"),
                        result_name="RESULT.json", archive_name="ARCHIVE.tar")
            actual_path = Path

            def path(value):
                return working if str(value) == "/kaggle/working" else actual_path(value)

            with patch.dict(sys.modules, {"a02_cloud_native": native, "a02_cloud_runtime": runtime, "signal": signals}), patch.object(
                    contract_module, "Path", side_effect=path), patch.object(
                    contract_module, "source_root", working, create=True), patch.object(
                    contract_module.subprocess, "run", side_effect=RuntimeError("worker exited after first root")):
                contract_module.cloud_job(spec, 1)
            result = json.loads((working / "RESULT.json").read_bytes())
            self.assertEqual(result["episodes"][0]["teacher_status"], "SUCCESS")
            self.assertEqual(result["started_uncommitted_roots"], ["r2"])
            self.assertEqual(result["not_run_roots"], ["r3", "r4"])
            self.assertEqual(result["pending"], "r2 reset")
            self.assertEqual(result["counts"]["controls"], 1880)
            self.assertEqual(result["failure"], {"type": "RuntimeError"})
            self.assertIn("r1_DIAGNOSTIC.json", {m["path"] for m in result["archive"]["members"]})


if __name__ == "__main__":
    unittest.main()
