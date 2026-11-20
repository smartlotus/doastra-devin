"""Isolated synthetic counterexamples; no native/model/provider operations."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import unittest
from unittest.mock import patch, MagicMock

spec = importlib.util.spec_from_file_location("behavior_worker", Path(__file__).with_name("worker.py"))
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


def fixture(controls=3, status="TIMEOUT"):
    names = ["world", "T_block", "T_sign", *w.ROBOT_NAMES]
    n = len(names)
    mapping = dict(nbody=n, ngeom=n, nsite=2, nq=1, nv=1, body_names=names,
                   geom_names=["g_"+v for v in names], geom_bodyid=list(range(n)),
                   site_names=["T_block_anchor", "T_sign_anchor"], site_bodyid=[1, 2])
    row = dict(controls=controls, status=status, endpoint_id="endpoint", evaluation_root_id="root", reset_seed=123,
               queries=(controls+5)//6, physical_root_sha256="a"*64)
    records, trace = [], []
    for i in range(controls+1):
        positions = [[0., 0., 0.] for _ in names]
        positions[1] = [i*.001, 0., 0.]
        positions[2] = [.1, 0., 0.]
        positions[names.index("Fixed_Jaw")] = [0., i*.002, 0.]
        positions[names.index("Moving_Jaw")] = [0., 0., i*.003]
        kind = "control" if i else "reset"
        records.append(dict(kind=kind, step=i, time=.1*i, before_state_sha256="b"*64, after_state_sha256="b"*64,
                            qpos=[999.], qvel=[0.], body_xpos=positions, body_xquat=[[1., 0., 0., 0.] for _ in names],
                            site_xpos=[positions[1], positions[2]], contacts=[]))
        trace.append(dict(kind=kind, step=i, integration_sha256="b"*64, physical_root_sha256="a"*64))
    trace.append(dict(kind="terminal", status=status))
    return row, records, mapping, trace


def contact(a, b):
    return dict(geom1=a, geom2=b, dist=0., pos=[0., 0., 0.], frame=[0.]*9)


class BehaviorTests(unittest.TestCase):
    def test_numeric_units_and_all_steps(self):
        args = fixture()
        result = w.episode_summary(*args)
        self.assertAlmostEqual(result["block_planar_motion"]["final_displacement_mm"], 3.)
        self.assertAlmostEqual(result["block_planar_motion"]["sampled_path_mm"], 3.)
        self.assertAlmostEqual(result["goal_anchor_xy"]["baseline_mm"], 100.)
        self.assertAlmostEqual(result["goal_anchor_xy"]["final_mm"], 97.)
        self.assertAlmostEqual(result["jaws"]["Moving_Jaw"]["xyz_motion"]["final_displacement_mm"], 9.)
        self.assertEqual(len(result["timeline"]), 4)
        self.assertEqual(len(result["timeline_columns"]), len(result["timeline"][0]))
        self.assertEqual(result["sampled_robot_block_contact"]["postcontrol_count"], 0)

    def test_descriptive_interval_deltas_reconcile_and_zero_exposure_is_missing(self):
        args = fixture(3)
        robot = args[2]["body_names"].index("Fixed_Jaw")
        args[1][0]["contacts"] = [contact(1, robot)]
        args[1][2]["contacts"] = [contact(1, robot)]
        value = w.episode_summary(*args)["descriptive_goal_delta_by_postcontrol_contact"]
        self.assertEqual(value["sampled_contact"]["interval_count"], 1)
        self.assertEqual(value["no_sampled_contact"]["interval_count"], 2)
        self.assertAlmostEqual(value["sampled_contact"]["sum_goal_error_delta_mm"], -1.)
        self.assertAlmostEqual(value["no_sampled_contact"]["sum_goal_error_delta_mm"], -2.)
        self.assertAlmostEqual(value["reconciled_final_minus_baseline_mm"], -3.)
        zero = w.episode_summary(*fixture(0, "ACTION_OUT_OF_ENVELOPE"))["descriptive_goal_delta_by_postcontrol_contact"]
        for group in ("sampled_contact", "no_sampled_contact"):
            self.assertEqual(zero[group]["interval_count"], 0)
            self.assertEqual(zero[group]["sum_goal_error_delta_mm"], 0.)
            self.assertIsNone(zero[group]["mean_goal_error_delta_mm"])

    def test_zero_control_refusal_is_retained_with_missing_exposure_fraction(self):
        result = w.episode_summary(*fixture(0, "ACTION_OUT_OF_ENVELOPE"))
        self.assertEqual(result["original_status"], "ACTION_OUT_OF_ENVELOPE")
        self.assertEqual(result["states"], 1)
        self.assertIsNone(result["sampled_robot_block_contact"]["postcontrol_fraction"])
        self.assertIsNone(result["sampled_robot_block_contact"]["first_postcontrol_step"])

    def test_early_success_and_initial_ineligible_are_not_padded(self):
        for n, status in ((1, "SUCCESS"), (0, "INELIGIBLE_INITIAL")):
            result = w.episode_summary(*fixture(n, status))
            self.assertEqual(result["original_status"], status)
            self.assertEqual(len(result["timeline"]), n+1)

    def test_reset_contact_excluded_and_multiple_pairs_count_one_sample(self):
        args = fixture(5)
        robot = args[2]["body_names"].index("Fixed_Jaw")
        for step in (0, 1, 2, 4):
            args[1][step]["contacts"] = [contact(1, robot), contact(robot, 1), contact(1, 0)]
        value = w.episode_summary(*args)["sampled_robot_block_contact"]
        self.assertEqual(value["reset_pair_count"], 2)
        self.assertEqual(value["postcontrol_count"], 3)
        self.assertEqual(value["postcontrol_fraction"], .6)
        self.assertEqual(value["runs_inclusive"], [[1, 2], [4, 4]])

    def test_body_path_is_not_net_displacement_or_clock(self):
        args = fixture(2)
        args[1][2]["body_xpos"][1] = [0., 0., 0.]
        value = w.episode_summary(*args)["block_planar_motion"]
        self.assertEqual(value["final_displacement_mm"], 0.)
        self.assertAlmostEqual(value["sampled_path_mm"], 2.)
        args[1][1]["body_xpos"][1] = [0., 0., 0.]
        self.assertEqual(w.episode_summary(*args)["block_planar_motion"]["sampled_path_mm"], 0.)

    def test_qpos_does_not_replace_derived_pose(self):
        args = fixture()
        a = w.episode_summary(*args)
        for row in args[1]:
            row["qpos"] = [-1000000.]
        self.assertEqual(a, w.episode_summary(*args))

    def test_rejects_mutation_and_broken_control_link(self):
        for key, index in (("before_state_sha256", 1), ("after_state_sha256", 0)):
            args = fixture()
            args[1][index][key] = "c"*64
            with self.assertRaisesRegex(ValueError, "mutation or integration"):
                w.episode_summary(*args)
        args = fixture()
        args[3][1]["integration_sha256"] = "d"*64
        with self.assertRaisesRegex(ValueError, "integration"):
            w.episode_summary(*args)

    def test_rejects_missing_state_nonfinite_unknown_and_wrong_terminal(self):
        for change in (lambda a: a[1].pop(), lambda a: a[1][1]["body_xpos"][1].__setitem__(0, float("nan")),
                       lambda a: a[0].__setitem__("status", "TECHNICAL_UNKNOWN"),
                       lambda a: a[3][-1].__setitem__("status", "SUCCESS")):
            args = fixture()
            change(args)
            with self.assertRaises(ValueError):
                w.episode_summary(*args)

    def test_rejects_wrong_actual_names_address_contact_and_time(self):
        changes = [lambda a: a[2]["body_names"].__setitem__(1, "guessed_block"),
                   lambda a: a[2]["site_bodyid"].__setitem__(0, 0),
                   lambda a: a[1][1]["contacts"].append(contact(1, 999)),
                   lambda a: a[1][1].__setitem__("time", .2)]
        for change in changes:
            args = fixture()
            change(args)
            with self.assertRaises(ValueError):
                w.episode_summary(*args)

    def test_output_budget_full_24_thousand_control_timelines(self):
        result = w.episode_summary(*fixture(1000))
        size = len(json.dumps(result, separators=(",", ":"), allow_nan=False).encode())
        self.assertLess(size*24 + 1024*1024, w.MAX_ARCHIVE_BYTES)

    def test_stream_both_compressed_and_raw_pins(self):
        raw = b'{"step":0}\n'
        body = w.gzip.compress(raw)
        self.assertEqual(w.checked_stream({"x": body}, "x", w.proof(body), w.proof(raw)), [{"step": 0}])
        for cp, rp in ((w.proof(b"wrong"), w.proof(raw)), (w.proof(body), w.proof(b"wrong"))):
            with self.assertRaises(ValueError):
                w.checked_stream({"x": body}, "x", cp, rp)

    def test_archive_full_byte_and_member_digest(self):
        body = b'original'
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo("record.json")
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
        archive_body = buf.getvalue()
        pin = dict(w.proof(archive_body), members=[dict(path="record.json", **w.proof(body))])
        class MemoryPath:
            def stat(self):
                return type("Stat", (), {"st_size": len(archive_body)})()
            def open(self, *_):
                return io.BytesIO(archive_body)
        original = tarfile.open
        def opened(*_, **__):
            return original(fileobj=io.BytesIO(archive_body), mode="r:")
        with patch.object(w.tarfile, "open", opened):
            self.assertEqual(w.load_archive(MemoryPath(), pin, lambda: None), {"record.json": body})
            wrong = copy.deepcopy(pin)
            wrong["members"][0]["sha256"] = "a"*64
            with self.assertRaisesRegex(ValueError, "member full digest"):
                w.load_archive(MemoryPath(), wrong, lambda: None)
            wrong = copy.deepcopy(pin)
            wrong["sha256"] = "a"*64
            with self.assertRaisesRegex(ValueError, "archive digest"):
                w.load_archive(MemoryPath(), wrong, lambda: None)

    def test_full24_cell_run_preserves_zero_control_refusal_and_pairing(self):
        roots = {"r"+str(i): str(i)*64 for i in range(1, 7)}
        endpoints = ["e"+str(i) for i in range(1, 5)]
        source_body = b"archive fixture identity"
        path = MagicMock()
        path.is_file.return_value = True
        path.stat.return_value.st_size = len(source_body)
        path.open.side_effect = lambda *_: io.BytesIO(source_body)
        source_archives = []
        archives = []
        for shard, endpoint in enumerate(endpoints, 1):
            members, evaluations = {}, []
            for i, (root, physical) in enumerate(roots.items()):
                row, records, mapping, trace = fixture(0 if i == 0 else 1, "ACTION_OUT_OF_ENVELOPE" if i == 0 else "SUCCESS")
                row.update(endpoint_id=endpoint, evaluation_root_id=root, physical_root_sha256=physical)
                trace[0]["physical_root_sha256"] = physical
                def stream(name, values):
                    raw = b"\n".join(json.dumps(v).encode() for v in values)+b"\n"
                    zipped = w.gzip.compress(raw)
                    members[name] = zipped
                    return dict(file=name, compressed=w.proof(zipped), raw_bytes=len(raw), raw_sha256=w.proof(raw)["sha256"])
                row["observer"] = stream(root+"_physics.gz", records)
                pin = stream(root+"_trace.gz", trace)
                row.update(trace_file=pin["file"], compressed_trace=pin["compressed"], trace_bytes=pin["raw_bytes"], trace_sha256=pin["raw_sha256"])
                evaluations.append(row)
            detail = dict(contract_id="f"*64, shard=shard, mode="formal", status="COMPLETE", pending=None, failure=None,
                          physical_roots=roots, evaluations=evaluations)
            members.update({"SHARD_RESULT.json": json.dumps(detail).encode(), "PHYSICS_MODEL_MAP.json": json.dumps(mapping).encode()})
            archives.append(members)
            source_archives.append(dict(contract_id="f"*64, shard=shard, endpoint_id=endpoint,
                                        archive=dict(name="source.tar", **w.proof(source_body))))
        spec = dict(archive_sources=source_archives, formal_contract_id="f"*64, endpoints=[dict(id=e) for e in endpoints],
                    evaluation_roots=[dict(id=r) for r in roots], expected_physical_roots=roots)
        output = MagicMock()
        output.__truediv__.return_value.exists.return_value = False
        written = []
        with patch.object(w.Path, "rglob", return_value=[path]), patch.object(w, "load_archive", side_effect=archives), patch.object(w, "write", side_effect=lambda p,v: written.append(v)):
            result = w.run(spec, output, w.time.monotonic()+10)
        self.assertEqual(result["original_cells"], 24)
        self.assertEqual(result["physical_units"], 6)
        self.assertEqual(sum(r["original_status"] == "ACTION_OUT_OF_ENVELOPE" for r in result["rows"]), 4)
        self.assertEqual(len(written), 25)
        spec["archive_sources"] = spec["archive_sources"][:3]
        with self.assertRaisesRegex(ValueError, "four genuine"):
            w.run(spec, output, w.time.monotonic()+10)



if __name__ == "__main__":
    unittest.main()
