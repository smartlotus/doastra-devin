"""CPU fixtures for exact phase ordering, action bytes and partial accounting."""
from copy import deepcopy
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import MagicMock, Mock, patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "research"))
loader = importlib.util.spec_from_file_location("ab_b.fixed_block_worker", HERE / "worker.py")
worker = importlib.util.module_from_spec(loader)
loader.loader.exec_module(worker)

from ab_b.b02a_worker import WorkStopped
from ab_b.serving import CAMERAS, STATE_NAMES

BOUNDS = [[.075, -.17], [.39, .17]]
FT = np.column_stack([np.full(6, .15), np.arange(6) * .01]).astype(np.float32)
RAW = np.column_stack([np.full(16, .25), np.arange(16) * .01]).astype(np.float32)
CUT = 234


def frame(code):
    return {name: np.full((224, 224, 3), code % 256, dtype=np.uint8) for name in CAMERAS} | {
        name: float(code) for name in STATE_NAMES}


def window(first, second, step):
    return worker.prepare_history(frame(first), frame(second), previous_step=max(0, step - 1), current_step=step)


class Env:
    max_steps = 1000
    mocap_id = 0
    model = SimpleNamespace()

    def __init__(self):
        self.data = SimpleNamespace(mocap_pos=np.zeros((1, 3)))
        self.step_actions = []
        self.current_step = 0
        self.code = 0
        self.fail_at = None

    def reset(self, *, seed):
        self.seed = seed
        self.current_step = self.code = 0
        return frame(0), {}

    def step(self, action):
        self.step_actions.append(action.copy())
        self.current_step += 1
        if self.fail_at == len(self.step_actions):
            raise RuntimeError("native attempt interrupted after entering step")
        self.code += int(round(float(action[0]) * 100))
        self.data.mocap_pos[0, :2] = action
        term = self.current_step == CUT + 7
        return frame(self.code), 0, term, False, {"dxy": .01 if term else .04, "dyaw": 2.}


def integration(env, _):
    return np.array([env.current_step, env.code], dtype=np.float64)


class Ledger(worker.ScreenLedger):
    def __init__(self, output, *_):
        self.output = output
        self.spec = {"action_bounds_m": BOUNDS}
        self.limits = worker.LIMITS
        self.counts = dict.fromkeys(self.limits, 0)
        self.pending = None
        self.stop = False

    def guard(self):
        if self.stop:
            raise WorkStopped("requested STOP")

    def write(self):
        pass


def reference():
    env = Env()
    histories, observation = window(0, 0, 0)
    reset = dict(kind="reset", step=0, physical_root_sha256="root", observation_sha256=observation,
                 integration_sha256=worker.array_sha(integration(env, None)),
                 dxy_m=.04, yaw_deg=2., initially_successful=False)
    histories, observation = window(10, 20, CUT)
    env.current_step = CUT
    env.code = 20
    anchor = dict(step=CUT, observation_sha256=observation, integration_sha256=worker.array_sha(integration(env, None)))
    archived = dict(reset=reset, anchor=anchor, packet={}, result=dict(cut_sha256="cut"),
                    fte_prefix=None, teacher_prefix=None)
    for phase, raw, action, seed in (("fte_prefix", FT, FT, None), ("teacher_prefix", RAW, RAW[1:7], 54321)):
        env.current_step = CUT
        env.code = 20
        prefix = [dict(kind="query", step=CUT, seed=seed, raw=raw.tolist(), raw_sha256=worker.array_sha(raw),
                       served_sha256=worker.array_sha(action), observation_sha256=observation, eligible_lanes=6)]
        prev = 20
        for action_row in action:
            env.step(action_row)
            next_obs = window(prev, env.code, env.current_step)[1]
            prefix.append(dict(kind="control", step=env.current_step, action=action_row.tolist(), success=False,
                               truncated=False, dxy_m=.04, yaw_deg=2., observation_sha256=next_obs,
                               integration_sha256=worker.array_sha(integration(env, None))))
            prev = env.code
        archived[phase] = prefix
    return archived


def fake_restore(env, mj, packet, *, binding):
    assert binding == worker.SOURCE_CONTRACT
    env.current_step, env.code = CUT, 20
    histories, identity = window(10, 20, CUT)
    return histories, np.empty((0, 2), np.float32), dict(input_sha256=identity, native_sha256="data")


class CorrectionTests(TestCase):
    def run_row(self, *, suffix=FT, mismatch=None, stop=False, native_failure=None):
        stream = io.StringIO()
        trace_context = Mock()
        trace_context.__enter__ = Mock(return_value=stream)
        trace_context.__exit__ = Mock(return_value=False)
        output, path = MagicMock(), Mock()
        output.__truediv__ = Mock(return_value=path)
        path.name = "b02ag-r02_CORRECTION_TRACE.jsonl"
        path.open.return_value = trace_context
        path.stat.side_effect = lambda: SimpleNamespace(st_size=len(stream.getvalue().encode()))
        root = dict(root_id="b02ag-r02", reset_seed=940021202, cut_after_executed_control=CUT)
        row = worker.root_row(root)
        archived = reference()
        if mismatch:
            phase, index, field, value = mismatch
            archived[phase][index][field] = value
        env = Env()
        env.fail_at = native_failure
        ledger = Ledger(output)
        ledger.stop = stop
        student = Mock()
        student.chunk.side_effect = [FT, suffix]
        with (patch.object(worker, "integration", integration),
              patch("ab_b.b02a_worker.integration", integration),
              patch.object(worker, "physical_reset_sha", return_value="root"),
              patch.object(worker, "restore", side_effect=fake_restore) as restored,
              patch.object(worker, "commit") as commit,
              patch.object(worker, "digest", side_effect=lambda _: sha256(stream.getvalue().encode()).hexdigest()),
              patch.object(worker.os, "fsync"),
              patch.object(stream, "fileno", return_value=1)):
            worker.correction(env, None, lambda *_, **kw: (False, .04, 2.), ledger, student, root, archived, row)
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        commit.assert_called_once_with(path, row)
        return row, events, env, student, restored

    def test_six_teacher_lanes_and_adjacent_fte_handback(self):
        row, events, env, student, restored = self.run_row()
        self.assertEqual(row["status"], "SUCCESS")
        self.assertIsNone(row["failure"])
        self.assertEqual(row["fte_qualification_status"], "PASS")
        self.assertEqual(row["teacher_prefix_status"], "PASS")
        self.assertEqual(restored.call_count, 2)
        self.assertEqual(student.chunk.call_count, 2)
        np.testing.assert_array_equal(env.step_actions, np.concatenate((FT, RAW[1:7], FT[:1])))
        history = student.chunk.call_args.args[0]
        self.assertEqual([f["Rotation"] for f in history], [145., 170.])
        rows = {p: [r["kind"] for r in events if r["phase"] == p]
                for p in ("fte_qualification", "teacher_prefix", "fte_suffix")}
        self.assertEqual(rows, {"fte_qualification": ["restore", "query"] + ["control"] * 6,
                                "teacher_prefix": ["restore", "stored_teacher_query"] + ["control"] * 6,
                                "fte_suffix": ["query", "control"]})
        self.assertEqual(row["terminal"]["last_control"], events[-2])
        self.assertEqual(row["counts_after"], dict(worker.LIMITS, controls=13, physics_steps=650,
                                                   fte_queries=2, resets=1, restores=2))
        self.assertGreater(row["trace_bytes"], 0)

    def test_suffix_envelope_refusal_is_known_and_spends_no_control(self):
        suffix = FT.copy()
        suffix[0, 0] = .5
        row, events, env, _, _ = self.run_row(suffix=suffix)
        self.assertEqual(row["status"], "ACTION_OUT_OF_ENVELOPE")
        self.assertIsNone(row["failure"])
        self.assertEqual(row["terminal"]["step"], CUT + 6)
        self.assertEqual(row["terminal"]["refusal"], events[-2])
        self.assertEqual(row["terminal"]["last_control"]["phase"], "teacher_prefix")
        self.assertEqual(len(env.step_actions), 12)

    def test_qualification_state_mismatch_prevents_intervention(self):
        row, _, env, student, restored = self.run_row(
            mismatch=("fte_prefix", 1, "integration_sha256", "different"))
        self.assertEqual((row["status"], row["fte_qualification_status"], row["teacher_prefix_status"]),
                         ("INVALID", "INVALID", "NOT_RUN"))
        self.assertEqual(row["failure"]["first_difference"]["field"], "integration_sha256")
        self.assertIsNone(row["pending"])
        self.assertEqual((len(env.step_actions), student.chunk.call_count, restored.call_count), (1, 1, 1))

    def test_teacher_lane_mismatch_stops_before_any_teacher_control(self):
        row, _, env, student, restored = self.run_row(mismatch=("teacher_prefix", 6, "action", [.2, .1]))
        self.assertEqual((row["status"], row["teacher_prefix_status"]), ("INVALID", "INVALID"))
        self.assertEqual((len(env.step_actions), student.chunk.call_count, restored.call_count), (6, 1, 2))

    def test_native_failure_preserves_pending_charge(self):
        row, _, env, student, _ = self.run_row(native_failure=8)
        self.assertEqual((row["status"], row["teacher_prefix_status"]), ("TECHNICAL_UNKNOWN", "TECHNICAL_UNKNOWN"))
        self.assertEqual(row["pending"], "b02ag-r02 teacher_prefix control 236")
        self.assertEqual(row["counts_after"]["controls"], len(env.step_actions))
        self.assertEqual(student.chunk.call_count, 1)

    def test_stop_before_native_work_keeps_root_not_run(self):
        row, events, env, student, restored = self.run_row(stop=True)
        self.assertEqual((row["status"], row["counts_before"], row["counts_after"]),
                         ("NOT_RUN", dict.fromkeys(worker.LIMITS, 0), dict.fromkeys(worker.LIMITS, 0)))
        self.assertEqual((events, env.step_actions, student.chunk.call_count, restored.call_count), ([], [], 0, 0))


class ArchiveTests(TestCase):
    def fixture(self):
        names = ("LEDGER.json", "SHARD_RESULT.json", "TERMINAL.json") + tuple(
            f"{name}_{suffix}" for name, *_ in worker.ROOTS
            for suffix in ("CUT.npz", "DIAGNOSTIC.json", "DIAGNOSTIC_TRACE.jsonl"))
        data = {name: f"fixture/{name}".encode() for name in names}
        pins = [dict(path=name, bytes=len(body), sha256=sha256(body).hexdigest()) for name, body in data.items()]
        blob = io.BytesIO()
        with tarfile.open(fileobj=blob, mode="w") as tar:
            for name, body in data.items():
                member = tarfile.TarInfo(name)
                member.size = len(body)
                tar.addfile(member, io.BytesIO(body))
        return data, pins, blob.getvalue()

    def test_exact_all_member_pins(self):
        data, pins, blob = self.fixture()
        self.assertEqual(worker.read_archive(io.BytesIO(blob), {"members": pins}), data)
        tampered = deepcopy(pins)
        tampered[-1]["sha256"] = "0" * 64
        with self.assertRaisesRegex(worker.InvalidEvidence, "member content differs"):
            worker.read_archive(io.BytesIO(blob), {"members": tampered})
        with self.assertRaisesRegex(worker.InvalidEvidence, "member inventory differs"):
            worker.read_archive(io.BytesIO(blob), {"members": pins + pins[:1]})


if __name__ == "__main__":
    main()
