"""CPU-only long-prefix fixtures; no native120 replay or model claim."""
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest import TestCase, main
from unittest.mock import MagicMock, Mock, patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PACKAGE = "_long120_cpu_fixture_ab_b"
package = ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "research" / "ab_b")]
sys.modules[PACKAGE] = package


def load(name, path):
    spec = importlib.util.spec_from_file_location(f"{PACKAGE}.{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = load("fixed_block_worker", HERE.parent / "fixed_block_correction" / "worker.py")
worker = load("long_block_worker", HERE / "worker.py")
native = sys.modules[f"{PACKAGE}.b02a_worker"]
serving = sys.modules[f"{PACKAGE}.serving"]
CUT = 234
BOUNDS = [[.075, -.17], [.39, .17]]
FT = np.column_stack([np.full(6, .15), np.arange(6) * .01]).astype(np.float32)
RAW = np.column_stack([np.full(16, .25), np.arange(16) * .01]).astype(np.float32)


def frame(code):
    return {name: np.full((224, 224, 3), code % 256, dtype=np.uint8) for name in serving.CAMERAS} | {
        name: float(code) for name in serving.STATE_NAMES}


def history(first, second, step):
    return base.prepare_history(frame(first), frame(second), previous_step=max(0, step - 1), current_step=step)


def integration(env, _):
    return np.array([env.current_step, env.code], dtype=np.float64)


class Env:
    max_steps, mocap_id = 1000, 0
    model = SimpleNamespace()

    def __init__(self):
        self.data = SimpleNamespace(mocap_pos=np.zeros((1, 3)))
        self.current_step = self.code = 0
        self.step_actions = []
        self.fail_at = self.stop_at = None
        self.on_stop = lambda: None

    def reset(self, *, seed):
        self.current_step = self.code = 0
        return frame(0), {}

    def step(self, action):
        self.step_actions.append(action.copy())
        self.current_step += 1
        if self.fail_at == len(self.step_actions):
            raise RuntimeError("native attempt interrupted")
        self.code += int(round(float(action[0]) * 100))
        self.data.mocap_pos[0, :2] = action
        if self.stop_at == len(self.step_actions):
            self.on_stop()
        term = self.current_step == CUT + 121
        return frame(self.code), 0, term, False, {"dxy": .01 if term else .04, "dyaw": 2.}


class Ledger(base.ScreenLedger):
    def __init__(self, output, *_):
        self.output, self.spec, self.limits = output, {"action_bounds_m": BOUNDS}, worker.LIMITS
        self.counts = dict.fromkeys(self.limits, 0)
        self.pending = None
        self.stop = False

    def guard(self):
        if self.stop:
            raise native.WorkStopped("requested STOP")

    def write(self):
        pass


@lru_cache(maxsize=1)
def reference():
    env = Env()
    _, observation = history(0, 0, 0)
    reset = dict(kind="reset", step=0, physical_root_sha256="root", observation_sha256=observation,
                 integration_sha256=base.array_sha(integration(env, None)),
                 dxy_m=.04, yaw_deg=2., initially_successful=False)
    _, observation = history(10, 20, CUT)
    env.current_step, env.code = CUT, 20
    archived = dict(reset=reset, packet={}, result=dict(cut_sha256="cut"),
                    anchor=dict(step=CUT, observation_sha256=observation,
                                integration_sha256=base.array_sha(integration(env, None))))
    for key, raw, count, seed in (("fte_prefix", FT, 1, None), ("teacher_prefix_blocks", RAW, 20, 54321)):
        env.current_step, env.code = CUT, 20
        prev, obs, groups = 20, observation, []
        for block in range(count):
            actions = raw[1:7] if seed is not None else raw
            group = [dict(kind="query", step=env.current_step, seed=seed, raw=raw.tolist(),
                          raw_sha256=base.array_sha(raw), served_sha256=base.array_sha(actions),
                          observation_sha256=obs, eligible_lanes=6)]
            for action in actions:
                env.step(action)
                _, obs = history(prev, env.code, env.current_step)
                group.append(dict(kind="control", step=env.current_step, action=action.tolist(), success=False,
                                  truncated=False, dxy_m=.04, yaw_deg=2., observation_sha256=obs,
                                  integration_sha256=base.array_sha(integration(env, None))))
                prev = env.code
            groups.append(group)
        archived[key] = groups[0] if key == "fte_prefix" else groups
    archived["teacher_prefix"] = archived["teacher_prefix_blocks"][0]
    return archived


def fake_restore(env, mj, packet, *, binding):
    assert binding == base.SOURCE_CONTRACT
    env.current_step, env.code = CUT, 20
    window, observation = history(10, 20, CUT)
    return window, np.empty((0, 2), np.float32), dict(input_sha256=observation, native_sha256="data")


class LongPrefixTests(TestCase):
    def run_row(self, *, suffix=FT, mutate=None, stop=False, stop_at=None, fail_at=None):
        stream = io.StringIO()
        context = Mock()
        context.__enter__ = Mock(return_value=stream)
        context.__exit__ = Mock(return_value=False)
        output, path = MagicMock(), Mock()
        output.__truediv__ = Mock(return_value=path)
        path.name = "b02ag-r02_CORRECTION_TRACE.jsonl"
        path.open.return_value = context
        path.stat.side_effect = lambda: SimpleNamespace(st_size=len(stream.getvalue().encode()))
        root = dict(root_id="b02ag-r02", reset_seed=940021202, cut_after_executed_control=CUT)
        archived = deepcopy(reference())
        if mutate:
            mutate(archived)
        row = worker.root_row(root)
        env, ledger, student = Env(), Ledger(output), Mock()
        ledger.stop = stop
        env.fail_at, env.stop_at, env.on_stop = fail_at, stop_at, lambda: setattr(ledger, "stop", True)
        student.chunk.side_effect = [FT, suffix]
        with (patch.object(base, "integration", integration), patch.object(native, "integration", integration),
              patch.object(base, "physical_reset_sha", return_value="root"),
              patch.object(base, "restore", side_effect=fake_restore) as restored,
              patch.object(base, "commit") as commit,
              patch.object(base, "digest", side_effect=lambda _: sha256(stream.getvalue().encode()).hexdigest()),
              patch.object(base.os, "fsync"), patch.object(stream, "fileno", return_value=1)):
            worker.correction(env, None, lambda *_, **__: (False, .04, 2.), ledger, student, root, archived, row)
        commit.assert_called_once_with(path, row)
        return row, [json.loads(line) for line in stream.getvalue().splitlines()], env, student, restored

    def test_twenty_blocks_real_adjacent_handback_and_empty_suffix(self):
        row, events, env, student, restored = self.run_row()
        self.assertEqual((row["status"], row["teacher_prefix_status"], row["handback_control"]),
                         ("SUCCESS", "PASS", CUT + 120))
        self.assertIsNone(row["failure"])
        self.assertEqual(restored.call_count, 2)
        self.assertEqual(student.chunk.call_count, 2)  # qualification, then fresh suffix
        np.testing.assert_array_equal(env.step_actions, np.concatenate((FT, np.tile(RAW[1:7], (20, 1)), FT[:1])))
        self.assertEqual([f["Rotation"] for f in student.chunk.call_args.args[0]], [2995., 3020.])
        queries = [e for e in events if e["kind"] == "stored_teacher_query"]
        self.assertEqual([e["step"] for e in queries], list(range(CUT, CUT + 120, 6)))
        suffix = [e for e in events if e["phase"] == "fte_suffix"]
        self.assertEqual([e["kind"] for e in suffix], ["query", "control"])
        self.assertEqual(suffix[0]["step"], CUT + 120)
        handback = next(e for e in events if e["kind"] == "handback")
        self.assertEqual((handback["history_steps"], handback["pending_lanes"]), ([CUT + 119, CUT + 120], 0))
        self.assertEqual(suffix[0]["observation_sha256"], handback["observation_sha256"])
        self.assertEqual(row["counts_after"], dict.fromkeys(worker.LIMITS, 0) |
                         dict(controls=127, physics_steps=6350, fte_queries=2, resets=1, restores=2))

    def test_late_raw_and_served_hash_fail_before_block_twenty_motion(self):
        for field in ("raw_sha256", "served_sha256", "observation_sha256"):
            with self.subTest(field=field):
                row, _, env, student, _ = self.run_row(
                    mutate=lambda a: a["teacher_prefix_blocks"][19][0].update({field: "bad"}))
                self.assertEqual(row["status"], "INVALID")
                self.assertEqual(len(env.step_actions), 6 + 114)
                self.assertIsNone(row["pending"])
                self.assertEqual(student.chunk.call_count, 1)

    def test_last_control_hash_detected_after_actual_motion(self):
        row, _, env, _, _ = self.run_row(
            mutate=lambda a: a["teacher_prefix_blocks"][19][6].update(integration_sha256="bad"))
        self.assertEqual(row["status"], "INVALID")
        self.assertEqual(row["failure"]["first_difference"]["field"], "integration_sha256")
        self.assertEqual(len(env.step_actions), 126)
        self.assertIsNone(row["pending"])

    def test_late_action_rejection_before_affected_block(self):
        def envelope(a):
            query = a["teacher_prefix_blocks"][19][0]
            raw = np.asarray(query["raw"], np.float32)
            raw[1, 0] = .5
            query.update(raw=raw.tolist(), raw_sha256=base.array_sha(raw), served_sha256=base.array_sha(raw[1:7]))
        for mutate in (envelope, lambda a: a["teacher_prefix_blocks"][19][6].update(action=[.2, .1])):
            row, _, env, student, _ = self.run_row(mutate=mutate)
            self.assertEqual(row["status"], "INVALID")
            self.assertEqual((len(env.step_actions), student.chunk.call_count), (120, 1))

    def test_stop_between_blocks_keeps_completed_counts_and_no_suffix(self):
        row, _, env, student, _ = self.run_row(stop_at=6 + 114)
        self.assertEqual(row["status"], "TECHNICAL_UNKNOWN")
        self.assertEqual(row["teacher_prefix_status"], "TECHNICAL_UNKNOWN")
        self.assertEqual(row["counts_after"]["controls"], 120)
        self.assertIsNone(row["pending"])
        self.assertEqual(student.chunk.call_count, 1)

    def test_attempted_native_failure_retains_reservation(self):
        row, _, env, student, _ = self.run_row(fail_at=6 + 119)
        self.assertEqual(row["status"], "TECHNICAL_UNKNOWN")
        self.assertEqual(row["pending"], f"b02ag-r02 teacher_prefix control {CUT + 119}")
        self.assertEqual(row["counts_after"]["controls"], len(env.step_actions))
        self.assertEqual(student.chunk.call_count, 1)

    def test_stop_before_work_preserves_not_run(self):
        row, events, env, student, restored = self.run_row(stop=True)
        self.assertEqual(row["status"], "NOT_RUN")
        self.assertEqual(row["counts_after"], dict.fromkeys(worker.LIMITS, 0))
        self.assertEqual((events, env.step_actions, student.chunk.call_count, restored.call_count), ([], [], 0, 0))

    def test_suffix_envelope_failure_is_known_and_not_replayed(self):
        suffix = FT.copy()
        suffix[0, 0] = .5
        row, _, env, _, _ = self.run_row(suffix=suffix)
        self.assertEqual(row["status"], "ACTION_OUT_OF_ENVELOPE")
        self.assertEqual(row["terminal"]["step"], CUT + 120)
        self.assertEqual(len(env.step_actions), 126)
        self.assertIsNone(row["failure"])


class ArchiveAndSpecTests(TestCase):
    def test_original_source_root_identity_and_no_length_search(self):
        spec = dict(schema=worker.SCHEMA, mode=worker.MODE, teacher_prefix_controls=120,
                    shards=[dict(limits=worker.LIMITS.copy())], execution_enabled=True,
                    contract_id="new-contract", fte_seed=6101, teacher_backend="cuda_graph_unet",
                    accelerator="Tesla T4", render_vendor="Mesa", action_bounds_m=BOUNDS,
                    roots=[dict(root_id=name, reset_seed=seed, cut_after_executed_control=cut,
                                remaining_controls_per_branch=1000-cut) for name, seed, cut, *_ in base.ROOTS],
                    recovery_source=dict(contract_id=base.SOURCE_CONTRACT,
                                         archive=dict(bytes=base.SOURCE_BYTES, sha256=base.SOURCE_SHA)))
        worker.validate_spec(spec, 1, 100.)
        for mutate in (lambda s: s["roots"][3].update(cut_after_executed_control=540),
                       lambda s: s["recovery_source"]["archive"].update(sha256="wrong"),
                       lambda s: s["shards"][0]["limits"].update(teacher_queries=1)):
            bad = deepcopy(spec)
            mutate(bad)
            with self.assertRaises(worker.InvalidEvidence):
                worker.validate_spec(bad, 1, 100.)

    def test_extraction_twenty_blocks_and_late_discontinuity(self):
        archived = deepcopy(reference())
        events = [dict(kind="branch", arm="ddim25", step=CUT)] + [
            event for group in archived["teacher_prefix_blocks"] for event in group]
        root = dict(root_id="b02ag-r02", cut_after_executed_control=CUT)
        def members():
            return {"b02ag-r02_DIAGNOSTIC_TRACE.jsonl": "\n".join(map(json.dumps, events)).encode()}
        self.assertEqual(worker.extended_prefix(members(), root, archived), archived["teacher_prefix_blocks"])
        events[-7]["step"] += 1
        with self.assertRaises(worker.InvalidEvidence):
            worker.extended_prefix(members(), root, archived)

    def test_validation_reuses_identity_without_mutating_spec(self):
        spec = dict(schema=worker.SCHEMA, mode=worker.MODE, teacher_prefix_controls=120,
                    shards=[dict(limits=worker.LIMITS.copy())])
        before = deepcopy(spec)
        with patch.object(base, "validate_spec") as validate:
            worker.validate_spec(spec, 1, 100.)
        translated = validate.call_args.args[0]
        self.assertEqual(translated["shards"][0]["limits"]["fte_queries"], 500)
        self.assertEqual(spec, before)
        for changes in (dict(teacher_prefix_controls=6), dict(teacher_prefix_controls=120.),
                        dict(schema=base.SCHEMA), dict(shards=[dict(limits=base.LIMITS)])):
            with self.subTest(changes=changes), self.assertRaises(worker.InvalidEvidence):
                worker.validate_spec(spec | changes, 1, 100.)

    def test_run_keeps_four_rows_and_unknown_pending_cost_without_replay(self):
        roots = [dict(root_id=name, reset_seed=seed, cut_after_executed_control=cut)
                 for name, seed, cut, *_ in base.ROOTS]
        archives = [dict(result=dict(cut_sha256="cut", cut_input_sha256="input", teacher_status=status,
                                    teacher_last_control=last), anchor=dict(integration_sha256="integration"),
                         packet=dict(metadata=np.array(json.dumps(dict(native_sha256="native")))))
                    for _, _, _, status, last in base.ROOTS]
        output = MagicMock()
        ledger = Ledger(output)
        env = Mock()
        env.model.opt.timestep, env.max_steps = .002, 1000
        def interrupted(env, mj, pose, ledger, student, root, archived, row):
            ledger.counts["controls"] = 1
            ledger.counts["physics_steps"] = 50
            ledger.pending = "unknown native control"
            row.update(status="TECHNICAL_UNKNOWN", failure=dict(type="RuntimeError", phase="teacher_prefix"),
                       pending=ledger.pending, counts_after=ledger.counts.copy())
        with (patch.object(worker, "validate_spec"), patch.object(base, "ScreenLedger", return_value=ledger),
              patch.object(worker, "recovery_inputs", return_value=archives),
              patch.object(base, "runtime", return_value=(env, None, None, None)),
              patch.object(worker, "correction", side_effect=interrupted) as correction,
              patch.object(base, "commit")):
            result = worker.run(dict(contract_id="new", roots=roots), 1, output, None, None, None, None, 100.)
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertEqual([row["status"] for row in result["correction_rows"]],
                         ["TECHNICAL_UNKNOWN", "NOT_RUN", "NOT_RUN", "NOT_RUN"])
        self.assertEqual((result["counts"]["controls"], result["pending"]), (1, "unknown native control"))
        self.assertFalse(result["automatic_replay"])
        self.assertEqual(correction.call_count, 1)
        env.close.assert_called_once()


if __name__ == "__main__":
    main()
