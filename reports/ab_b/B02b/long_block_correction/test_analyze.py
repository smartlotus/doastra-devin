"""Validate emitted CPU traces with the separate host audit and reject drift."""
from copy import deepcopy
import ast
import importlib.util
from pathlib import Path
import sys
from unittest import TestCase, main
from unittest.mock import patch
from types import SimpleNamespace

import test_worker as fixtures


HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


entry = load("_long120_host_entry", HERE / "entry.py")
with patch.dict(sys.modules, {"entry": entry}):
    audit = load("_long120_host_analysis", HERE / "analyze.py")


class AnalysisTests(TestCase):
    def payload(self):
        row, trace, *_ = fixtures.LongPrefixTests().run_row()
        reference = fixtures.reference()
        root = dict(root_id="b02ag-r02", reset_seed=940021202,
                    physical_root_sha256="root", cut_after_executed_control=fixtures.CUT)
        original = dict(cut_sha256="cut", cut_input_sha256=reference["anchor"]["observation_sha256"],
                        teacher_status="SUCCESS")
        row.update(cut_sha256=original["cut_sha256"], cut_input_sha256=original["cut_input_sha256"],
                   cut_integration_sha256=reference["anchor"]["integration_sha256"], cut_native_sha256="data",
                   archived_fte_status="TIMEOUT", archived_teacher_status="SUCCESS")
        old = [reference["reset"], dict(kind="branch", arm="fte6")]
        old.extend(reference["fte_prefix"])
        old.extend([dict(kind="terminal", arm="fte6"), dict(kind="branch", arm="ddim25")])
        old.extend(event for group in reference["teacher_prefix_blocks"] for event in group)
        old.append(dict(kind="terminal", arm="ddim25"))
        return row, root, original, trace, old, fixtures.BOUNDS

    def test_actual_worker_fixture_passes_independent_trace_audit(self):
        status, work = audit.verify_row(*self.payload())
        self.assertEqual(status, "SUCCESS")
        self.assertEqual(work, dict(controls=127, fte_queries=2))

    def test_late_prefix_history_action_and_handback_substitution_are_rejected(self):
        def late_hash(p):
            [e for e in p[3] if e.get("phase") == "teacher_prefix" and e["kind"] == "control"][-1]["integration_sha256"] = "0" * 64

        def late_action(p):
            [e for e in p[3] if e["kind"] == "stored_teacher_query"][-1]["raw"][2][0] += .01

        def history(p):
            next(e for e in p[3] if e["kind"] == "handback")["history_steps"][0] -= 1

        def suffix(p):
            next(e for e in p[3] if e.get("phase") == "fte_suffix")["observation_sha256"] = "0" * 64

        for mutate in (late_hash, late_action, history, suffix):
            with self.subTest(mutation=mutate.__name__):
                payload = deepcopy(self.payload())
                mutate(payload)
                with self.assertRaises(ValueError):
                    audit.verify_row(*payload)

    def test_premature_truncation_is_rejected_even_when_terminal_is_consistent(self):
        payload = self.payload()
        terminal = payload[0]["terminal"]
        terminal["last_control"]["truncated"] = True
        payload[3][-2]["truncated"] = True
        payload[3][-1]["last_control"]["truncated"] = True
        with self.assertRaises(ValueError):
            audit.verify_row(*payload)

    def test_actual_preworker_failure_closeout_keeps_fixed_duration_and_all_roots(self):
        old, _, book, _ = entry.original()
        _, _, _, functions = entry.template(book, old)
        tree = ast.parse(entry.wrapper(functions)).body[0]
        nodes = list(ast.walk(tree))
        fallback = next(n for n in nodes if isinstance(n, ast.If)
                        and isinstance(n.test, ast.BoolOp)
                        and ast.unparse(n.test).startswith("failure is not None or not compact.exists()"))
        update = next(n for n in nodes if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                      and any(k.arg == "teacher_prefix_controls" for k in n.value.keywords))
        code = ast.fix_missing_locations(ast.Module(body=[fallback, update], type_ignores=[]))
        result = dict(pending=None)
        scope = dict(result=result, failure={"type":"SetupError"}, spec=dict(
            teacher_prefix_controls=120, roots=[dict(root_id=k) for k in entry.SLOTS]),
            out=SimpleNamespace(glob=lambda _: [], __truediv__=lambda *_: None),
            compact=SimpleNamespace(exists=lambda:False), started=0,
            time=SimpleNamespace(monotonic=lambda:2), read=lambda _:None)
        class EmptyOutput:
            def glob(self, _): return []
            def __truediv__(self, _): return SimpleNamespace(exists=lambda:False)
        scope["out"] = EmptyOutput()
        exec(compile(code, "actual-preworker-closeout", "exec"),scope)
        self.assertEqual(result["teacher_prefix_controls"],120)
        self.assertEqual(result["status"],"INCOMPLETE")
        self.assertEqual([r["root_id"] for r in result["correction_rows"]],list(entry.SLOTS))
        self.assertEqual([r["status"] for r in result["correction_rows"]],["NOT_RUN"]*4)


if __name__ == "__main__":
    main()
