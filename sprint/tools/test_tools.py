"""Run from the repository root: python3 -B -m unittest sprint.tools.test_tools"""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from sprint.lib import goalmetrics as gm
from sprint.lib.test_goalmetrics import blind_policy_rows
from sprint.tools import accept, next as nxt

REPORT = "\n".join(f"## {i}. {name}\n内容" for i, name in enumerate(accept.SECTIONS, 1))


def deliver(root, lane, package, rows=None, cost=1.0, summary="auto", report=REPORT):
    base = Path(root) / "sprint/lanes" / lane
    (base / "reports").mkdir(parents=True, exist_ok=True)
    changed = []

    def write(rel, data):
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
        changed.append(f"sprint/lanes/{lane}/{rel}")

    if report is not None:
        write(f"reports/{package}.md", report)
    write(f"reports/{package}.json", json.dumps({"cost": {"colab_units_used": cost}, "deviations": []}))
    if rows is not None:
        body = "\n".join(json.dumps(r) for r in rows).encode()
        write(f"rows/{package}.part1.jsonl.gz", gzip.compress(body))
        if summary == "auto":
            summary = gm.standard_summary(rows)
        if summary is not None:
            write(f"reports/{package}.summary.json", json.dumps(summary))
    return changed


def public_rows(follow_every=0, n=100):
    return blind_policy_rows("PUBLIC", None, follow_every, n=n, policy="diffusion_pusht")


class AcceptTests(unittest.TestCase):
    def run_accept(self, package, lane, **kwargs):
        with tempfile.TemporaryDirectory() as root:
            changed = deliver(root, lane, package, **kwargs)
            extra = kwargs.get("extra_changed", [])
            return accept.accept(package, accept.Source(tree=root), changed + extra)

    def test_doc_package(self):
        self.assertEqual(self.run_accept("P1", "pub")["verdict"], "ACCEPT")
        self.assertEqual(self.run_accept("P1", "pub", report="# 只有标题")["verdict"], "REVISE")
        self.assertEqual(self.run_accept("P1", "pub", cost=9.0)["verdict"], "ESCALATE")

    def test_scope_violation(self):
        with tempfile.TemporaryDirectory() as root:
            changed = deliver(root, "pub", "P1") + ["sprint/lib/goalmetrics.py"]
            self.assertEqual(accept.accept("P1", accept.Source(tree=root), changed)["verdict"], "REVISE")

    def test_diagnosis_gate(self):
        passed = self.run_accept("P3", "pub", rows=public_rows())
        self.assertEqual((passed["verdict"], passed["gate"]["overall"]), ("ACCEPT", "PASS"))
        tracking = self.run_accept("P3", "pub", rows=public_rows(follow_every=2))
        self.assertEqual((tracking["verdict"], tracking["gate"]["overall"]), ("ESCALATE", "FAIL"))

    def test_rows_must_be_complete_and_summarised(self):
        self.assertEqual(self.run_accept("P3", "pub", rows=public_rows(n=20))["verdict"], "REVISE")
        self.assertEqual(self.run_accept("P3", "pub", rows=public_rows(), summary=None)["verdict"], "REVISE")
        wrong = gm.standard_summary(public_rows(follow_every=2))
        self.assertEqual(self.run_accept("P3", "pub", rows=public_rows(), summary=wrong)["verdict"], "REVISE")
        broken = public_rows()
        broken[0] = dict(broken[0], kind="joint")
        self.assertEqual(self.run_accept("P3", "pub", rows=broken, summary=None)["verdict"], "REVISE")

    def remedy_rows(self, eq_follow):
        rows = []
        for seed in (1, 2, 3):
            for arm, follow in (("CTRL", 0), ("INV", 0), ("EQ", eq_follow)):
                rows += blind_policy_rows(arm, seed, follow, n=100, policy="diffusion_pusht")
        return rows

    def test_remedy_gate_never_blocks_on_a_negative_result(self):
        good = self.run_accept("P5", "pub", rows=self.remedy_rows(2))
        self.assertEqual((good["verdict"], good["gate"]["overall"]), ("ACCEPT", "EFFECTIVE"))
        null = self.run_accept("P5", "pub", rows=self.remedy_rows(0))
        self.assertEqual((null["verdict"], null["gate"]["overall"]), ("ACCEPT", "NONE"))

    def test_baseline_gate(self):
        def rows(home_ok):
            out = []
            for seed in (1, 2, 3):
                part = blind_policy_rows("ACT-ABS-HOME", seed, n=50, platform="so100_mujoco", policy="ACT")
                for r in part:
                    if r["kind"] == "home" and r["reset_seed"] >= home_ok:
                        for name in gm.HIT_FIELDS:
                            r[name] = False
                        r["t_first_current"] = r["t_first_home"] = None
                out += part
            return out
        self.assertEqual(self.run_accept("S5", "arm", rows=rows(16))["verdict"], "ESCALATE")  # 16/50
        strong = rows(50)
        for r in strong:
            if r["kind"] == "home" and r["reset_seed"] < 40:
                for name in gm.HIT_FIELDS:
                    r[name] = True
                r["t_first_current"] = r["t_first_home"] = 5
        self.assertEqual(self.run_accept("S5", "arm", rows=strong)["gate"]["overall"], "PASS")


class NextTests(unittest.TestCase):
    def test_order_and_completion(self):
        first = nxt.plan([])
        self.assertEqual([r["id"] for r in first["ready"]], ["E1", "P1", "S1"])
        mid = nxt.plan(["E1", "E2", "E3", "E4", "P1", "P2", "P3", "S1", "S2", "S3"], in_flight=["P4"])
        self.assertEqual([(r["id"], r["executor"]) for r in mid["ready"]], [("S4", "arm"), ("W1", "evid")])
        blocked = nxt.plan(["E1", "E2", "E3", "E4"], blocked=["P1", "S1"])
        self.assertTrue(blocked["stalled"])
        everything = [p["id"] for p in json.loads((nxt.ROOT / "sprint/pipeline.json").read_text())["packages"]]
        self.assertTrue(nxt.plan(everything)["done"])
        with self.assertRaises(SystemExit):
            nxt.plan(["ZZ"])


if __name__ == "__main__":
    unittest.main()
