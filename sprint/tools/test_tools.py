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
        self.assertEqual(self.run_accept("P1", "pub", cost=9.0)["verdict"], "ACCEPT")  # caps lifted

    def test_scope_violation(self):
        with tempfile.TemporaryDirectory() as root:
            changed = deliver(root, "pub", "P1") + ["sprint/lib/goalmetrics.py"]
            self.assertEqual(accept.accept("P1", accept.Source(tree=root), changed)["verdict"], "REVISE")

    def test_diagnosis_gate(self):
        passed = self.run_accept("P3", "pub", rows=public_rows())
        self.assertEqual((passed["verdict"], passed["gate"]["overall"]), ("ACCEPT", "PASS"))
        tracking = self.run_accept("P3", "pub", rows=public_rows(follow_every=2))
        self.assertEqual((tracking["verdict"], tracking["gate"]["overall"]), ("ESCALATE", "FAIL"))

    def test_extra_arm_and_required_files(self):
        ddim = [r for r in blind_policy_rows("PUBLIC_DDIM10", None, 0, n=100, policy="diffusion_pusht")
                if r["kind"] == "home"]
        mixed = self.run_accept("P3", "pub", rows=public_rows() + ddim)
        self.assertEqual((mixed["verdict"], mixed["gate"]["overall"]), ("ACCEPT", "PASS"))
        self.assertEqual(self.run_accept("W1", "paper")["verdict"], "REVISE")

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


class CostTests(unittest.TestCase):
    def test_vultr_spend_is_required_and_capped(self):
        paid = {"cost": {"colab_units_used": 0, "vultr_usd": 12.5}, "deviations": []}
        free = {"cost": {"colab_units_used": 0}, "deviations": []}
        self.assertEqual(accept.check_result_json(paid, None, 45)[0], "ACCEPT")
        self.assertEqual(accept.check_result_json(paid, None, 10)[0], "ESCALATE")
        self.assertEqual(accept.check_result_json(free, None, 45)[0], "REVISE")
        self.assertEqual(accept.check_result_json(free, None)[0], "ACCEPT")  # packages without a dollar cap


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
        done = ["P1", "P2", "P3", "P4", "P5", "P6"]
        self.assertEqual([r["id"] for r in nxt.plan(done)["ready"] if r["executor"] == "pub"], ["P7"])
        paused = json.loads((nxt.ROOT / "sprint/pipeline.json").read_text())
        next(p for p in paused["packages"] if p["id"] == "P7")["deferred"] = True
        self.assertEqual([r["id"] for r in nxt.plan(done, pipeline=paused)["ready"] if r["executor"] == "pub"],
                         ["P3b"])  # a deferred package is skipped, the next one for that session is offered


class CoordinateTests(unittest.TestCase):
    def setUp(self):
        from sprint.tools import coordinate
        self.co = coordinate
        self.pipeline = json.loads((nxt.ROOT / "sprint/pipeline.json").read_text())
        self.state = {"accepted": ["E1", "P1"], "in_flight": {"E2": "evid", "P2": "pub", "S1": "arm"},
                      "colab": {"balance_last": 195.0, "used": {"pub": 2.0}}}

    def result(self, verdict, gate=None, failed=("report",)):
        checks = [{"check": "scope", "ok": True, "detail": ""}]
        if verdict != "ACCEPT":
            checks += [{"check": c, "ok": False, "detail": "x"} for c in failed]
        return {"verdict": verdict, "checks": checks, "gate": gate}

    def pr(self, package, number=13, sha="a"):
        return {"number": number, "package": package, "sha": sha}

    def test_delivery_title_names_the_package(self):
        for title, package in (("[sprint/arm] S3b: 完整重评", "S3b"), ("[sprint/paper-w2a] W2a 现有结果完整稿", "W2a"),
                               ("[sprint/pub] P5: 对策评测", "P5"), ("[sprint/paper-W2] W2: full draft", "W2")):
            self.assertEqual(self.co.TITLE.match(title).group(1), package)
        self.assertIsNone(self.co.TITLE.match("Replan after the remedy result"))

    def test_accept_merges_and_dispatches_own_lane(self):
        state, actions = self.co.decide(self.state, self.pipeline, self.pr("P2"), self.result("ACCEPT"), 1.5, "t")
        self.assertEqual([a["type"] for a in actions], ["comment", "merge"])
        self.assertIn("**P3**", actions[0]["body"])
        self.assertEqual(state["in_flight"], {"E2": "evid", "S1": "arm", "P3": "pub"})
        self.assertEqual((state["accepted"][-1], state["colab"]["used"]["pub"], state["last_pr"]["pub"]), ("P2", 3.5, 13))

    def test_same_commit_is_handled_once_and_revisions_escalate(self):
        state, actions = self.co.decide(self.state, self.pipeline, self.pr("P2"), self.result("REVISE"), now="t")
        self.assertEqual((state["revise_counts"]["P2"], actions[0]["type"]), (1, "comment"))
        again, none = self.co.decide(state, self.pipeline, self.pr("P2"), self.result("REVISE"), now="t")
        self.assertEqual((none, again["revise_counts"]["P2"]), ([], 1))
        for sha in ("b", "c"):
            state, actions = self.co.decide(state, self.pipeline, self.pr("P2", sha=sha), self.result("REVISE"), now="t")
        self.assertEqual(sorted(a["type"] for a in actions), ["comment", "issue"])
        self.assertIn("P2", state["blocked"])

    def test_gate_failure_blocks_only_its_lane(self):
        state = dict(self.state, accepted=["E1", "P1", "P2"], in_flight={"E2": "evid", "P3": "pub", "S1": "arm"})
        gate = {"gate": "G1", "overall": "FAIL"}
        state, actions = self.co.decide(state, self.pipeline, self.pr("P3"), self.result("ESCALATE", gate, ("gate",)), now="t")
        self.assertEqual(sorted(a["type"] for a in actions), ["comment", "issue"])
        self.assertEqual((state["blocked"]["P3"], state["in_flight"]), ("FAIL", {"E2": "evid", "S1": "arm"}))

    def test_dependencies_cross_lane_dispatch_and_completion(self):
        waiting, actions = self.co.decide(self.state, self.pipeline, self.pr("P4"), self.result("ACCEPT"), now="t")
        self.assertIn("WAIT", actions[0]["body"])
        self.assertNotIn("P4", waiting["accepted"])
        state = {"accepted": ["E1", "E2", "E3", "E4", "P1", "P2", "P3", "S1", "S2"], "in_flight": {"S3": "arm", "P4": "pub"},
                 "last_pr": {"evid": 30}, "colab": {"balance_last": 195.0, "used": {}}}
        state, actions = self.co.decide(state, self.pipeline, self.pr("S3", 40), self.result("ACCEPT"), now="t")
        self.assertEqual([(a["type"], a["pr"]) for a in actions], [("comment", 40), ("merge", 40), ("comment", 30)])
        self.assertIn("W1", actions[2]["body"])
        self.assertEqual(state["pending_dispatch"]["W1"]["executor"], "evid")
        everything = [p["id"] for p in self.pipeline["packages"]]
        final = {"accepted": [x for x in everything if x != "W3"], "in_flight": {"W3": "evid"},
                 "colab": {"balance_last": 195.0, "used": {}}}
        final, actions = self.co.decide(final, self.pipeline, self.pr("W3", 50), self.result("ACCEPT"), now="t")
        self.assertTrue(any(a["type"] == "issue" and "交付完成" in a["title"] for a in actions))
        self.assertIn("已验收", self.co.status_markdown(dict(final, updated_utc="t"), self.pipeline))

    def test_rollback_withdraws_only_this_acceptance(self):
        after, _ = self.co.decide(self.state, self.pipeline, self.pr("P2"), self.result("ACCEPT"), 1.5, "t")
        fresh = json.loads(json.dumps(after))
        fresh["accepted"].append("E2")  # an unrelated update that landed meanwhile
        undone = self.co.rollback(fresh, self.state, after, "P2", self.pipeline, 1.5)
        self.assertEqual(undone["accepted"], ["E1", "P1", "E2"])
        self.assertEqual(undone["in_flight"], {"E2": "evid", "S1": "arm", "P2": "pub"})
        self.assertEqual((undone["colab"]["used"]["pub"], "P2" in undone["last_verdict"]), (2.0, False))

    def test_status_board_tolerates_hand_edited_state(self):
        state, _ = self.co.decide(dict(self.state, escalations=[16, 11]), self.pipeline, self.pr("P2"),
                                  self.result("ACCEPT"), 1.0, "t")
        board = self.co.status_markdown(dict(state, updated_utc="t"), self.pipeline)
        self.assertIn("事项 #16", board)

    def test_vultr_spend_is_tallied_and_the_stop_line_holds_paid_packages(self):
        paid = json.loads(json.dumps(self.pipeline))
        next(p for p in paid["packages"] if p["id"] == "P3")["usd_cap"] = 10
        paid["limits"]["vultr"] = {"stop_usd": 240}
        state, _ = self.co.decide(self.state, paid, self.pr("P2"), self.result("ACCEPT"), now="t", usd=30.0)
        self.assertEqual(state["vultr"]["used"], {"pub": 30.0})
        self.assertIn("P3", state["in_flight"])
        near = dict(self.state, vultr={"used": {"arm": 215.0}})
        held, actions = self.co.decide(near, paid, self.pr("P2"), self.result("ACCEPT"), now="t", usd=25.0)
        self.assertTrue(any(a["type"] == "issue" and "Vultr" in a["title"] for a in actions))
        self.assertNotIn("P3", held["in_flight"])
        undone = self.co.rollback(json.loads(json.dumps(held)), near, held, "P2", paid, 0.0, 25.0)
        self.assertEqual(undone["vultr"]["used"], {"arm": 215.0, "pub": 0.0})

    def test_budget_hold_stops_colab_packages(self):
        state = dict(self.state, colab={"balance_last": 42.0, "used": {"pub": 2.0}})  # 39 left, reserve 40
        limited = json.loads(json.dumps(self.pipeline))
        limited["limits"]["colab_reserve_units"] = 40
        for p in limited["packages"]:
            if p["id"] == "P3":
                p["colab_cap"] = 20
        held, actions = self.co.decide(state, limited, self.pr("P2"), self.result("ACCEPT"), 1.0, "t")
        self.assertTrue(any(a["type"] == "issue" for a in actions))
        self.assertNotIn("P3", held["in_flight"])
        free, _ = self.co.decide(state, self.pipeline, self.pr("P2"), self.result("ACCEPT"), 1.0, "t")
        self.assertIn("P3", free["in_flight"])  # no reserve configured: nothing is held


if __name__ == "__main__":
    unittest.main()
