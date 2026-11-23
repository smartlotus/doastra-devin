"""Deterministic acceptance check for one sprint work package (architect-owned).

    python3 -B sprint/tools/accept.py --package P3 --head origin/sprint/pub --changed-files files.txt
    python3 -B sprint/tools/accept.py --package P3 --tree .        # lane self-check before delivery

Reads the delivered files from a git ref (or a working tree), never executes lane code, and
prints one JSON verdict. Exit code: 0 ACCEPT, 10 REVISE, 20 ESCALATE.

ACCEPT   every check passed and, if the package carries a gate, the gate allows continuation.
REVISE   the delivery is incomplete or inconsistent; the lane can fix it without a decision.
ESCALATE a gate did not pass or a budget was exceeded; a human or the architect must decide.
"""
import argparse
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sprint.lib import goalmetrics as gm  # noqa: E402

SECTIONS = ("问题", "运行内容", "结果", "能说与不能说", "偏离", "成本")


class Source:
    """Delivered files, read from a git ref or from a directory."""

    def __init__(self, head=None, tree=None):
        self.head, self.tree = head, Path(tree) if tree else None

    def _git(self, *args):
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout

    def list(self, prefix):
        if self.tree:
            base = self.tree / prefix
            return sorted(str(p.relative_to(self.tree)) for p in base.rglob("*") if p.is_file()) if base.exists() else []
        out = self._git("ls-tree", "-r", "-z", "--name-only", self.head, "--", prefix).decode()
        return sorted(filter(None, out.split("\0")))

    def read(self, path):
        if self.tree:
            return (self.tree / path).read_bytes()
        return self._git("show", f"{self.head}:{path}")

    def size(self, path):
        if self.tree:
            return (self.tree / path).stat().st_size
        return int(self._git("cat-file", "-s", f"{self.head}:{path}").decode())

    def changed(self, base):
        try:
            merge_base = self._git("merge-base", base, self.head).decode().strip()
        except subprocess.CalledProcessError:
            raise SystemExit("no merge base in this (shallow) checkout; pass --changed-files, "
                             "e.g. from `gh pr diff <number> --name-only`")
        out = self._git("diff", "-z", "--name-only", merge_base, self.head).decode()
        return sorted(filter(None, out.split("\0")))


def load_pipeline(path=ROOT / "sprint/pipeline.json"):
    pipeline = json.loads(Path(path).read_text())
    return pipeline, {p["id"]: p for p in pipeline["packages"]}


def load_rows(source, lane_dir, package):
    paths = [p for p in source.list(f"{lane_dir}/rows") if Path(p).name.startswith(package + ".")
             and p.endswith(".jsonl.gz")]
    rows = []
    for path in paths:
        rows += [json.loads(line) for line in gzip.decompress(source.read(path)).splitlines() if line.strip()]
    return paths, rows


def check_scope(changed, lane_dir):
    outside = [p for p in changed if not p.startswith(lane_dir + "/")]
    return not outside, f"{len(changed)} changed files" if not outside else f"outside lane: {outside[:5]}"


def check_sizes(source, lane_dir, limits):
    files = source.list(lane_dir)
    sizes = {p: source.size(p) for p in files}
    big = [p for p, s in sizes.items() if s > limits["max_file_bytes"]]
    total = sum(sizes.values())
    ok = not big and total <= limits["max_lane_bytes"]
    return ok, f"lane total {total} bytes" + (f"; oversize: {big[:5]}" if big else "")


def check_report(text):
    headings = [line for line in text.splitlines() if line.lstrip().startswith("#")]
    missing = [s for s in SECTIONS if not any(s in h for h in headings)]
    return not missing, "six sections present" if not missing else f"missing sections: {missing}"


def check_result_json(record, cap, usd_cap=None):
    problems = []
    cost = record.get("cost") if isinstance(record, dict) else None
    if not isinstance(cost, dict) or not isinstance(cost.get("colab_units_used"), (int, float)):
        problems.append("cost.colab_units_used missing")
    if usd_cap is not None and not (isinstance(cost, dict) and isinstance(cost.get("vultr_usd"), (int, float))):
        problems.append("cost.vultr_usd missing")
    if not isinstance(record, dict) or not isinstance(record.get("deviations"), list):
        problems.append("deviations list missing")
    if problems:
        return "REVISE", "; ".join(problems)
    used = cost["colab_units_used"]
    if cap is not None and used > cap:
        return "ESCALATE", f"used {used} Colab units, cap {cap}"
    if usd_cap is not None and cost["vultr_usd"] > usd_cap:
        return "ESCALATE", f"spent {cost['vultr_usd']} USD on Vultr, cap {usd_cap}"
    return "ACCEPT", (f"used {used} Colab units" + (f", cap {cap}" if cap is not None else "")
                      + (f"; spent {cost['vultr_usd']} USD on Vultr, cap {usd_cap}" if usd_cap is not None else ""))


def check_rows(rows, min_valid):
    bad = [(i, errs) for i, errs in ((i, gm.row_errors(r)) for i, r in enumerate(rows)) if errs]
    if not rows or bad:
        return False, "no rows" if not rows else f"{len(bad)} invalid rows, first: {bad[0]}"
    pairing = gm.pairing_errors(rows)
    if pairing:
        return False, f"pairing: {pairing[:3]}"
    thin = [c for c in gm.standard_summary(rows)["cells"] if c["n"] < min_valid]
    if thin:
        first = {k: thin[0][k] for k in ("policy_id", "arm", "train_seed", "kind", "shift", "n")}
        return False, f"{len(thin)} cells below {min_valid} valid rollouts, first: {first}"
    return True, f"{len(rows)} rows, schema and pairing consistent"


def evaluate_gate(gate, summary):
    kind = gate["type"]
    if kind == "diagnosis":
        platform = gate["platform"]
        criterion = gm.primary_criterion(summary, [(platform, gate["primary_policy"], gate["arm"], None)])
        shift = gm.max_shift(summary, platform)
        if shift is None:
            return {"gate": gate["name"], "overall": "MISSING"}
        return gm.gate_diagnosis(summary, platform, shift, criterion, gate=gate["name"],
                                 primary=gate["primary_policy"], arm=gate["arm"])
    if kind == "baseline":
        return dict(gm.gate_g2(summary, gate["policy_id"], gate["arm"]), gate=gate["name"])
    if kind == "remedy":
        platform = gate["platform"]
        # The criterion is fixed by the untreated control arm alone, never by a remedy arm.
        control = sorted({(c["platform"], c["policy_id"], c["arm"], c["train_seed"])
                          for c in summary["cells"] if c["platform"] == platform
                          and c["policy_id"] == gate["policy_id"] and c["arm"] == gate["control"]}, key=repr)
        criterion = gm.primary_criterion(summary, control)
        results = []
        for remedy in gate["remedies"]:
            for shift_kind in ("goal", "joint"):
                shift = gm.max_shift(summary, platform, shift_kind)
                if shift is not None:
                    results.append(gm.gate_g3(summary, platform, gate["policy_id"], gate["control"],
                                              remedy, shift, criterion, kind=shift_kind))
        goal_only = [r["overall"] for r in results if r["kind"] == "goal"]
        overall = ("MISSING" if not goal_only or "MISSING" in goal_only else
                   "EFFECTIVE" if "EFFECTIVE" in goal_only else
                   "PARTIAL" if "PARTIAL" in goal_only else "NONE")
        return {"gate": gate["name"], "criterion": criterion, "overall": overall, "contrasts": results}
    raise ValueError(f"unknown gate type {kind}")


def accept(package_id, source, changed, pipeline=None):
    pipeline, packages = load_pipeline() if pipeline is None else pipeline
    package = packages[package_id]
    lane = pipeline["lanes"][package["lane"]]
    lane_dir = lane["dir"]
    checks, verdict, gate_result = [], "ACCEPT", None

    def record(name, ok, detail, level="REVISE"):
        nonlocal verdict
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok and (verdict == "ACCEPT" or level == "ESCALATE"):
            verdict = level

    record("scope", *check_scope(changed, lane_dir))
    record("sizes", *check_sizes(source, lane_dir, pipeline["limits"]))
    report = f"{lane_dir}/reports/{package_id}.md"
    result = f"{lane_dir}/reports/{package_id}.json"
    present = set(source.list(f"{lane_dir}/reports"))
    if report in present:
        record("report", *check_report(source.read(report).decode("utf-8", "replace")))
    else:
        record("report", False, f"{report} missing")
    if result in present:
        try:
            level, detail = check_result_json(json.loads(source.read(result)), package.get("colab_cap"),
                                                  package.get("usd_cap"))
        except ValueError as exc:
            level, detail = "REVISE", f"invalid JSON: {exc}"
        record("result_json", level == "ACCEPT", detail, level if level != "ACCEPT" else "REVISE")
    else:
        record("result_json", False, f"{result} missing")

    delivered = set(source.list(lane_dir))
    absent = [f for f in package.get("required_files", []) if f"{lane_dir}/{f}" not in delivered]
    record("required_files", not absent, "all present" if not absent else f"missing: {absent}")

    if package["type"] == "rows":
        paths, rows = load_rows(source, lane_dir, package_id)
        ok, detail = check_rows(rows, package.get("min_valid", 1))
        record("rows", ok, detail)
        if ok:
            summary = gm.standard_summary(rows)
            summary_path = f"{lane_dir}/reports/{package_id}.summary.json"
            delivered = json.loads(source.read(summary_path)) if summary_path in present else None
            record("summary", delivered == summary,
                   "delivered summary equals recomputation" if delivered == summary
                   else f"{summary_path} missing or differs from standard_summary(rows)")
            gate = package.get("gate")
            if gate and delivered == summary:
                gate_result = evaluate_gate(gate, summary)
                passed = gate_result["overall"] in pipeline["gate_pass"][gate["type"]]
                level = "REVISE" if gate_result["overall"] == "MISSING" else "ESCALATE"
                record("gate", passed, f"{gate['name']}: {gate_result['overall']}", level)
    return {"package": package_id, "lane": package["lane"], "verdict": verdict,
            "checks": checks, "gate": gate_result}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--package", required=True)
    parser.add_argument("--head", help="git ref holding the delivery, e.g. origin/sprint/pub")
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--tree", help="read the delivery from this directory instead of a ref")
    parser.add_argument("--changed-files", help="file listing changed paths, one per line")
    args = parser.parse_args()
    if bool(args.head) == bool(args.tree):
        parser.error("give exactly one of --head or --tree")
    source = Source(head=args.head, tree=args.tree)
    if args.changed_files:
        changed = [line.strip() for line in Path(args.changed_files).read_text().splitlines() if line.strip()]
    elif args.head:
        changed = source.changed(args.base)
    else:  # self-check: the lane's own files; the coordinator checks the real pull-request diff
        pipeline, packages = load_pipeline()
        changed = source.list(pipeline["lanes"][packages[args.package]["lane"]]["dir"])
    result = accept(args.package, source, changed)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    sys.exit({"ACCEPT": 0, "REVISE": 10, "ESCALATE": 20}[result["verdict"]])


if __name__ == "__main__":
    main()
