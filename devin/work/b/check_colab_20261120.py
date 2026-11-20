#!/usr/bin/env python3
"""Reconcile the colab_20261120 vendored deliveries against the B roster/ledger.

For each file in devin/evidence/b_runtime/colab_20261120/MANIFEST.json this
classifies the archive as:

  audited       - the archive byte-binds to a vendored INDEPENDENT_AUDIT and
                  the audit core reproduces row-for-row over the tar
  receipt-only  - byte-verified against MANIFEST (+ declared archive dicts)
                  but not a feasibility-roster cell audit target
  out-of-scope  - not a run archive (e.g. probe payload)

Checks run read-only against a git ref (--ref, default
origin/codex/devin-r0) or the working tree (--worktree). Emits
devin/work/b/colab_20261120_reconciliation.json. Exit 0 on PASS.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
COLAB_DIR = "devin/evidence/b_runtime/colab_20261120"
PLAN_PATH = REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/prospective/CONDITIONAL_PLAN_001.json"
B_RUNTIME = REPO_ROOT / "devin/evidence/b_runtime"
ACTION_BOUNDS_M = [[0.075, -0.17], [0.39, 0.17]]

sys.path.insert(0, str(HERE / "root_03"))
from produce_root03_audit import load_verified_rows  # noqa: E402

AUDIT_BINDINGS = {
    "FEAS_R01.tar": {
        "audit": B_RUNTIME / "root_01_transport_02/INDEPENDENT_AUDIT.json",
        "root_id": "feasibility-001",
    },
    "FEAS_R02.tar": {
        "audit": B_RUNTIME / "root_02/INDEPENDENT_AUDIT.json",
        "root_id": "feasibility-002",
    },
}
DECLARED_BINDINGS = {
    "FEAS_R03.tar": B_RUNTIME / "root_03/INDEPENDENT_AUDIT.json",
    "NEAR_GOAL.tar": REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/colab/live_20261120/FORMAL_001_INDEPENDENT_AUDIT.json",
    "CAUSAL_PREFIX.tar": B_RUNTIME / "near_goal_colab_causal_prefix_001/INDEPENDENT_AUDIT.json",
}
RECEIPT_ONLY = {"NATIVE_PREFIX_1.tar", "NATIVE_PREFIX_2.tar",
                "NATIVE_PREFIX_3.tar", "T4_QUAL.json"}
OUT_OF_SCOPE = {"RENDER_PROFILE.tar"}


def git_blob(ref, path):
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{ref}:{path}"],
        capture_output=True, check=True).stdout


def load_sources(ref):
    if ref is None:
        base = REPO_ROOT / COLAB_DIR
        return {p.name: p.read_bytes() for p in base.iterdir() if p.is_file()}
    listing = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-tree", "--name-only",
         f"{ref}:{COLAB_DIR}"], capture_output=True, check=True,
        text=True).stdout.split()
    return {name: git_blob(ref, f"{COLAB_DIR}/{name}") for name in listing}


def members(blob):
    raw = {}
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        for m in tar.getmembers():
            if m.isfile():
                raw[m.name] = tar.extractfile(m).read()
    return raw


def reproduce_audit(name, blob, plan, verified_rows, report_entry):
    """Re-run verified_rows over the tar and compare to the vendored audit."""
    binding = AUDIT_BINDINGS[name]
    audit = json.loads(binding["audit"].read_text())
    raw = members(blob)
    acceptance = json.loads(raw["TERMINAL.json"])
    root = next(r for r in plan["roots"] if r["id"] == binding["root_id"])
    packet = {"runtime": {
        "contract_id": acceptance["contract_id"], "root": root,
        "endpoints": plan["endpoints"],
        "shards": [{"endpoint_indexes": [0, 1]}],
        "limits": plan["per_root_caps"],
        "action_bounds_m": ACTION_BOUNDS_M}}
    result = verified_rows(raw, packet, acceptance, plan["timing"])
    report_entry["reproduction"] = {
        "status": result["status"],
        "rows": len(result["rows"]),
        "missing": result["missing"],
        "counts_match": result["counts"] == audit["counts"],
        "rows_match": result["rows"] == audit["rows"],
        "status_match": result["status"] == audit["status"],
        "archive_match": audit["archive"]["sha256"]
        == report_entry["manifest"]["sha256"],
    }
    ok = all([report_entry["reproduction"]["rows_match"],
              report_entry["reproduction"]["counts_match"],
              report_entry["reproduction"]["status_match"],
              report_entry["reproduction"]["archive_match"],
              result["status"] == "CONDITIONAL_ROOT_INDEPENDENTLY_AUDITED",
              not result["missing"]])
    return "audited" if ok else "receipt-only"


def read_repo_json(path, ref):
    rel = str(path.relative_to(REPO_ROOT))
    if ref and not path.exists():
        return json.loads(git_blob(ref, rel))
    return json.loads(path.read_text())


def bind_declared(name, blob, report_entry, ref):
    """Byte-bind the tar to an existing audit's declared archive dict."""
    audit_path = DECLARED_BINDINGS[name]
    audit = read_repo_json(audit_path, ref)
    declared = audit.get("archive", {})
    report_entry["declared_binding"] = {
        "audit_file": str(audit_path.relative_to(REPO_ROOT)),
        "audit_status": audit.get("status"),
        "file_id_match": declared.get("file_id")
        == report_entry["manifest"]["drive_file_id"],
        "sha256_match": declared.get("sha256")
        == report_entry["manifest"]["sha256"],
        "bytes_match": declared.get("bytes")
        == report_entry["manifest"]["bytes"],
    }
    if name == "CAUSAL_PREFIX.tar":
        raw = members(blob)
        shas = {case["case"]: hashlib.sha256(
            raw[f"output/{case['case']}_REPLAY.jsonl"]).hexdigest()
            for case in audit["cases"]}
        report_entry["declared_binding"]["cut_replay_sha256_match"] = all(
            shas[c["case"]] == c["cut_replay"]["sha256"]
            for c in audit["cases"])
    if name == "NEAR_GOAL.tar":
        raw = members(blob)
        report_entry["declared_binding"]["terminal_status_match"] = (
            json.loads(raw["TERMINAL.json"])["status"]
            == "COLAB_REFLECTED_THREE_CASES_EXECUTED"
            and audit["status"] == "ALL_THREE_REFLECTED_CASES_AUDITED")
    return all(v is True or isinstance(v, str)
               for v in report_entry["declared_binding"].values())


def check(ref):
    sources = load_sources(ref)
    manifest = json.loads(sources.pop("MANIFEST.json"))
    plan = json.loads(PLAN_PATH.read_text())
    verified_rows = load_verified_rows()
    report = {"schema": "b-colab20261120-reconciliation-v1",
              "ref": ref or "worktree",
              "archives": {}, "findings": [], "pass": True}
    for entry in manifest["files"]:
        name = entry["file"]
        item = {"manifest": entry}
        blob = sources.get(name)
        if blob is None:
            item["verdict"] = "missing"
            report["pass"] = False
        else:
            item["sha256_match"] = (hashlib.sha256(blob).hexdigest()
                                    == entry["sha256"])
            item["bytes_match"] = len(blob) == entry["bytes"]
            ok = item["sha256_match"] and item["bytes_match"]
            if name in AUDIT_BINDINGS and ok:
                item["verdict"] = reproduce_audit(
                    name, blob, plan, verified_rows, item)
                if item["verdict"] != "audited":
                    ok = False
            elif name in DECLARED_BINDINGS and ok:
                ok = bind_declared(name, blob, item, ref)
                item["verdict"] = "receipt-only"
            elif name in RECEIPT_ONLY:
                item["verdict"] = "receipt-only"
            elif name in OUT_OF_SCOPE:
                item["verdict"] = "out-of-scope"
                try:
                    json.loads(blob)
                    item["payload"] = "json-probe (name lies: not a tar)"
                except Exception:
                    ok = False
            else:
                item["verdict"] = "unclassified"
                ok = False
            if not ok:
                report["pass"] = False
        report["archives"][name] = item
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="origin/codex/devin-r0")
    parser.add_argument("--worktree", action="store_true")
    parser.add_argument("--write", default=str(HERE / "colab_20261120_reconciliation.json"))
    args = parser.parse_args()
    report = check(None if args.worktree else args.ref)
    out = json.dumps(report, indent=1, sort_keys=True) + "\n"
    if args.write:
        Path(args.write).write_text(out)
    else:
        print(out)
    print(json.dumps({"pass": report["pass"], "verdicts": {
        n: a["verdict"] for n, a in report["archives"].items()}}))
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
