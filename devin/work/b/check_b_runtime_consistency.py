#!/usr/bin/env python3
"""b_runtime evidence consistency sweep.

Walks every JSON under devin/evidence/b_runtime/ and every DRIVE_INDEX
entry with group "b". Extracts declarative claims:

  archive  claims  — dicts carrying file_id (+sha256/bytes)
  endpoint claims  — dicts carrying "endpoint"
  terminal claims  — dicts carrying "terminal"
  counts   claims  — dicts carrying controls+physics_steps

Each claim's subject is derived from its source location: a file inside a
root directory claims for that dir (e.g. archive:root_02); a top-level
file claims for its stem; a DRIVE_INDEX entry claims for its label.

Assertions:
  - where >= 2 sources declare the same (subject, field), values must
    agree; any disagreement is FAIL with the conflicting fields listed.
  - single-source claims are reported as "declared_only" (unverifiable).
  - cumulative charge totals (rows where audited, observation counts for
    root_03) must fit within the frozen plan's per-root and total caps.

Exit 0 when there are no conflicts and caps hold, 2 otherwise.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
B_RUNTIME = REPO_ROOT / "devin/evidence/b_runtime"
DRIVE_INDEX_PATH = REPO_ROOT / "devin/evidence/DRIVE_INDEX.json"
PLAN_PATH = REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/prospective/CONDITIONAL_PLAN_001.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_root03_observation import cumulative_denominator  # noqa: E402

CLAIM_FIELDS = ("file_id", "sha256", "bytes", "endpoint", "notebook_uuid",
                "terminal", "controls", "physics_steps", "fte_queries",
                "native_policy_queries", "resets", "teacher_queries",
                "teacher_nfe", "optimizer_updates")


def claim_subject(path, rel_dir):
    if rel_dir and rel_dir != Path("."):
        return str(rel_dir)
    return Path(path).stem


CAP_KEYS = ("caps", "cap", "budget", "budgets", "limits", "max",
            "horizon", "allocation", "total_caps", "per_root_caps",
            "contract", "authorized", "timing")
ROW_KEYS = ("rows", "cells", "row_results")


def extract_claims(node, subject, claims, parent_key=None, in_rows=False):
    if isinstance(node, dict):
        kind = "cap" if parent_key in CAP_KEYS else "obs"
        if not in_rows and ("file_id" in node or "endpoint" in node
                            or "terminal" in node
                            or ("controls" in node and "physics_steps" in node)):
            for key in CLAIM_FIELDS:
                if key in node:
                    claims.setdefault((subject, kind + "." + key), []).append(node[key])
        for key, value in node.items():
            extract_claims(value, subject, claims,
                           parent_key=key,
                           in_rows=in_rows or key in ROW_KEYS)
    elif isinstance(node, list):
        for item in node:
            extract_claims(item, subject, claims,
                           parent_key=parent_key, in_rows=in_rows)


def check_root03_audit(plan):
    """Bind the vendored/produced root_03 INDEPENDENT_AUDIT to evidence.

    Asserts audit.root against the sealed roster entry, status, archive
    sha256 == sha256(ARCHIVE.tar) == observation-declared identity, and
    counts against the vendored observation block. Fields that could not
    be derived offline (INTENT/CONTROLLER_FINAL release epochs) are
    recorded as declared limitations, never as conflicts.
    """
    candidates = [B_RUNTIME / "root_03/INDEPENDENT_AUDIT.json",
                  REPO_ROOT / "devin/work/b/root_03/INDEPENDENT_AUDIT.json"]
    audit_path = next((p for p in candidates if p.exists()), None)
    tars = [B_RUNTIME / "root_03/ARCHIVE.tar",
            REPO_ROOT / "devin/work/b/root_03/ARCHIVE.tar"]
    tar_path = next((p for p in tars if p.exists()), None)
    section = {"present": audit_path is not None,
               "audit_path": str(audit_path) if audit_path else None,
               "checks": {}, "declared_limitations": [
                   "release epochs derived from vendored GUARD_DISPATCH/"
                   "WORKER_OPENED receipts (INTENT/CONTROLLER_FINAL absent)",
                   "audit produced in-cloud by B lane; officially vendored "
                   "by R0 at devin/evidence/b_runtime/root_03/"]}
    if not audit_path:
        section["error"] = "no root_03 audit found"
        return section, False
    audit = json.loads(audit_path.read_text())
    obs = json.loads((B_RUNTIME / "ROOT_03_CLOSEOUT_OBSERVATION.json").read_text())
    roster = next(r for r in plan["roots"] if r["id"] == "feasibility-003")
    checks = section["checks"]
    checks["root_matches_roster"] = audit["root"] == roster
    checks["status_independently_audited"] = (
        audit["status"] == "CONDITIONAL_ROOT_INDEPENDENTLY_AUDITED")
    checks["rows_eight_no_missing"] = (
        len(audit["rows"]) == 8 and audit["missing"] == [])
    checks["counts_match_observation"] = audit["counts"] == obs["counts"]
    checks["terminal_matches_observation"] = (
        audit["status_at_provider"] == obs["terminal"])
    checks["release_endpoint_match"] = (
        audit["release"]["endpoint"] == obs["colab_endpoint"]
        and audit["release"]["notebook_uuid"] == obs["notebook_uuid"])
    checks["archive_identity_match"] = (
        audit["archive"] == obs["archive"])
    if tar_path is not None:
        import hashlib
        checks["archive_binds_to_tar"] = (
            hashlib.sha256(tar_path.read_bytes()).hexdigest()
            == audit["archive"]["sha256"]
            and tar_path.stat().st_size == audit["archive"]["bytes"])
    else:
        checks["archive_binds_to_tar"] = "NOT_VERIFIED (no ARCHIVE.tar)"
    checks["time_caps_pass"] = audit["time_caps_pass"] is True
    ok = all(v is True for v in checks.values())
    return section, ok


A_RUNTIME = REPO_ROOT / "devin/evidence/a_runtime"


def iter_a_runtime_jsons(ref=None):
    """Yield (source, parsed) for every JSON in a_runtime evidence.

    Covers loose files plus JSON members of vendored *.tar.gz archives.
    With ref, archives are read from the git object store (no checkout).
    """
    import io
    import tarfile
    loose = []
    archives = []
    if ref:
        proc = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", ref, "--",
             "devin/evidence/a_runtime/"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        for line in proc.stdout.splitlines():
            if line.endswith(".json"):
                blob = subprocess.run(["git", "show", f"{ref}:{line}"],
                                      cwd=REPO_ROOT, capture_output=True,
                                      check=False).stdout
                loose.append((line, blob))
            elif line.endswith((".tar", ".tar.gz")):
                blob = subprocess.run(["git", "show", f"{ref}:{line}"],
                                      cwd=REPO_ROOT, capture_output=True,
                                      check=False).stdout
                archives.append((line, io.BytesIO(blob)))
    else:
        for path in sorted(A_RUNTIME.rglob("*")):
            if path.name.endswith(".json"):
                loose.append((str(path), path.read_bytes()))
            elif path.name.endswith((".tar", ".tar.gz")):
                archives.append((str(path), open(path, "rb")))
    for source, body in loose:
        try:
            yield source, json.loads(body)
        except Exception:
            continue
    for source, handle in archives:
        with handle:
            with tarfile.open(fileobj=handle) as tar:
                for member in tar.getmembers():
                    if member.isfile() and member.name.endswith(".json"):
                        body = tar.extractfile(member).read()
                        try:
                            yield f"{source}!{member.name}", json.loads(body)
                        except Exception:
                            continue


def b_claim_index(claims):
    """file_id/endpoint value -> sets of companion values declared on b."""
    index = {}
    for (subject, key), values in claims.items():
        field = key.split(".", 1)[-1]
        for value in values:
            index.setdefault(field, {}).setdefault(
                json.dumps(value, sort_keys=True), set()).add(subject)
    return index


def check_a_runtime_intersection(claims, ref=None):
    """Flag a_runtime declarations that conflict with b-side claims.

    A file_id or endpoint appearing on both sides must carry the same
    companion digest/bytes/notebook_uuid; otherwise it is a conflict.
    a_runtime entries contribute no claims of their own.
    """
    b_file_ids = {}
    b_endpoints = {}
    for (subject, key), values in claims.items():
        if subject.startswith("a_runtime"):
            continue
        for value in values:
            if key == "obs.file_id":
                b_file_ids.setdefault(value, set()).add(subject)
            elif key == "obs.endpoint":
                b_endpoints.setdefault(value, set()).add(subject)
    b_sha = {}
    b_bytes = {}
    b_uuid = {}
    for (subject, key), values in claims.items():
        for value in values:
            if key == "obs.sha256":
                b_sha.setdefault(subject, set()).add(value)
            elif key == "obs.bytes":
                b_bytes.setdefault(subject, set()).add(value)
            elif key == "obs.notebook_uuid":
                b_uuid.setdefault(subject, set()).add(value)

    conflicts = []
    seen = 0
    def walk(node, source):
        nonlocal seen
        if isinstance(node, dict):
            fid = node.get("file_id")
            if fid in b_file_ids:
                seen += 1
                if "sha256" in node:
                    subjects = b_file_ids[fid]
                    ok = any(node["sha256"] in b_sha.get(s, ()) or not b_sha.get(s)
                             for s in subjects)
                    if not ok:
                        conflicts.append({"source": source, "file_id": fid,
                                          "a_sha256": node["sha256"]})
            ep = node.get("endpoint")
            if ep in b_endpoints and "notebook_uuid" in node:
                seen += 1
                subjects = b_endpoints[ep]
                ok = any(node["notebook_uuid"] in b_uuid.get(s, ()) or not b_uuid.get(s)
                         for s in subjects)
                if not ok:
                    conflicts.append({"source": source, "endpoint": ep,
                                      "a_notebook_uuid": node["notebook_uuid"]})
            for value in node.values():
                walk(value, source)
        elif isinstance(node, list):
            for item in node:
                walk(item, source)

    sources = 0
    for source, data in iter_a_runtime_jsons(ref):
        sources += 1
        walk(data, source)
    return {"sources_scanned": sources, "shared_entities_checked": seen,
            "conflicts": conflicts}


def check_consistency(plan, a_ref=None):
    claims = {}
    for path in sorted(B_RUNTIME.rglob("*.json")):
        rel = path.relative_to(B_RUNTIME)
        subject = claim_subject(path, rel.parent)
        data = json.loads(path.read_text())
        extract_claims(data, subject, claims)
    index = json.loads(DRIVE_INDEX_PATH.read_text())
    index_subjects = []
    for entry in index["files"]:
        if entry.get("group") != "b":
            continue
        subject = str(entry.get("label") or entry.get("file_id"))
        index_subjects.append(subject)
        extract_claims(entry, subject, claims)

    report = {"subjects": {}, "conflicts": [], "declared_only": [],
              "index_b_entries": index_subjects}
    for (subject, field), values in sorted(claims.items()):
        distinct = sorted({json.dumps(v, sort_keys=True) for v in values})
        entry = report["subjects"].setdefault(subject, {})[field] = {
            "n_sources": len(values), "values": [json.loads(d) for d in distinct]}
        if len(distinct) > 1:
            report["conflicts"].append(
                {"subject": subject, "field": field,
                 "values": [json.loads(d) for d in distinct],
                 "n_sources": len(values)})
        elif len(values) == 1:
            report["declared_only"].append(
                {"subject": subject, "field": field, "value": values[0]})

    ledger = cumulative_denominator(plan)
    caps_ok = ledger["within_total_caps"] and all(
        v["observed"] <= v["cap"]
        for v in ledger["cumulative_charges_vs_total_caps"].values())
    report["caps"] = {"cumulative": ledger, "within_caps": caps_ok}

    r03, r03_ok = check_root03_audit(plan)
    report["root_03_audit"] = r03

    # Remaining roster roots: vendored evidence inventory vs unopened.
    unopened = []
    for entry in plan["roots"]:
        rid = entry["id"]
        dirs = [d.name for d in sorted(B_RUNTIME.iterdir())
                if d.is_dir() and (d / "INDEPENDENT_AUDIT.json").exists()
                and json.loads((d / "INDEPENDENT_AUDIT.json").read_text())
                .get("root", {}).get("id") == rid]
        unopened.append({"root_id": rid, "vendored_audit_dirs": dirs})
    report["roster_evidence"] = unopened

    intersection = check_a_runtime_intersection(claims, a_ref)
    report["a_runtime_intersection"] = intersection
    report["conflicts"].extend(intersection["conflicts"])

    report["pass"] = (not report["conflicts"] and caps_ok
                      and (not r03["present"] or r03_ok))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-ref", default=None,
                        help="git ref to read devin/evidence/a_runtime/ "
                             "from (default: working tree)")
    args = parser.parse_args()
    plan = json.loads(PLAN_PATH.read_text())
    report = check_consistency(plan, a_ref=args.a_ref)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
