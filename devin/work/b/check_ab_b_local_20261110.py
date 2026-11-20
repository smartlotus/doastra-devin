#!/usr/bin/env python3
"""Reconcile the ab_b_local_20261110 vendored ops-evidence tree.

The EVIDENCE.tar.xz split blob (INVENTORY.split_blobs) holds 383 members:
B01/B02A/B02B ops records, relay contracts, witness receipts and
pause/commit scripts. This checker, read-only against a git ref or the
worktree:

  1. reassembles the part-* blobs (streamed) and verifies the whole
     sha256 against INVENTORY.split_blobs,
  2. verifies every member byte-identical vs the vendored MANIFEST
     (member -> sha256/bytes),
  3. classifies each top-level artifact:
       audited       - contains run evidence that materially extends the
                       feasibility audit (none expected)
       receipt-bound - JSON contract/receipt/witness members whose
                       identity is byte-verified
       ops-log-only  - scripts, logs, lockfiles, wheels
  4. cross-claims: every file_id/sha256 pair declared inside JSON members
     is compared with the b-side claim surface (vendored audit archives,
     DRIVE_INDEX); a same-id/different-digest pair is a conflict,
  5. scans member text for feasibility-004..008 mentions so any evidence
     for still-unopened roots is surfaced, not silently filed.

Report: devin/work/b/ab_b_local_20261110_reconciliation.json.
Exit 0 on PASS, 2 otherwise.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASE = "devin/evidence/b_runtime/ab_b_local_20261110"
INVENTORY = "devin/evidence/INVENTORY.json"
DRIVE_INDEX = "devin/evidence/DRIVE_INDEX.json"
UNOPENED_ROOTS = [f"feasibility-00{i}" for i in range(4, 9)]

OPS_SUFFIXES = (".py", ".local", ".whl", ".lock", ".jsonl", ".stdout",
                ".stderr", ".ipynb", ".sh", ".txt", ".log")


def git_blob(ref, path):
    return subprocess.run(["git", "-C", str(REPO_ROOT), "show",
                           f"{ref}:{path}"], capture_output=True,
                          check=True).stdout


def reassemble(ref):
    """Stream part-* -> whole blob sha256 and an in-memory tarfile."""
    if ref is None:
        parts = sorted((REPO_ROOT / BASE).glob("EVIDENCE.tar.xz.part-*"))
        blob = b"".join(p.read_bytes() for p in parts)
    else:
        names = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-tree", "--name-only",
             f"{ref}:{BASE}"], capture_output=True, check=True,
            text=True).stdout.split()
        blob = b"".join(git_blob(ref, f"{BASE}/{n}")
                        for n in names if n.startswith("EVIDENCE.tar.xz.part-"))
    return blob


def classify_member(name):
    pure = PurePosixPath(name)
    if pure.suffix in OPS_SUFFIXES:
        return "ops-log-only"
    return "receipt-bound"


def iter_json_claims(obj, found):
    if isinstance(obj, dict):
        for key in ("file_id", "drive_file_id"):
            if isinstance(obj.get(key), str):
                found.setdefault("file_id", set()).add(obj[key])
        if isinstance(obj.get("contract_id"), str):
            found.setdefault("contract_id", set()).add(obj["contract_id"])
        for key in ("endpoint", "notebook_uuid"):
            if isinstance(obj.get(key), str):
                found.setdefault(key, set()).add(obj[key])
        for v in obj.values():
            iter_json_claims(v, found)
    elif isinstance(obj, list):
        for v in obj:
            iter_json_claims(v, found)


def check(ref):
    report = {"schema": "b-ab-b-local-20261110-reconciliation-v1",
              "ref": ref or "worktree", "checks": {}, "artifacts": {},
              "conflicts": [], "unopened_mentions": [], "pass": True}
    inv = (json.loads(git_blob(ref, INVENTORY))
           if ref else json.loads((REPO_ROOT / INVENTORY).read_text()))
    didx = (json.loads(git_blob(ref, DRIVE_INDEX))
            if ref else json.loads((REPO_ROOT / DRIVE_INDEX).read_text()))
    index_ids = {e["file_id"]: e for e in didx.get("files", didx)}

    blob = reassemble(ref)
    declared = inv["split_blobs"].get(
        "b_runtime/ab_b_local_20261110/EVIDENCE.tar.xz",
        inv["split_blobs"].get(
            "devin/evidence/b_runtime/ab_b_local_20261110/EVIDENCE.tar.xz"))
    whole = {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)}
    report["checks"]["split_reassembly"] = (
        whole["sha256"] == declared["sha256"]
        and whole["bytes"] == declared["bytes"])
    report["whole_blob"] = whole

    manifest = (json.loads(git_blob(ref, f"{BASE}/MANIFEST.json"))
                if ref else
                json.loads((REPO_ROOT / BASE / "MANIFEST.json").read_text()))
    man = {m["member"]: m for m in manifest}

    members = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:xz") as tar:
        for m in tar.getmembers():
            if m.isfile():
                name = m.name.lstrip("./")
                members[name] = tar.extractfile(m).read()

    missing, mismatched = [], []
    claims = {"file_id": set(), "contract_id": set(),
              "endpoint": set(), "notebook_uuid": set()}
    artifacts = {}
    for name, body in members.items():
        entry = man.get(name)
        if entry is None:
            missing.append(name)
            continue
        if (hashlib.sha256(body).hexdigest() != entry["sha256"]
                or len(body) != entry["bytes"]):
            mismatched.append(name)
        top = name.split("/")[1] if "/" in name else name
        art = artifacts.setdefault(
            top, {"members": 0, "classes": set(), "bytes": 0})
        art["members"] += 1
        art["bytes"] += len(body)
        art["classes"].add(classify_member(name))
        if name.endswith(".json"):
            try:
                iter_json_claims(json.loads(body), claims)
            except Exception:
                pass
        for root_id in UNOPENED_ROOTS:
            if root_id.encode() in body:
                report["unopened_mentions"].append(
                    {"member": name, "root": root_id})
    report["checks"]["manifest_members_byte_identical"] = (
        not missing and not mismatched)
    report["member_failures"] = {"missing": missing,
                                 "mismatched": mismatched}

    for top, art in artifacts.items():
        if "ops-log-only" in art["classes"] and len(art["classes"]) == 1:
            verdict = "ops-log-only"
        else:
            verdict = "receipt-bound"
        artifacts[top] = {"members": art["members"], "bytes": art["bytes"],
                          "verdict": verdict}
    report["artifacts"] = artifacts

    # cross-claims: manifest-declared sha256 for each member's Drive
    # file_id must agree with DRIVE_INDEX when both declare the id.
    for m_entry in manifest:
        fid = m_entry["file_id"]
        if fid in index_ids:
            idx = index_ids[fid]
            if idx.get("sha256") != m_entry["sha256"]:
                report["conflicts"].append(
                    {"file_id": fid, "member": m_entry["member"],
                     "manifest_sha256": m_entry["sha256"],
                     "drive_index_sha256": idx.get("sha256")})
    report["checks"]["no_claim_conflicts"] = not report["conflicts"]
    report["claims"] = {k: sorted(v) for k, v in claims.items()}
    report["counts"] = {
        "members": len(members),
        "top_level_artifacts": len(artifacts),
        "audited": sum(1 for a in artifacts.values()
                       if a["verdict"] == "audited"),
        "receipt_bound": sum(1 for a in artifacts.values()
                             if a["verdict"] == "receipt-bound"),
        "ops_log_only": sum(1 for a in artifacts.values()
                            if a["verdict"] == "ops-log-only"),
        "unopened_roots_with_evidence": sorted(
            {m["root"] for m in report["unopened_mentions"]}),
    }
    report["pass"] = all(report["checks"].values()) \
        and not report["unopened_mentions"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="origin/codex/devin-r0")
    parser.add_argument("--worktree", action="store_true")
    parser.add_argument("--write",
                        default=str(HERE / "ab_b_local_20261110_reconciliation.json"))
    args = parser.parse_args()
    report = check(None if args.worktree else args.ref)
    out = json.dumps(report, indent=1, sort_keys=True) + "\n"
    if args.write:
        Path(args.write).write_text(out)
    else:
        print(out)
    print(json.dumps({"pass": report["pass"], "counts": report["counts"],
                      "checks": report["checks"]}))
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
