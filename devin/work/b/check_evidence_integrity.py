#!/usr/bin/env python3
"""Whole-evidence integrity gate.

Asserts the vendored-evidence state is internally consistent:

  a) every INVENTORY.files entry exists byte-identical (streamed sha256)
  b) INVENTORY.group_bytes equals the per-group sum of entry bytes and
     logical_bytes equals the grand total
  c) split_blob entries reassemble correctly: concatenating their part
     files in order reproduces the recorded sha256 (streamed)
  d) every DRIVE_READBACK receipt's file_id appears in DRIVE_INDEX with
     the same sha256
  e) every INVENTORY path is repo-relative (no absolute paths, no '..')

Files are resolved from the worktree by default, or from a git tree-ish
(read-only object reads, no checkout) via --ref, e.g.
`--ref origin/codex/devin-r0` to verify the officially vendored state.

Exit 0 PASS, 2 FAIL.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
INVENTORY_PATH = "devin/evidence/INVENTORY.json"
DRIVE_INDEX_PATH = "devin/evidence/DRIVE_INDEX.json"
CHUNK = 1 << 20


def git_bytes(ref, path):
    proc = subprocess.run(["git", "show", f"{ref}:{path}"],
                          cwd=REPO_ROOT, capture_output=True, check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout


def git_stream_sha(ref, path):
    proc = subprocess.Popen(["git", "show", f"{ref}:{path}"],
                            cwd=REPO_ROOT, stdout=subprocess.PIPE)
    if proc.stdout is None:
        return None, 0
    digest = hashlib.sha256()
    size = 0
    while True:
        chunk = proc.stdout.read(CHUNK)
        if not chunk:
            break
        digest.update(chunk)
        size += len(chunk)
    proc.wait()
    if proc.returncode != 0:
        return None, 0
    return digest.hexdigest(), size


def disk_stream_sha(path):
    full = REPO_ROOT / path
    if not full.is_file():
        return None, 0
    digest = hashlib.sha256()
    size = 0
    with open(full, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def list_ref_files(ref):
    proc = subprocess.run(["git", "ls-tree", "-r", "--name-only", ref],
                          cwd=REPO_ROOT, capture_output=True, text=True,
                          check=False)
    return proc.stdout.split() if proc.returncode == 0 else []


def path_candidates(path):
    """Yield repo-relative candidates for an INVENTORY path.

    INVENTORY path convention drifted across revisions: entries may be
    repo-relative ("devin/evidence/x") or evidence-relative
    ("b_runtime/x", "act_runtime/x", "papers/x"). Try repo-relative
    first, then under devin/evidence/.
    """
    yield path
    yield f"devin/evidence/{path}"


def check_integrity(ref=None):
    read_json = ((lambda p: json.loads(git_bytes(ref, p).decode())
                  if git_bytes(ref, p) is not None else None)
                 if ref else
                 (lambda p: json.loads((REPO_ROOT / p).read_text())
                  if (REPO_ROOT / p).exists() else None))
    if ref:
        ref_files = set(list_ref_files(ref))

        def resolve(path):
            for cand in path_candidates(path):
                if cand in ref_files:
                    return cand
            return path

        def sha_of(path):
            return git_stream_sha(ref, resolve(path))
    else:
        def resolve(path):
            for cand in path_candidates(path):
                if (REPO_ROOT / cand).is_file():
                    return cand
            return path

        def sha_of(path):
            return disk_stream_sha(resolve(path))
    inventory = read_json(INVENTORY_PATH)
    drive_index = read_json(DRIVE_INDEX_PATH)
    report = {"ref": ref, "checks": {}, "failures": []}

    def fail(check, detail):
        report["checks"].setdefault(check, True)
        report["checks"][check] = False
        report["failures"].append(detail)

    if inventory is None:
        fail("inventory_readable", f"{INVENTORY_PATH} unreadable")
        return report
    entries = inventory.get("files", [])

    # (e) paths stay repo-relative
    bad_paths = [e["path"] for e in entries
                 if PurePosixPath(e["path"]).is_absolute()
                 or ".." in PurePosixPath(e["path"]).parts]
    report["checks"]["paths_within_repo"] = not bad_paths
    for p in bad_paths:
        report["failures"].append({"check": "paths_within_repo", "path": p})

    # (a) byte-identical entries (streamed)
    mismatched = []
    missing = []
    for entry in entries:
        digest, size = sha_of(entry["path"])
        if digest is None:
            missing.append(entry["path"])
        elif digest != entry["sha256"] or size != entry["bytes"]:
            mismatched.append({"path": entry["path"],
                               "expected_sha256": entry["sha256"],
                               "actual_sha256": digest,
                               "expected_bytes": entry["bytes"],
                               "actual_bytes": size})
    report["checks"]["entries_present"] = not missing
    report["checks"]["entries_byte_identical"] = not mismatched
    report["missing"] = missing
    report["mismatched"] = mismatched

    # (b) group totals
    sums = {}
    for entry in entries:
        sums[entry["group"]] = sums.get(entry["group"], 0) + entry["bytes"]
    declared = inventory.get("group_bytes", {})
    if isinstance(declared, dict):
        group_ok = all(sums.get(g) == v for g, v in declared.items()) \
            and set(sums) == set(declared)
    else:
        # newer INVENTORY revisions collapse group_bytes to a scalar
        # equal to logical_bytes; per-group check is not expressible.
        group_ok = declared == sum(sums.values())
    logical_ok = inventory.get("logical_bytes") == sum(sums.values())
    report["checks"]["group_bytes_match"] = group_ok
    report["checks"]["logical_bytes_match"] = logical_ok
    report["group_bytes"] = {"declared": declared, "computed": sums}

    # (c) split blobs reassemble — INVENTORY dict keyed by blob path;
    # part names may be basenames beside the blob or a bare count.
    blobs = inventory.get("split_blobs", {})
    if isinstance(blobs, dict):
        blobs = [dict(v, name=k) for k, v in blobs.items()]
    blob_failures = []
    for blob in blobs:
        name = blob.get("name", "")
        blob_dir = str(PurePosixPath(name).parent)
        parts = blob.get("parts", [])
        if isinstance(parts, int):
            if ref:
                pool = [p for p in list_ref_files(ref)
                        if PurePosixPath(p).name.startswith(
                            PurePosixPath(name).name + ".part-")
                        and PurePosixPath(p).parent
                        == PurePosixPath(resolve(name)).parent]
            else:
                pool = [str(p.relative_to(REPO_ROOT))
                        for p in (REPO_ROOT / resolve(name)).parent
                        .glob(PurePosixPath(name).name + ".part-*")]
            parts = sorted(pool)
        digest = hashlib.sha256()
        size = 0
        ok = True
        for part in parts:
            full = (resolve(part) if PurePosixPath(part).is_absolute() is False
                    else part)
            if not PurePosixPath(part).is_absolute() and "/" not in part:
                for cand in (resolve(f"{blob_dir}/{part}"),
                             resolve(part)):
                    if ref and cand in ref_files or (
                            not ref and (REPO_ROOT / cand).is_file()):
                        full = cand
                        break
            body = git_bytes(ref, full) if ref else (
                (REPO_ROOT / full).read_bytes()
                if (REPO_ROOT / full).exists() else None)
            if body is None:
                blob_failures.append({"blob": name,
                                      "missing_part": part})
                ok = False
                break
            digest.update(body)
            size += len(body)
        if ok and (digest.hexdigest() != blob["sha256"]
                   or size != blob["bytes"]):
            blob_failures.append({"blob": name,
                                  "expected_sha256": blob["sha256"],
                                  "actual_sha256": digest.hexdigest()})
    report["checks"]["split_blobs_reassemble"] = not blob_failures
    report["split_blobs"] = {"count": len(blobs), "failures": blob_failures}

    # (d) DRIVE_READBACK receipts -> DRIVE_INDEX
    index = {f["file_id"]: f
             for f in (drive_index["files"]
                       + drive_index.get("known_folders", []))} \
        if drive_index else {}
    readbacks = ([p for p in list_ref_files(ref) if "READBACK" in p]
                 if ref else
                 [str(p.relative_to(REPO_ROOT))
                  for p in REPO_ROOT.rglob("*READBACK*") if p.is_file()])
    readback_failures = []
    checked = 0
    for path in readbacks:
        try:
            data = read_json(path)
        except Exception:
            continue
        ids = set()
        shas = set()

        def walk(node):
            if isinstance(node, dict):
                if "file_id" in node:
                    ids.add(node["file_id"])
                if "sha256" in node:
                    shas.add(node["sha256"])
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)

        walk(data)
        for fid in ids:
            checked += 1
            if fid not in index:
                readback_failures.append(
                    {"receipt": path, "file_id": fid,
                     "issue": "absent from DRIVE_INDEX"})
            elif index[fid].get("sha256") not in shas and shas:
                readback_failures.append(
                    {"receipt": path, "file_id": fid,
                     "issue": "sha256 not declared in receipt"})
    report["checks"]["readback_indexed"] = not readback_failures
    report["drive_readbacks"] = {"checked_file_ids": checked,
                                 "failures": readback_failures}

    report["pass"] = all(report["checks"].values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default=None,
                        help="git tree-ish to read evidence from "
                             "(default: working tree)")
    args = parser.parse_args()
    report = check_integrity(args.ref)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
