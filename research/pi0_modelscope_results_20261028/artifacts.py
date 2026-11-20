"""Bounded, explicit run artifact export and independent full-byte verification.

No provider calls, downloads, extraction, source deletion or recursive discovery.
Controller must quiesce writers and supply the allowlist; this is not a sandbox
against a malicious process concurrently replacing filesystem path components.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import zipfile

FLOOR = 3 * 1024**3
CHUNK = 64 * 1024
JSON_LIMIT = 1024**2
MANIFEST = "artifact-manifest.json"
STATUSES = ("NOT_RUN", "TECHNICAL_FAILURE", "INVALID", "UNKNOWN", "RUNNING",
            "QUALIFICATION_PREFIX_COMPLETE", "VALID_FAILURE", "VALID_SUCCESS")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_name(name):
    require(isinstance(name, str) and 0 < len(name) <= 512, "invalid path")
    require(not any(ord(c) < 32 for c in name), "control character in path")
    require("\\" not in name and ":" not in name, "nonportable path")
    parts = name.split("/")
    require(all(p not in ("", ".", "..") and p == p.rstrip(" .") for p in parts), "unsafe relative path")
    require(not PurePosixPath(name).is_absolute(), "absolute path")
    for p in parts:
        low = p.lower()
        require(not re.search(r"private|access|credential|secret|token|password", low), "credential-like path")
        require(not low.startswith((".env", ".ssh", ".aws", ".azure", ".config", ".git")), "private configuration path")
        require(not re.fullmatch(r"(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?", low), "reserved path")
    require(not name.lower().endswith((".zip", ".tar", ".gz", ".tgz", ".7z", ".pem", ".key")), "archive or key input forbidden")
    require(name.casefold() != MANIFEST.casefold(), "reserved manifest path")
    return name


def plain_path(path):
    path = Path(os.path.abspath(path))
    for p in (path, *path.parents):
        if p.exists() or p.is_symlink():
            s = p.lstat()
            require(not stat.S_ISLNK(s.st_mode), "symlink forbidden")
            require(not getattr(s, "st_file_attributes", 0) & 1024, "reparse point forbidden")
    return path


def source_path(root, name):
    path = plain_path(root / safe_name(name))
    require(path.is_file(), "allowlisted file absent")
    require(path.is_relative_to(root), "path outside source root")
    return path


def read_json(path):
    with open(plain_path(path), "rb") as f:
        data = f.read(JSON_LIMIT + 1)
    require(len(data) <= JSON_LIMIT, "JSON exceeds 1 MiB")
    return json.loads(data)


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()


def limits(value):
    keys = ("max_file_bytes", "max_total_bytes", "max_archive_bytes", "min_free_bytes")
    require(isinstance(value, dict) and set(value) == set(keys), "explicit budgets required")
    require(all(type(value[k]) is int and value[k] > 0 for k in keys), "invalid budget")
    require(value["min_free_bytes"] >= FLOOR, "minimum disk floor is 3 GiB")
    return value


def free_check(path, budget, reserve=0):
    require(shutil.disk_usage(path).free - reserve >= budget["min_free_bytes"], "disk floor/reservation failed")


def digest_stream(stream, cap, target=None, disk_check=None):
    h = hashlib.sha256()
    size = 0
    while True:
        block = stream.read(min(CHUNK, cap - size + 1))
        if not block:
            break
        size += len(block)
        require(size <= cap, "file exceeds byte limit")
        h.update(block)
        if target is not None:
            if disk_check:
                disk_check()
            target.write(block)
    return size, h.hexdigest()


def validate_manifest(m, budget):
    require(isinstance(m, dict) and set(m) == {"schema", "run_id", "files"}, "invalid manifest")
    require(m["schema"] == 1 and isinstance(m["run_id"], str) and 0 < len(m["run_id"]) <= 256, "invalid run identity")
    require(isinstance(m["files"], list) and 0 < len(m["files"]) <= 4096, "invalid file count")
    seen, total = set(), 0
    for item in m["files"]:
        require(isinstance(item, dict) and set(item) == {"path", "size", "sha256"}, "invalid file entry")
        name = safe_name(item["path"])
        require(name.casefold() not in seen, "duplicate path")
        seen.add(name.casefold())
        require(type(item["size"]) is int and 0 <= item["size"] <= budget["max_file_bytes"], "file size budget")
        require(isinstance(item["sha256"], str) and re.fullmatch("[0-9a-f]{64}", item["sha256"]), "invalid SHA256")
        total += item["size"]
    require(total <= budget["max_total_bytes"], "total byte budget")
    require(len(canonical(m)) <= JSON_LIMIT, "manifest exceeds 1 MiB")
    return total


def export(root, request, archive, manifest_path):
    require(set(request) == {"run_id", "paths", "budgets"}, "invalid controller request")
    budget = limits(request["budgets"])
    root = plain_path(root)
    archive, manifest_path = plain_path(archive), plain_path(manifest_path)
    require(archive != manifest_path, "output paths overlap")
    require(not archive.exists() and not manifest_path.exists(), "exclusive outputs already exist")
    require(archive.parent.is_dir() and manifest_path.parent.is_dir(), "output parents must exist")
    names = request["paths"]
    require(isinstance(names, list) and 0 < len(names) <= 4096, "explicit nonempty allowlist required")
    require(all(isinstance(n, str) for n in names), "invalid allowlist")
    require(len({n.casefold() for n in names}) == len(names), "duplicate allowlist")
    files = []
    total = 0
    for name in names:
        p = source_path(root, name)
        require(p not in (archive, manifest_path), "output/input loop")
        with p.open("rb") as f:
            size, sha = digest_stream(f, min(budget["max_file_bytes"], budget["max_total_bytes"] - total))
        total += size
        files.append({"path": name, "size": size, "sha256": sha})
    manifest = {"schema": 1, "run_id": request["run_id"], "files": files}
    validate_manifest(manifest, budget)
    encoded = canonical(manifest)
    # ZIP_STORED; conservative allowance for filenames, headers, ZIP64 and trailer.
    bound = total + len(encoded) + 1024 * (len(files) + 2) + sum(4 * len(x["path"].encode()) for x in files)
    require(bound <= budget["max_archive_bytes"], "archive budget too small")
    free_check(archive.parent, budget, bound + len(encoded))
    free_check(manifest_path.parent, budget, bound + len(encoded))
    # Failures retain incomplete outputs for diagnosis; never accepted by verifier.
    with archive.open("xb") as out:
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            z.writestr(MANIFEST, encoded)
            for entry in files:
                with source_path(root, entry["path"]).open("rb") as f, z.open(entry["path"], "w", force_zip64=True) as dest:
                    size, sha = digest_stream(f, entry["size"], dest, lambda: free_check(archive.parent, budget, CHUNK))
                require((size, sha) == (entry["size"], entry["sha256"]), "source changed during export")
        out.flush()
        os.fsync(out.fileno())
    require(archive.stat().st_size <= budget["max_archive_bytes"], "archive byte cap")
    with manifest_path.open("xb") as f:
        f.write(encoded)
        f.flush()
        os.fsync(f.fileno())
    return verify(archive, manifest, budget)


def verify(archive, expected, budgets):
    """Verify downloaded archive against separately retained trusted manifest."""
    budget = limits(budgets)
    total = validate_manifest(expected, budget)
    archive = plain_path(archive)
    require(archive.stat().st_size <= budget["max_archive_bytes"], "archive byte cap")
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        require(len(infos) == len(expected["files"]) + 1, "omitted/extra/duplicate archive entries")
        expected_names = {MANIFEST, *(e["path"] for e in expected["files"])}
        require({i.filename for i in infos} == expected_names, "archive inventory mismatch")
        for i in infos:
            require(i.compress_type == zipfile.ZIP_STORED and not i.flag_bits & 1, "unexpected compression/encryption")
            require(not i.is_dir() and not stat.S_ISLNK(i.external_attr >> 16), "archive link/directory forbidden")
        info = z.getinfo(MANIFEST)
        require(info.file_size <= JSON_LIMIT, "embedded manifest too large")
        require(z.read(MANIFEST) == canonical(expected), "manifest mismatch")
        for entry in expected["files"]:
            require(z.getinfo(entry["path"]).file_size == entry["size"], "archive file size mismatch")
            with z.open(entry["path"]) as f:
                size, sha = digest_stream(f, entry["size"])
            require((size, sha) == (entry["size"], entry["sha256"]), "full-byte hash mismatch")
    with archive.open("rb") as f:
        size, sha = digest_stream(f, budget["max_archive_bytes"])
    return {"verification": "LOCAL_FULL_BYTE_PASS", "run_id": expected["run_id"], "files": len(expected["files"]), "payload_bytes": total, "archive_bytes": size, "archive_sha256": sha, "provider_durability": "NOT_VERIFIED", "provider_release": "NOT_VERIFIED"}


def summarize(payload):
    require(set(payload) == {"expected_episode_ids", "episodes"}, "episode contract required")
    expected, records = payload["expected_episode_ids"], payload["episodes"]
    require(isinstance(expected, list) and isinstance(records, list), "invalid episode lists")
    require(all(isinstance(x, str) and x for x in expected), "episode IDs must be nonempty strings")
    require(len(expected) == len(set(expected)), "duplicate expected episode ID")
    seen, counts = set(), dict.fromkeys(STATUSES, 0)
    for row in records:
        require(isinstance(row, dict) and "episode_id" in row and "status" in row, "invalid episode")
        identity, status = row["episode_id"], row["status"]
        require(isinstance(identity, str) and identity in expected and identity not in seen, "duplicate/unexpected episode ID")
        require(isinstance(status, str) and status in counts, "unknown episode status")
        if status in ("VALID_SUCCESS", "VALID_FAILURE"):
            require(type(row.get("success")) is bool and row["success"] == (status == "VALID_SUCCESS"), "success/status differs")
        require(type(row.get("qualification", False)) is bool, "qualification must be boolean")
        seen.add(identity)
        counts[status] += 1
    require(seen == set(expected), "episode records omitted; supply explicit NOT_RUN records")
    qualification = [r for r in records if r.get("qualification", False) or r["status"] == "QUALIFICATION_PREFIX_COMPLETE"]
    task_records = [r for r in records if not r.get("qualification", False) and r["status"] != "QUALIFICATION_PREFIX_COMPLETE"]
    valid = [r for r in task_records if r["status"] in ("VALID_SUCCESS", "VALID_FAILURE")]
    successes = sum(r["success"] for r in valid)
    return {"counts": counts, "expected": len(expected), "task_expected": len(task_records),
            "qualification_records": len(qualification), "task_completed": len(valid),
            "task_successes": successes, "task_unresolved_or_invalid": len(task_records) - len(valid),
            "success_fraction_of_task_completed": successes / len(valid) if valid else None,
            "successes_over_task_expected": successes / len(task_records) if task_records else None,
            "summary_scope": "INVENTORY_ONLY_NOT_FROZEN_PAIRED_SCIENTIFIC_ESTIMAND",
            "episode_ids": [r["episode_id"] for r in records], "episodes": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export")
    for arg in ("root", "request", "archive", "manifest"):
        exp.add_argument("--" + arg, required=True)
    ver = sub.add_parser("verify")
    for arg in ("archive", "manifest", "budgets"):
        ver.add_argument("--" + arg, required=True)
    summ = sub.add_parser("summarize")
    summ.add_argument("--records", required=True)
    args = p.parse_args()
    if args.command == "export":
        result = export(args.root, read_json(args.request), args.archive, args.manifest)
    elif args.command == "verify":
        result = verify(args.archive, read_json(args.manifest), read_json(args.budgets))
    else:
        result = summarize(read_json(args.records))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
