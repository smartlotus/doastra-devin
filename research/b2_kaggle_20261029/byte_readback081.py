"""B2 provider-byte readback plan and offline verifier.

This module never calls Kaggle, uploads, downloads, launches a kernel, or reads
credentials.  It verifies bytes that a separately authorized operator placed in
``--root``.  ``plan()`` emits the exact CLI commands an operator may run later;
the commands are data, not subprocess calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

SCHEMA = "b2_byte_readback081"
DEFAULT_MATERIALIZATION = (
    "reports/b2_kaggle_20261026/student_forward073/revision002/final001/"
    "MATERIALIZATION.json"
)


def sha256(path: Path, chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _check_file(path: Path, expected: dict[str, Any], label: str) -> dict[str, Any]:
    if not path.is_file():
        return {"label": label, "path": str(path), "status": "MISSING"}
    actual_size = path.stat().st_size
    actual_sha = sha256(path)
    expected_size = expected.get("bytes")
    expected_sha = expected.get("sha256")
    status = "PASS" if actual_size == expected_size and (expected_sha is None or actual_sha == expected_sha) else "MISMATCH"
    return {"label": label, "path": str(path), "bytes": actual_size,
            "sha256": actual_sha, "expected_bytes": expected_size,
            "expected_sha256": expected_sha, "status": status}


def _member_checks(path: Path, members: dict[str, Any]) -> list[dict[str, Any]]:
    if not path.is_file():
        return [{"status": "MISSING", "path": str(path)}]
    rows: list[dict[str, Any]] = []
    with tarfile.open(path, "r:*") as archive:
        names = {member.name: member for member in archive.getmembers() if member.isfile()}
        for name, expected in sorted(members.items()):
            member = names.get(name)
            if member is None:
                rows.append({"member": name, "status": "MISSING"})
                continue
            with archive.extractfile(member) as stream:  # type: ignore[arg-type]
                digest = hashlib.sha256()
                while block := stream.read(1024 * 1024):
                    digest.update(block)
            rows.append({"member": name, "bytes": member.size, "sha256": digest.hexdigest(),
                         "expected_bytes": expected["bytes"], "expected_sha256": expected["sha256"],
                         "status": "PASS" if member.size == expected["bytes"] and digest.hexdigest() == expected["sha256"] else "MISMATCH"})
        extras = sorted(set(names) - set(members))
        if extras:
            rows.append({"status": "EXTRA_MEMBERS", "members": extras})
    return rows


def plan(materialization: dict[str, Any]) -> dict[str, Any]:
    """Return a credential-free, non-executing Kaggle CLI readback plan."""
    packet = materialization["packet_dataset"]
    trace = materialization["trace_dataset"]
    return {
        "schema": SCHEMA,
        "provider_calls": 0,
        "credential_access": False,
        "commands": [
            ["kaggle", "datasets", "files", "-d", packet],
            ["kaggle", "datasets", "download", "-d", packet, "-f", materialization["packet_filename"]],
            ["kaggle", "datasets", "files", "-d", trace],
            ["kaggle", "datasets", "download", "-d", trace, "-f", materialization["trace_filename"]],
        ],
        "version_pins": {"packet": materialization["packet_dataset_version"], "trace": materialization["trace_dataset_version"]},
        "stop_before": ["any version drift", "missing/unknown provider file size", "hash mismatch", "disk reserve below min_free_after_bytes", "any provider mutation"],
    }


def verify(materialization_path: Path, root: Path) -> dict[str, Any]:
    materialization = read_json(materialization_path)
    checks = {
        "model": _check_file(root / "model.safetensors", materialization["model"], "model"),
        "packet": _check_file(root / materialization["packet_filename"], {"bytes": materialization["compact_archive_bytes"]["packet"]}, "packet_archive"),
        "trace": _check_file(root / materialization["trace_filename"], {"bytes": materialization["compact_archive_bytes"]["trace"]}, "trace_archive"),
    }
    checks["packet_members"] = _member_checks(root / materialization["packet_filename"], materialization["packet_members"])
    checks["trace_members"] = _member_checks(root / materialization["trace_filename"], materialization["trace_members"])
    rows = [checks["model"], checks["packet"], checks["trace"], *checks["packet_members"], *checks["trace_members"]]
    passed = bool(rows) and all(row.get("status") == "PASS" for row in rows)
    return {"schema": SCHEMA, "status": "BYTE_READBACK_PASS" if passed else "BYTE_READBACK_INCOMPLETE_OR_MISMATCH",
            "materialization": str(materialization_path), "root": str(root), "checks": checks,
            "provider_calls": 0, "science_calls": 0, "stop_boundary_preserved": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materialization", type=Path, default=Path(DEFAULT_MATERIALIZATION))
    parser.add_argument("--root", type=Path, help="offline directory containing readback bytes")
    parser.add_argument("--plan", action="store_true", help="print credential-free CLI plan")
    args = parser.parse_args()
    materialization = read_json(args.materialization)
    result = plan(materialization) if args.plan else verify(args.materialization, args.root) if args.root else plan(materialization)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
