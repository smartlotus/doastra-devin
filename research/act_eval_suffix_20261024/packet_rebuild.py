"""Strictly offline ACT-TIME suffix packet rebuild fixture.

The historical packet is incomplete against the current source freeze.  This
module therefore creates a *new* source-only fixture and a manifest that can
be audited later; it deliberately does not claim to assemble a deployable
packet.  No provider, cloud, native, or model operation is reachable here.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from .closure_reconciliation import build as build_reconciliation
from .source_freeze import SOURCE_PATHS, sha256
from .source_readiness import DEFAULT_FREEZE, DEFAULT_PACKET

ROOT = Path(__file__).resolve().parents[2]
OLD_PACKET = DEFAULT_PACKET.resolve()
OLD_BINDING = ROOT / "reports/act_time_formal_archive_20261024/HOST_BINDING_DRAFT_003.json"


def _canonical_digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _safe_relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _forbidden_destination(destination: Path) -> bool:
    """Return true for the historical packet, its descendants, or binding."""
    destination = destination.resolve()
    if destination == OLD_BINDING.resolve() or destination == OLD_PACKET:
        return True
    try:
        destination.relative_to(OLD_PACKET)
        return True
    except ValueError:
        pass
    return False


def plan(root: Path = ROOT, packet: Path = DEFAULT_PACKET, freeze: Path = DEFAULT_FREEZE) -> dict[str, Any]:
    """Build a deterministic, read-only rebuild plan from local evidence."""
    root, packet, freeze = Path(root).resolve(), Path(packet).resolve(), Path(freeze).resolve()
    reconciliation = build_reconciliation(packet=packet, freeze=freeze)
    source_rows: list[dict[str, Any]] = []
    for relative in SOURCE_PATHS:
        source = root / relative
        row: dict[str, Any] = {"path": relative, "exists": source.is_file()}
        if source.is_file():
            row.update(bytes=source.stat().st_size, sha256=sha256(source))
        source_rows.append(row)
    missing = [row["path"] for row in source_rows if not row["exists"]]
    drift = [row["path"] for row in reconciliation["suffix"] if row["state"] == "DRIFT"]
    packet_complete = not missing and not drift and not reconciliation["closure_member_drift"]
    return {
        "schema": "act-time-suffix.packet-rebuild-plan.v1",
        "status": "PLAN_ONLY",
        "fixture_only": True,
        "complete_packet": False,
        "packet_complete_against_current_evidence": packet_complete,
        "cloud_admission": False,
        "provider_calls": 0,
        "actual_native_calls": 0,
        "old_packet_mutated": False,
        "old_binding_mutated": False,
        "root": _safe_relative(root, ROOT),
        "historical_packet": _safe_relative(packet, ROOT),
        "freeze": _safe_relative(freeze, ROOT),
        "source_count": len(source_rows),
        "source_rows": source_rows,
        "missing_sources": missing,
        "packet_source_drift": drift,
        "closure_member_drift": reconciliation["closure_member_drift"],
        "why_not_complete": [
            "historical packet has source drift or missing suffix members",
            "source-only fixture does not contain original evidence and packet contract",
            "fresh host namespace/resource reconciliation is required before any admission",
        ],
        "next_step": "Audit the new fixture, then assemble a fresh packet only after all source and evidence contracts are available.",
    }


def write_fixture(destination: Path, *, root: Path = ROOT, packet: Path = DEFAULT_PACKET,
                  freeze: Path = DEFAULT_FREEZE) -> dict[str, Any]:
    """Create a new source-only fixture; refuse existing or historical paths."""
    destination = Path(destination).resolve()
    if _forbidden_destination(destination):
        raise ValueError("refusing to write historical packet or binding")
    if destination.exists():
        raise FileExistsError(f"fixture destination already exists: {destination}")
    value = plan(root=root, packet=packet, freeze=freeze)
    destination.mkdir(parents=True)
    source_root = destination / "sources"
    for row in value["source_rows"]:
        if not row["exists"]:
            continue
        source = Path(root).resolve() / row["path"]
        target = source_root / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    manifest = {
        "schema": "act-time-suffix.source-fixture.v1",
        "status": "FIXTURE_ONLY_INCOMPLETE",
        "fixture_only": True,
        "complete_packet": False,
        "cloud_admission": False,
        "provider_calls": 0,
        "actual_native_calls": 0,
        "source_count": value["source_count"],
        "sources": value["source_rows"],
        "plan_sha256": _canonical_digest(value),
    }
    (destination / "REBUILD_PLAN.json").write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (destination / "SOURCE_FIXTURE.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def validate_fixture(destination: Path, *, root: Path = ROOT) -> dict[str, Any]:
    """Verify fixture bytes and safety markers without importing consumers."""
    destination = Path(destination).resolve()
    manifest_path = destination / "SOURCE_FIXTURE.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    for row in manifest.get("sources", []):
        target = destination / "sources" / row["path"]
        if not row.get("exists"):
            failures.append(f"source unavailable at build time: {row['path']}")
        elif not target.is_file():
            failures.append(f"fixture source missing: {row['path']}")
        elif target.stat().st_size != row.get("bytes") or sha256(target) != row.get("sha256"):
            failures.append(f"fixture source drift: {row['path']}")
    failures.extend([] if manifest.get("complete_packet") is False else ["fixture cannot claim complete packet"])
    failures.extend([] if manifest.get("cloud_admission") is False else ["cloud admission must remain false"])
    failures.extend([] if manifest.get("provider_calls") == 0 else ["provider calls must remain zero"])
    return {
        "schema": "act-time-suffix.source-fixture-validation.v1",
        "status": "FIXTURE_VALID" if not failures else "FIXTURE_INVALID",
        "fixture_only": True,
        "complete_packet": False,
        "cloud_admission": False,
        "provider_calls": 0,
        "failures": failures,
        "fixture": _safe_relative(destination, Path(root).resolve()),
    }


if __name__ == "__main__":
    print(json.dumps(plan(), indent=2, sort_keys=True))
