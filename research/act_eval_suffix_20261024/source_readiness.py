"""Offline readiness check for a prepared ACT-TIME suffix packet.

The check is intentionally read-only: it validates local bytes and manifests
only.  It never contacts a provider or turns a prospective packet into a
deployment binding.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .source_freeze import SOURCE_PATHS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACKET = ROOT / ".runtime/act_eval_suffix_20261024/packet002"
DEFAULT_FREEZE = ROOT / "reports/act_time_formal_archive_20261024/SOURCE_FREEZE_002.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate(packet: Path = DEFAULT_PACKET, freeze: Path = DEFAULT_FREEZE) -> dict[str, Any]:
    """Return a deterministic offline readiness report for ``packet``."""
    packet = Path(packet).resolve()
    freeze = Path(freeze).resolve()
    prepared = _read(packet / "SUFFIX_PREPARED.json")
    closure = _read(packet / "cold" / "SOURCE_CLOSURE.json")
    frozen = _read(freeze)
    failures: list[str] = []
    index_path = packet / "SOURCE_INDEX.json"
    if index_path.is_file():
        index = _read(index_path)
    else:
        index = {}
        failures.append("SOURCE_INDEX.json is missing")

    if prepared.get("status") != "SUFFIX_PACKET_VERIFIED_HOST_ADMISSION_REQUIRED":
        failures.append("prepared status is not host-admission-required")
    if prepared.get("actual_native_calls") != 0:
        failures.append("packet records native calls")
    archive = packet / "SOURCE_PACKET.tar"
    if not archive.is_file():
        failures.append("SOURCE_PACKET.tar is missing")
    else:
        if archive.stat().st_size != prepared.get("source_packet_bytes"):
            failures.append("SOURCE_PACKET.tar byte count differs from preparation")
        if sha256(archive) != prepared.get("source_packet_sha256"):
            failures.append("SOURCE_PACKET.tar hash differs from preparation")

    files = closure.get("files", {})
    for relative, expected in files.items():
        path = packet / "cold" / relative
        if not path.is_file():
            failures.append(f"closure member missing: {relative}")
            continue
        if path.stat().st_size != expected.get("bytes") or sha256(path) != expected.get("sha256"):
            failures.append(f"closure member drift: {relative}")

    frozen_hashes = frozen.get("source_sha256", {})
    # SOURCE_CLOSURE is the import closure and intentionally omits the suffix
    # package itself; SOURCE_INDEX is the complete packet inventory.
    packet_hashes = {name: index.get(name, {}).get("sha256") for name in SOURCE_PATHS}
    for name in SOURCE_PATHS:
        if packet_hashes[name] is None:
            failures.append(f"suffix source absent from packet closure: {name}")
        elif packet_hashes[name] != frozen_hashes.get(name):
            failures.append(f"suffix source differs from current source freeze: {name}")

    return {
        "schema": "act-time-suffix.source-readiness.v1",
        "status": "OFFLINE_SOURCE_CLOSURE_READY" if not failures else "OFFLINE_SOURCE_CLOSURE_BLOCKED",
        "cloud_admission": False,
        "provider_calls": 0,
        "deployment_ready": False,
        "packet": packet.relative_to(ROOT).as_posix() if packet.is_relative_to(ROOT) else str(packet),
        "freeze": freeze.relative_to(ROOT).as_posix() if freeze.is_relative_to(ROOT) else str(freeze),
        "closure_members": len(files),
        "suffix_sources": len(SOURCE_PATHS),
        "failures": failures,
    }


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2, sort_keys=True))
