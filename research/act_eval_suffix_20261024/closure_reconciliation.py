"""Build a small, offline reconciliation plan for a suffix packet."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .source_freeze import SOURCE_PATHS
from .source_readiness import DEFAULT_FREEZE, DEFAULT_PACKET, sha256

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "reports/act_time_formal_archive_20261024/SOURCE_CLOSURE_RECONCILIATION_001.json"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build(packet: Path = DEFAULT_PACKET, freeze: Path = DEFAULT_FREEZE) -> dict[str, Any]:
    packet, freeze = Path(packet).resolve(), Path(freeze).resolve()
    index = _read(packet / "SOURCE_INDEX.json")
    closure = _read(packet / "cold/SOURCE_CLOSURE.json")
    frozen = _read(freeze)
    expected = frozen.get("source_sha256", {})
    suffix = []
    for name in SOURCE_PATHS:
        row = index.get(name)
        state = "MISSING" if row is None else ("MATCH" if row.get("sha256") == expected.get(name) else "DRIFT")
        suffix.append({"path": name, "state": state, "packet": row, "freeze_sha256": expected.get(name)})
    closure_drift = []
    for name, row in closure.get("files", {}).items():
        path = packet / "cold" / name
        if not path.is_file() or path.stat().st_size != row.get("bytes") or sha256(path) != row.get("sha256"):
            closure_drift.append(name)
    return {
        "schema": "act-time-suffix.source-closure-reconciliation.v1",
        "status": "PLAN_ONLY",
        "cloud_admission": False,
        "provider_calls": 0,
        "old_binding_mutated": False,
        "packet": packet.relative_to(ROOT).as_posix() if packet.is_relative_to(ROOT) else str(packet),
        "packet_member_count": len(index),
        "packet_members": sorted(index),
        "suffix": suffix,
        "closure_member_count": len(closure.get("files", {})),
        "closure_member_drift": sorted(closure_drift),
        "rebuild_requirements": [
            "recompute every packet member byte count and SHA-256 after assembly",
            "include all 16 SOURCE_PATHS with hashes equal to the fresh SOURCE_FREEZE manifest",
            "revalidate every cold/SOURCE_CLOSURE.json member byte count and SHA-256",
            "preserve the original packet contract and evidence hashes",
            "write a new packet directory and binding; never mutate HOST_BINDING_DRAFT_003",
            "run cold imports and keep actual_native_calls/provider_calls at zero until fresh admission",
        ],
    }


def write(path: Path = DEFAULT_OUTPUT, packet: Path = DEFAULT_PACKET, freeze: Path = DEFAULT_FREEZE) -> dict[str, Any]:
    value = build(packet, freeze)
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return value


if __name__ == "__main__":
    print(json.dumps(write(), indent=2, sort_keys=True))
