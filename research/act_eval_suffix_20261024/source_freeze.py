"""Offline source reconciliation for the ACT-TIME suffix.

This module only hashes the local suffix consumer closure.  It never reads
credentials, contacts a provider, allocates a resource, or admits a cloud
run.  The resulting manifest is a prospective input to a later fresh binding.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OLD_BINDING = ROOT / "reports/act_time_formal_archive_20261024/HOST_BINDING_DRAFT_003.json"
ARTIFACT = ROOT / "reports/act_time_formal_archive_20261024/SOURCE_FREEZE_002.json"

# This is the exact ACT-TIME suffix consumer closure used by the historical
# draft binding.  Tests and this offline verifier are deliberately outside the
# cloud consumer closure.
SOURCE_PATHS = (
    "research/act_eval_suffix_20261024/bootstrap.py",
    "research/act_eval_suffix_20261024/closeout.py",
    "research/act_eval_suffix_20261024/cloud_job.py",
    "research/act_eval_suffix_20261024/continuation.py",
    "research/act_eval_suffix_20261024/deployment.py",
    "research/act_eval_suffix_20261024/evaluate.py",
    "research/act_eval_suffix_20261024/failure_closeout.py",
    "research/act_eval_suffix_20261024/group_probe.py",
    "research/act_eval_suffix_20261024/host.py",
    "research/act_eval_suffix_20261024/host_io.py",
    "research/act_eval_suffix_20261024/job_launcher.py",
    "research/act_eval_suffix_20261024/launch.py",
    "research/act_eval_suffix_20261024/outer_launcher.py",
    "research/act_eval_suffix_20261024/run_worker.py",
    "research/act_eval_suffix_20261024/small_bundle.py",
    "research/act_eval_suffix_20261024/worker.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def current_hashes(root: Path = ROOT) -> dict[str, str]:
    root = Path(root).resolve()
    result: dict[str, str] = {}
    for relative in SOURCE_PATHS:
        path = root / relative
        path.relative_to(root)
        if not path.is_file():
            raise FileNotFoundError(relative)
        result[relative] = sha256(path)
    return result


def reconcile(root: Path = ROOT, old_binding: Path = OLD_BINDING) -> dict[str, Any]:
    root = Path(root).resolve()
    old_binding = Path(old_binding).resolve()
    old = json.loads(old_binding.read_text(encoding="utf-8"))
    current = current_hashes(root)
    old_hashes = {path: old.get("source_sha256", {}).get(path) for path in SOURCE_PATHS}
    drift = {
        path: {"old": old_hashes[path], "current": current[path]}
        for path in SOURCE_PATHS
        if old_hashes[path] != current[path]
    }
    try:
        old_binding_label = old_binding.relative_to(root).as_posix()
    except ValueError:
        old_binding_label = old_binding.as_posix()
    payload: dict[str, Any] = {
        "schema": "act-time-suffix.source-freeze.v2",
        "status": "PROSPECTIVE_SOURCE_RECONCILIATION_ONLY",
        "cloud_admission": False,
        "provider_calls": 0,
        "old_binding": old_binding_label,
        "old_binding_immutable": True,
        "source_paths": list(SOURCE_PATHS),
        "source_sha256": current,
        "old_source_sha256": old_hashes,
        "drift": drift,
        "source_closure_sha256": _canonical_digest(current),
        "next_step": "Create a fresh binding after external resource and namespace reconciliation; do not reuse HOST_BINDING_DRAFT_003.",
    }
    payload["manifest_sha256"] = _canonical_digest(payload)
    return payload


def verify(manifest: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    if manifest.get("schema") != "act-time-suffix.source-freeze.v2":
        raise ValueError("Unexpected source-freeze schema")
    if manifest.get("status") != "PROSPECTIVE_SOURCE_RECONCILIATION_ONLY":
        raise ValueError("Source freeze is not prospective-only")
    if manifest.get("cloud_admission") is not False or manifest.get("provider_calls") != 0:
        raise ValueError("Source reconciliation cannot admit cloud work")
    expected = current_hashes(root)
    if manifest.get("source_paths") != list(SOURCE_PATHS):
        raise ValueError("Suffix source closure differs")
    if manifest.get("source_sha256") != expected:
        raise ValueError("Current suffix source hash drift")
    if manifest.get("old_binding_immutable") is not True:
        raise ValueError("Historical binding must remain immutable")
    return {"status": "CURRENT_SOURCE_VERIFIED", "files": len(expected), "cloud_admission": False}


def write(path: Path = ARTIFACT, root: Path = ROOT) -> dict[str, Any]:
    path = Path(path).resolve()
    result = reconcile(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(write(), indent=2, sort_keys=True))
