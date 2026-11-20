"""Read-only audit of candidate AB-A input identities.

The audit verifies small/local receipts and hashes where practical. It never
loads a model, imports the simulator, contacts a provider, or changes a run.
It is an A02 admission aid, not a qualification or launch command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_status(
    root: Path, raw_path: str | Path, expected: str | None = None, expected_bytes: int | None = None,
) -> dict[str, Any]:
    path = Path(raw_path)
    if not path.is_absolute():
        path = root / path
    row: dict[str, Any] = {"path": str(path), "expected_sha256": expected}
    if not path.exists():
        row["status"] = "MISSING"
        return row
    if not path.is_file():
        row["status"] = "EXISTS_NOT_FILE"
        return row
    row["bytes"] = path.stat().st_size
    if expected_bytes is not None and row["bytes"] != expected_bytes:
        row.update(status="SIZE_MISMATCH", expected_bytes=expected_bytes)
        return row
    actual = sha256_file(path)
    row["sha256"] = actual
    if expected is None:
        row["status"] = "HASH_RECORDED"
    else:
        row["status"] = "HASH_VERIFIED" if actual == expected else "HASH_MISMATCH"
    return row


def audit(root: Path, teacher_root: Path | None = None) -> dict[str, Any]:
    fte = root / "runs/fte_bridge_20261007"
    protocol_path = root / "reports/deployment_direction_20261003/G05_PROTOCOL.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    pointer = json.loads((fte / "HEAD_POINTER_FULL.json").read_text(encoding="utf-8"))
    source_identity = json.loads((fte / "RUNTIME_SOURCE_IDENTITY.json").read_text(encoding="utf-8"))
    feature_manifest = json.loads((fte / "FEATURES_MANIFEST.json").read_text(encoding="utf-8"))

    local_receipts = {
        "fte_checkpoint": file_status(root, pointer["checkpoint"], pointer["sha256"]),
        "fte_bridge_config": file_status(root, fte / "BRIDGE_CONFIG.json"),
        "fte_split": file_status(root, fte / "FTE_SPLIT.json"),
        "fte_runtime_source_identity": file_status(root, fte / "RUNTIME_SOURCE_IDENTITY.json"),
        "fte_features_manifest": file_status(root, fte / "FEATURES_MANIFEST.json"),
        "teacher_rollout_receipt": file_status(root, root / "runs/rbc_teacher_rollouts_20261006/TEACHER_ROLLOUT_RECEIPT.json"),
        "environment_protocol": file_status(root, protocol_path),
        "a_adapter_source": file_status(root, root / "research/skill_recovery/teacher_feature_bridge.py"),
    }

    source_rows = {
        rel: file_status(root, rel, expected)
        for rel, expected in source_identity.items()
    }
    feature_rows: dict[str, dict[str, Any]] = {}
    for episode in feature_manifest["episodes"].values():
        rel = fte / episode["file"]
        feature_rows[episode["file"]] = file_status(root, rel, episode["sha256"])

    original_teacher_root = Path(protocol["teacher"]["weights_path"])
    teacher_root = (teacher_root or original_teacher_root).resolve()
    if teacher_root.is_relative_to((root.parent / "doastra").resolve()):
        raise ValueError("The doastra checkout is outside the permitted read scope")
    teacher_files = {
        name: file_status(root, teacher_root / name, entry["sha256"], entry["bytes"])
        for name, entry in protocol["teacher"]["files"].items()
    }
    normalizer_files = {
        "preprocessor_state": teacher_files["policy_preprocessor_step_3_normalizer_processor.safetensors"],
        "postprocessor_state": teacher_files["policy_postprocessor_step_0_unnormalizer_processor.safetensors"],
    }

    teacher_bad = [name for name, row in teacher_files.items() if row["status"] != "HASH_VERIFIED"]
    if any(row["status"] == "MISSING" for row in teacher_files.values()):
        status = "BLOCKED_MISSING_BASE_TEACHER_INPUT"
    elif teacher_bad:
        status = "BLOCKED_BASE_TEACHER_HASH_OR_FILE_MISMATCH"
    else:
        status = "TEACHER_BUNDLE_BYTES_VERIFIED_ONLY"
    source_bad = [key for key, row in source_rows.items() if row["status"] not in {"HASH_VERIFIED"}]
    feature_bad = [key for key, row in feature_rows.items() if row["status"] not in {"HASH_VERIFIED"}]
    return {
        "schema": "ab-a02-input-audit-v2",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "candidate_namespace": "AB-A",
        "local_receipts": local_receipts,
        "fte_source_identity": {"status": "PASS" if not source_bad else "FAIL", "rows": source_rows},
        "fte_feature_cache": {"status": "PASS" if not feature_bad else "FAIL", "count": len(feature_rows), "rows": feature_rows},
        "external_teacher": {
            "root": str(teacher_root),
            "original_root": str(original_teacher_root),
            "expected_model_sha256": protocol["teacher"]["weights_sha256"],
            "status": "INCOMPLETE_OR_MISMATCHED" if teacher_bad else "HASH_VERIFIED",
            "unverified_files": teacher_bad,
            "files": teacher_files,
            "normalizers": normalizer_files,
        },
        "a02_conclusion": {
            "usable_for_cpu_interface_tests": True,
            "usable_for_closed_loop_qualification": False,
            "usable_for_A03_science": False,
            "reason": "File identity checks do not cover serving compatibility, complete-state restore, A01 admission, or the A02 runtime contract.",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, required=True)
    ap.add_argument("--teacher-root", type=Path, help="Read-only directory to verify against G05 pins")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.project_root.resolve()
    output = args.output.resolve()
    if not output.is_relative_to(root):
        ap.error("--output must resolve inside --project-root")
    result = audit(root, args.teacher_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(json.dumps({"status": result["status"], "output": str(args.output)}, ensure_ascii=False))
    return 0 if result["status"] == "TEACHER_BUNDLE_BYTES_VERIFIED_ONLY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
