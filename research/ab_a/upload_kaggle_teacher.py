"""One-shot private Kaggle dataset upload for the AB-A teacher input.

The script records an immutable intent before upload and never retries the
dataset creation call outside the SDK's single request path. A provider error
leaves the intent and error receipt for read-only reconciliation.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import argparse


ROOT = Path(__file__).resolve().parents[2]
STAGE = Path("D:/doastraforgpt_scratch/ab_a_kaggle_teacher_input_20261107_001")
REPORT = ROOT / "reports/ab_a/A02"
DATASET_SLUG = "lotus30/doastra-ab-a-g05-teacher-input-20261107-001"


def sha(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError("attempt must be positive")
    suffix = f"{args.attempt:03d}"
    intent_path = REPORT / f"KAGGLE_INPUT_UPLOAD_INTENT_{suffix}.json"
    result_path = REPORT / f"KAGGLE_INPUT_UPLOAD_RESULT_{suffix}.json"
    if intent_path.exists() or result_path.exists():
        raise FileExistsError("Preserve the existing Kaggle upload attempt")
    manifest_path = STAGE / "AB_A_INPUT_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    intent = {
        "schema": "ab-a-kaggle-input-upload-intent-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_slug": DATASET_SLUG,
        "stage": str(STAGE),
        "input_manifest_sha256": sha(manifest_path),
        "teacher_model_sha256": manifest["teacher_model_sha256"],
        "bytes": sum(row["bytes"] for row in manifest["files"]),
        "files": len(manifest["files"]),
        "private": True,
        "contains_credentials": False,
        "scientific_queries": 0,
        "optimizer_steps": 0,
        "automatic_replay": False,
    }
    intent_path.write_text(json.dumps(intent, indent=2), encoding="utf-8")
    try:
        private = ROOT / ".runtime/kaggle_adapter_20261024/private"
        os.environ["KAGGLE_API_TOKEN"] = (private / "access_token").read_text().strip()
        os.environ["KAGGLE_CONFIG_DIR"] = str(private)
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        # The project account helper performs an introspection call that is
        # currently being reset by the provider. Direct client use with the
        # already verified token avoids that extra request and preserves the
        # single dataset-create operation.
        api.config_values.update(
            token=os.environ["KAGGLE_API_TOKEN"],
            username="lotus30",
            auth_method="access_token",
        )
        response = api.dataset_create_new(str(STAGE), public=False, quiet=True, dir_mode="skip")
        value = response.to_dict() if hasattr(response, "to_dict") else response
        result = {
            "schema": "ab-a-kaggle-input-upload-result-v1",
            "observed_utc": datetime.now(timezone.utc).isoformat(),
            "status": "SUBMITTED_RESPONSE_REQUIRES_PROVIDER_READBACK",
            "intent": intent,
            "response": value,
            "automatic_replay": False,
        }
    except Exception as error:
        result = {
            "schema": "ab-a-kaggle-input-upload-result-v1",
            "observed_utc": datetime.now(timezone.utc).isoformat(),
            "status": "UPLOAD_ERROR_UNKNOWN_NO_REPLAY",
            "intent": intent,
            "error_type": type(error).__name__,
            "error": str(error)[:500],
            "traceback": traceback.format_exc(),
            "automatic_replay": False,
        }
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"].startswith("SUBMITTED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
