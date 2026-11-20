"""Create one corrected flat-file version of the existing AB-A Kaggle input."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import traceback


ROOT = Path(__file__).resolve().parents[2]
STAGE = Path("D:/doastraforgpt_scratch/ab_a_kaggle_teacher_input_20261107_002")
REPORT = ROOT / "reports/ab_a/A02"
SLUG = "lotus30/doastra-ab-a-g05-teacher-input-20261107-001"
INTENT = REPORT / "KAGGLE_INPUT_VERSION_INTENT_002.json"
RESULT = REPORT / "KAGGLE_INPUT_VERSION_RESULT_002.json"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    if INTENT.exists() or RESULT.exists():
        raise FileExistsError("Preserve the existing version attempt")
    manifest_path = STAGE / "AB_A_INPUT_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    intent = {
        "schema": "ab-a-kaggle-input-version-intent-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_slug": SLUG,
        "stage": str(STAGE),
        "input_manifest_sha256": sha(manifest_path),
        "teacher_model_sha256": manifest["teacher_model_sha256"],
        "layout": manifest["layout"],
        "bytes": sum(row["bytes"] for row in manifest["files"]),
        "files": len(manifest["files"]),
        "private": True,
        "scientific_queries": 0,
        "optimizer_steps": 0,
        "automatic_replay": False,
    }
    INTENT.write_text(json.dumps(intent, indent=2), encoding="utf-8")
    try:
        private = ROOT / ".runtime/kaggle_adapter_20261024/private"
        os.environ["KAGGLE_API_TOKEN"] = (private / "access_token").read_text().strip()
        os.environ["KAGGLE_CONFIG_DIR"] = str(private)
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.config_values.update(
            token=os.environ["KAGGLE_API_TOKEN"],
            username="lotus30",
            auth_method="access_token",
        )
        response = api.dataset_create_version(
            str(STAGE),
            version_notes="AB-A flat teacher files v2, corrected provider directory omission",
            quiet=True,
            dir_mode="skip",
        )
        value = response.to_dict() if hasattr(response, "to_dict") else response
        result = {
            "schema": "ab-a-kaggle-input-version-result-v1",
            "observed_utc": datetime.now(timezone.utc).isoformat(),
            "status": "SUBMITTED_RESPONSE_REQUIRES_PROVIDER_READBACK",
            "intent": intent,
            "response": value,
            "automatic_replay": False,
        }
    except Exception as error:
        result = {
            "schema": "ab-a-kaggle-input-version-result-v1",
            "observed_utc": datetime.now(timezone.utc).isoformat(),
            "status": "VERSION_ERROR_UNKNOWN_NO_REPLAY",
            "intent": intent,
            "error_type": type(error).__name__,
            "error": str(error)[:500],
            "traceback": traceback.format_exc(),
            "automatic_replay": False,
        }
    RESULT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"].startswith("SUBMITTED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
