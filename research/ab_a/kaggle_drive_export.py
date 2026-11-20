"""Upload Kaggle working artifacts directly to the AB-A Drive folder.

The Kaggle runtime is the producer for this path.  It reads an OAuth bundle
from a Kaggle Secret, uploads files from ``/kaggle/working`` with a resumable
Drive request, and writes only a small receipt locally.  The secret is never
included in the receipt or an uploaded artifact.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import requests


FOLDER_ID = os.environ.get("DOASTRA_GDRIVE_FOLDER_ID", "1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am")
SECRET_NAME = "DOASTRA_GDRIVE_OAUTH_JSON"
CHUNK = 8 * 1024 * 1024


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_secret() -> dict[str, Any]:
    raw = os.environ.get(SECRET_NAME)
    if raw is None:
        from kaggle_secrets import UserSecretsClient

        raw = UserSecretsClient().get_secret(SECRET_NAME)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("Drive OAuth secret must be a JSON object")
    return value


class DriveSession:
    def __init__(self, oauth: dict[str, Any]):
        self.oauth = oauth
        self.session = requests.Session()
        self.access_token = str(oauth.get("access_token", ""))
        self.expiry = float(oauth.get("expiry_epoch", 0))

    def _refresh_if_needed(self) -> None:
        if self.access_token and self.expiry > time.time() + 120:
            return
        required = ("client_id", "client_secret", "refresh_token", "token_uri")
        if any(not self.oauth.get(key) for key in required):
            raise RuntimeError("Drive OAuth secret has no usable access token or refresh fields")
        response = self.session.post(
            self.oauth["token_uri"],
            data={
                "client_id": self.oauth["client_id"],
                "client_secret": self.oauth["client_secret"],
                "refresh_token": self.oauth["refresh_token"],
                "grant_type": "refresh_token",
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        self.access_token = payload["access_token"]
        self.expiry = time.time() + float(payload.get("expires_in", 3600))

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        self._refresh_if_needed()
        headers = dict(kwargs.pop("headers", {}))
        headers["Authorization"] = f"Bearer {self.access_token}"
        response = self.session.request(method, url, headers=headers, **kwargs)
        response.raise_for_status()
        return response

    def upload(self, path: Path, remote_name: str) -> dict[str, Any]:
        size = path.stat().st_size
        digest = sha(path)
        response = self.request(
            "POST",
            "https://www.googleapis.com/upload/drive/v3/files",
            params={"uploadType": "resumable", "fields": "id,name,size,parents,appProperties"},
            headers={
                "X-Upload-Content-Length": str(size),
                "X-Upload-Content-Type": "application/octet-stream",
                "Content-Type": "application/json; charset=UTF-8",
            },
            json={
                "name": remote_name,
                "parents": [FOLDER_ID],
                "appProperties": {"doastra_line": "ab_a", "sha256": digest},
            },
        )
        location = response.headers.get("Location")
        response.close()
        if not location:
            raise RuntimeError("Drive resumable upload location missing")
        offset = 0
        metadata: dict[str, Any] = {}
        with path.open("rb") as stream:
            while offset < size:
                chunk = stream.read(CHUNK)
                end = offset + len(chunk) - 1
                response = self.request(
                    "PUT",
                    location,
                    headers={
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end}/{size}",
                        "Content-Type": "application/octet-stream",
                    },
                    data=chunk,
                )
                offset = end + 1
                if response.status_code in (200, 201):
                    metadata = response.json()
                response.close()
        if not metadata.get("id"):
            raise RuntimeError("Drive upload completed without file metadata")
        return {
            "file_id": metadata["id"],
            "name": remote_name,
            "bytes": size,
            "sha256": digest,
            "provider_readback": "METADATA_SHA256_COMMITTED",
        }

    def download(self, file_id: str, destination: Path, expected_bytes: int, expected_sha256: str) -> dict[str, Any]:
        response = self.request(
            "GET",
            f"https://www.googleapis.com/drive/v3/files/{file_id}",
            params={"alt": "media"},
            stream=True,
        )
        digest = hashlib.sha256()
        count = 0
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as stream:
            for chunk in response.iter_content(chunk_size=CHUNK):
                if not chunk:
                    continue
                stream.write(chunk)
                digest.update(chunk)
                count += len(chunk)
        response.close()
        actual = digest.hexdigest()
        if count != expected_bytes or actual != expected_sha256:
            destination.unlink(missing_ok=True)
            raise RuntimeError("Drive download SHA-256 or size mismatch")
        return {
            "file_id": file_id,
            "destination": str(destination),
            "bytes": count,
            "sha256": actual,
            "provider_readback": "FULL_BYTE_SHA256_PASS",
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    result: dict[str, Any] = {
        "schema": "ab-a-kaggle-drive-export-v1",
        "status": "NOT_STARTED",
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "folder_id": FOLDER_ID,
        "provider_mutations": 0,
        "files": [],
    }
    try:
        drive = DriveSession(load_secret())
        for path in args.files:
            path = path.resolve(strict=True)
            uploaded = drive.upload(path, f"ab_a_kaggle_{path.name}")
            result["files"].append(uploaded)
        result.update(status="DRIVE_EXPORT_FULL_FILE_SHA_COMMITTED", provider_mutations=len(args.files))
    except Exception as error:
        result.update(status="DRIVE_EXPORT_NOT_CONFIRMED", error_type=type(error).__name__, error=str(error)[:300])
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if result["status"] == "DRIVE_EXPORT_FULL_FILE_SHA_COMMITTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
