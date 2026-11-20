"""Write a completed Kaggle ACT output archive directly to Google Drive.

The Kaggle runtime is the producer.  The archive is created and uploaded in
the Kaggle working volume, and only a small, hash-bound receipt is left in the
kernel output.  The OAuth bundle is read from a Kaggle Secret or an injected
runtime environment variable and is never written to a receipt or archive.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
import time
from typing import Any, Iterable
from urllib.parse import urlsplit

import requests


DEFAULT_FOLDER_ID = "1g2_vDGj9KPeGo6V1KsfgJTvSNA8PIboq"
SECRET_NAME = "DOASTRA_GDRIVE_OAUTH_JSON"
TOKEN_URL = "https://oauth2.googleapis.com/token"
CHUNK = 8 * 1024 * 1024
MAX_UPLOAD_RECOVERIES = 3
EXCLUDED_NAMES = {"ACT_DRIVE_EXPORT.json", "ACT_DRIVE_EXPORT.json.part", ".collection.lock"}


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
        required = ("client_id", "client_secret", "refresh_token")
        if any(not self.oauth.get(key) for key in required):
            raise RuntimeError("Drive OAuth secret has no usable access token or refresh fields")
        if self.oauth.get("token_uri", TOKEN_URL) != TOKEN_URL:
            raise ValueError("Unexpected Google OAuth token endpoint")
        response = self.session.post(
            TOKEN_URL,
            data={
                "client_id": self.oauth["client_id"],
                "client_secret": self.oauth["client_secret"],
                "refresh_token": self.oauth["refresh_token"],
                "grant_type": "refresh_token",
            },
            timeout=30,
            allow_redirects=False,
        )
        if response.is_redirect:
            raise RuntimeError("Unexpected Google OAuth redirect")
        response.raise_for_status()
        payload = response.json()
        self.access_token = payload["access_token"]
        self.expiry = time.time() + float(payload.get("expires_in", 3600))

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        self._refresh_if_needed()
        headers = dict(kwargs.pop("headers", {}))
        headers["Authorization"] = f"Bearer {self.access_token}"
        response = self.session.request(method, url, headers=headers,
                                        timeout=(15, 60), allow_redirects=False, **kwargs)
        if response.is_redirect and response.status_code != 308:
            raise RuntimeError("Unexpected Google Drive redirect")
        try:
            response.raise_for_status()
        except requests.HTTPError:
            response.close()
            raise
        return response

    def resume_upload(self, location: str, path: Path, size: int) -> dict[str, Any]:
        offset = 0
        recoveries = 0
        query_progress = False
        with path.open("rb") as stream:
            while offset < size or query_progress:
                if query_progress:
                    headers = {"Content-Length": "0", "Content-Range": f"bytes */{size}"}
                    data = b""
                else:
                    stream.seek(offset)
                    data = stream.read(min(CHUNK, size - offset))
                    if not data:
                        raise RuntimeError("ACT archive changed during upload")
                    headers = {
                        "Content-Length": str(len(data)),
                        "Content-Range": f"bytes {offset}-{offset + len(data) - 1}/{size}",
                        "Content-Type": "application/gzip",
                    }
                try:
                    response = self.request("PUT", location, headers=headers, data=data)
                except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as error:
                    status = error.response.status_code if error.response is not None else None
                    if status is not None and status not in (429, 500, 502, 503, 504):
                        raise
                    if recoveries == MAX_UPLOAD_RECOVERIES:
                        raise
                    recoveries += 1
                    time.sleep(2 ** (recoveries - 1))
                    query_progress = True
                    continue
                with response:
                    if response.status_code in (200, 201):
                        return response.json()
                    if response.status_code != 308:
                        raise RuntimeError("Unexpected Drive resumable upload response")
                    received = response.headers.get("Range", "")
                    match = re.fullmatch(r"bytes=0-(\d+)", received)
                    if received and match is None:
                        raise RuntimeError("Invalid Drive upload acknowledgement")
                    confirmed = int(match[1]) + 1 if match else 0
                upper = size if query_progress else offset + len(data)
                if not offset <= confirmed <= upper or confirmed == size:
                    raise RuntimeError("Inconsistent Drive upload acknowledgement")
                if confirmed == offset and not query_progress:
                    if recoveries == MAX_UPLOAD_RECOVERIES:
                        raise RuntimeError("Drive upload stopped advancing")
                    recoveries += 1
                    time.sleep(2 ** (recoveries - 1))
                offset = confirmed
                query_progress = False
        raise RuntimeError("Drive upload completed without file metadata")

    def upload(self, path: Path, remote_name: str, folder_id: str, digest: str) -> dict[str, Any]:
        size = path.stat().st_size
        response = self.request(
            "POST",
            "https://www.googleapis.com/upload/drive/v3/files",
            params={"uploadType": "resumable", "fields": "id,name,size,parents,appProperties,sha256Checksum"},
            headers={
                "X-Upload-Content-Length": str(size),
                "X-Upload-Content-Type": "application/gzip",
                "Content-Type": "application/json; charset=UTF-8",
            },
            json={
                "name": remote_name,
                "parents": [folder_id],
                "appProperties": {"doastra_line": "act", "sha256": digest},
            },
        )
        location = response.headers.get("Location")
        response.close()
        if not location or urlsplit(location).netloc != "www.googleapis.com" or urlsplit(location).scheme != "https":
            raise RuntimeError("Unexpected Google Drive upload endpoint")
        metadata = self.resume_upload(location, path, size)
        if (not metadata.get("id") or metadata.get("name") != remote_name
                or metadata.get("parents") != [folder_id] or metadata.get("size") != str(size)
                or metadata.get("sha256Checksum", digest) != digest):
            raise RuntimeError("Drive upload metadata differs from the intended object")
        return metadata

    def readback_sha(self, file_id: str) -> tuple[int, str]:
        response = self.request(
            "GET",
            f"https://www.googleapis.com/drive/v3/files/{file_id}",
            params={"alt": "media"},
            stream=True,
        )
        digest = hashlib.sha256()
        size = 0
        for chunk in response.iter_content(CHUNK):
            if chunk:
                size += len(chunk)
                digest.update(chunk)
        response.close()
        return size, digest.hexdigest()


def archive_members(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.name in EXCLUDED_NAMES or any(".private" in part for part in path.relative_to(root).parts):
            continue
        if path.is_symlink():
            raise ValueError("ACT archive cannot contain symbolic links")
        if path.is_file():
            yield path


def make_archive(root: Path, archive: Path) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    with tarfile.open(archive, "w:gz") as stream:
        for path in archive_members(root):
            relative = path.relative_to(root).as_posix()
            stream.add(path, arcname=relative, recursive=False)
            manifest.append({"name": relative, "bytes": path.stat().st_size, "sha256": sha(path)})
    return manifest


def check_destination(folder_id: str) -> None:
    """Verify cloud credentials and the exact writable folder before scientific work."""
    drive = DriveSession(load_secret())
    with drive.request("GET", f"https://www.googleapis.com/drive/v3/files/{folder_id}",
                       params={"fields": "id,mimeType,trashed,capabilities(canAddChildren)"}) as response:
        folder = response.json()
    if (folder.get("id") != folder_id or folder.get("mimeType") != "application/vnd.google-apps.folder"
            or folder.get("trashed") or folder.get("capabilities", {}).get("canAddChildren") is not True):
        raise RuntimeError("The ACT Drive destination is not a writable folder")


def export_directory(root: Path, revision: int, receipt: Path, *, folder_id: str | None = None) -> dict[str, Any]:
    root = root.resolve()
    receipt = receipt.resolve()
    folder_id = folder_id or os.environ.get("DOASTRA_GDRIVE_FOLDER_ID", DEFAULT_FOLDER_ID)
    result: dict[str, Any] = {
        "schema": "act-kaggle-drive-export-v1",
        "status": "NOT_STARTED",
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "revision": revision,
        "folder_id": folder_id,
        "provider_mutations": 0,
        "automatic_replay": False,
    }
    archive: Path | None = None
    stage = "archive"
    try:
        if not root.is_dir():
            raise FileNotFoundError(root)
        with tempfile.NamedTemporaryFile(prefix=f"act{revision:03}-", suffix=".tar.gz", dir=root.parent, delete=False) as handle:
            archive = Path(handle.name)
        manifest = make_archive(root, archive)
        digest = sha(archive)
        stage = "kaggle_secret"
        drive = DriveSession(load_secret())
        stage = "oauth_refresh"
        drive._refresh_if_needed()
        remote_name = f"doastra_act_{revision:03}_{digest[:16]}.tar.gz"
        stage = "drive_upload"
        metadata = drive.upload(archive, remote_name, folder_id, digest)
        result["provider_mutations"] = 1
        result["uploaded_file_id"] = metadata["id"]
        stage = "drive_readback"
        remote_bytes, remote_digest = drive.readback_sha(metadata["id"])
        if remote_bytes != archive.stat().st_size or remote_digest != digest:
            raise RuntimeError("Drive byte readback does not match the Kaggle archive")
        result.update(
            status="DRIVE_EXPORT_FULL_BYTE_SHA_COMMITTED",
            provider_mutations=1,
            archive={"name": remote_name, "bytes": archive.stat().st_size, "sha256": digest, "files": manifest},
            uploaded={
                "file_id": metadata["id"],
                "name": remote_name,
                "bytes": remote_bytes,
                "sha256": remote_digest,
                "provider_readback": "FULL_BYTE_SHA256_PASS",
            },
        )
    except Exception as error:
        response = getattr(error, "response", None)
        result.update(status="DRIVE_EXPORT_NOT_CONFIRMED", failed_stage=stage, error_type=type(error).__name__,
                      http_status=response.status_code if response is not None else None)
    finally:
        if archive is not None:
            archive.unlink(missing_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    temporary = receipt.with_name(receipt.name + ".part")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, receipt)
    return result


def main() -> int:
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", type=int, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    result = export_directory(args.root, args.revision, args.receipt)
    print(result["status"])
    return 0 if result["status"] == "DRIVE_EXPORT_FULL_BYTE_SHA_COMMITTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
