"""Archive AB-A inputs/evidence to the existing Google Drive account.

The rclone access token is read only from the user's existing rclone config;
it is never written to receipts or archives.  Uploads use the project's pinned
Drive transport and a resumable upload followed by a full provider byte
readback.  Only manifests and receipts belong in Git.
"""

from __future__ import annotations

import argparse
import configparser
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile
import time
import traceback
import uuid


ROOT = Path(__file__).resolve().parents[2]
RCLONE_CONFIG = Path(r"C:/Users/28389/AppData/Roaming/rclone/rclone.conf")
PRIVATE = ROOT / ".runtime/drive_transport_20261021/private"
DRIVE_SOURCE = ROOT / "webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport_models_v2.py"
TLS_SOURCE = ROOT / "scripts/colab_maintenance_20261021/storage/windows_tls_route_v1.py"
DRIVE_SOURCE_SHA = "442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1"
PROCESS_STAGE = Path("D:/doastraforgpt_scratch/ab_a_drive_process_20261108.tar")
TEACHER_ROOT = Path("D:/doastraforgpt_scratch/ab_a_g05_teacher_db77f724")
TEACHER_STAGE = Path("D:/doastraforgpt_scratch/ab_a_drive_teacher_20261108.tar")
NATIVE_INPUTS = ROOT / "reports/ab_a/A02/LOCAL_PUSHT_INPUTS.json"
NATIVE_STAGE = Path("D:/doastraforgpt_scratch/ab_a_drive_native_20261108.tar")
REPORT = ROOT / "reports/ab_a/A02"
FOLDER_NAME = "doastra-ab-a-20261108"
LINE = "ab_a"
CHUNK = 8 * 1024 * 1024


def sha(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(path: Path) -> dict[str, object]:
    return {"bytes": path.stat().st_size, "sha256": sha(path)}


def load_drive_transport():
    if sha(DRIVE_SOURCE) != DRIVE_SOURCE_SHA:
        raise ValueError("Pinned Drive transport source changed")
    spec = importlib.util.spec_from_file_location("drive_transport_models_v2", DRIVE_SOURCE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    tls_spec = importlib.util.spec_from_file_location("windows_tls_route", TLS_SOURCE)
    tls = importlib.util.module_from_spec(tls_spec)
    assert tls_spec.loader is not None
    tls_spec.loader.exec_module(tls)
    return module, tls


class RcloneAuth:
    def __init__(self, config: Path):
        parser = configparser.ConfigParser()
        parser.read(config)
        token = json.loads(parser["gdrive"]["token"])
        self._access_token = token["access_token"]
        self._expiry = token.get("expiry")

    def bearer(self, force: bool = False):
        if force:
            raise RuntimeError("No implicit OAuth refresh during an archive upload")
        return self._access_token, None


def sha_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def process_files() -> list[tuple[Path, str]]:
    paths: list[tuple[Path, str]] = []
    fixed = [ROOT / ".ops/PROJECT.md", ROOT / ".ops/config.json"]
    for path in fixed:
        if path.is_file():
            paths.append((path, path.relative_to(ROOT).as_posix()))
    for base in (ROOT / "research/ab_a", ROOT / "tests/ab_a"):
        for path in sorted(base.rglob("*")):
            if path.is_file() and ".private" not in path.parts:
                paths.append((path, path.relative_to(ROOT).as_posix()))
    for path in sorted((ROOT / "reports/ab_a").rglob("*")):
        if path.is_file() and ".private" not in path.parts and "kaggle_output_001" not in path.parts:
            paths.append((path, path.relative_to(ROOT).as_posix()))
    for path in sorted((ROOT / "reports/ab_shared/novelty").glob("*.json")):
        paths.append((path, path.relative_to(ROOT).as_posix()))
    for path in sorted((ROOT / "reports/ab_shared/novelty").glob("*.md")):
        paths.append((path, path.relative_to(ROOT).as_posix()))
    return sorted({arc: (path, arc) for path, arc in paths}.values(), key=lambda row: row[1])


def build_archive(kind: str) -> tuple[Path, dict[str, object]]:
    if kind == "teacher":
        source_files = [(path, f"teacher/{path.name}") for path in sorted(TEACHER_ROOT.iterdir()) if path.is_file()]
        archive = TEACHER_STAGE
    elif kind == "native":
        manifest = json.loads(NATIVE_INPUTS.read_text(encoding="utf-8"))
        source_files = [
            (ROOT / row["local_path"], f"native/{row['path']}")
            for row in manifest["files"]
        ]
        archive = NATIVE_STAGE
    else:
        source_files = process_files()
        archive = PROCESS_STAGE
    if archive.exists():
        # A previous upload may have been interrupted after staging. Reuse the
        # immutable staged tar after reading its embedded manifest instead of
        # rebuilding the large teacher archive locally.
        with tarfile.open(archive, "r") as tar:
            member = tar.getmember("MANIFEST.json")
            stream = tar.extractfile(member)
            if stream is None:
                raise ValueError("staged archive manifest is unreadable")
            manifest = json.loads(stream.read().decode("utf-8"))
        if manifest.get("kind") != kind or manifest.get("schema") != "ab-a-drive-archive-manifest-v1":
            raise ValueError("staged archive manifest does not match requested kind")
        result = dict(manifest, archive=digest(archive), manifest_sha256=sha_json(manifest), reused_stage=True)
        return archive, result
    manifest = {
        "schema": "ab-a-drive-archive-manifest-v1",
        "kind": kind,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": [
            {"archive_name": arc, "bytes": path.stat().st_size, "sha256": sha(path)}
            for path, arc in source_files
        ],
    }
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w") as tar:
        manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False).encode()
        info = tarfile.TarInfo("MANIFEST.json")
        info.size = len(manifest_bytes)
        import io
        tar.addfile(info, io.BytesIO(manifest_bytes))
        for path, arc in source_files:
            tar.add(path, arcname=arc, recursive=False)
    result = dict(manifest, archive=digest(archive), manifest_sha256=sha_json(manifest))
    return archive, result


def find_or_create_folder(api) -> tuple[str, bool]:
    escaped = FOLDER_NAME.replace("\\", "\\\\").replace("'", "\\'")
    response = api.request(
        "GET",
        "https://www.googleapis.com/drive/v3/files",
        params={
            "q": f"'root' in parents and name = '{escaped}' and trashed = false",
            "fields": "files(id,name,mimeType,appProperties,parents)",
            "pageSize": 100,
            "spaces": "drive",
        },
    )
    try:
        rows = response.json().get("files", [])
    finally:
        response.close()
    matching = [row for row in rows if row.get("appProperties", {}).get("doastra_line") == LINE]
    if len(matching) > 1:
        raise RuntimeError("Drive archive folder is duplicated")
    if matching:
        return matching[0]["id"], False
    file_id = api.new_id()
    response = api.request(
        "POST",
        "https://www.googleapis.com/drive/v3/files",
        expected=(200, 201),
        params={"fields": "id,name,mimeType,appProperties,parents"},
        json={
            "id": file_id,
            "name": FOLDER_NAME,
            "mimeType": "application/vnd.google-apps.folder",
            "parents": ["root"],
            "appProperties": {"doastra_line": LINE},
        },
    )
    response.close()
    meta = api.metadata(file_id)
    if meta.get("appProperties", {}).get("doastra_line") != LINE:
        raise RuntimeError("Drive archive folder readback mismatch")
    return file_id, True


def upload(api, source: Path, parent: str, name: str) -> dict[str, object]:
    info = digest(source)
    file_id = api.new_id()
    response = api.request(
        "POST",
        "https://www.googleapis.com/upload/drive/v3/files",
        expected=(200, 201),
        params={"uploadType": "resumable", "fields": "id,name,size,parents,appProperties"},
        headers={"X-Upload-Content-Length": str(info["bytes"]), "X-Upload-Content-Type": "application/x-tar"},
        json={"id": file_id, "name": name, "parents": [parent], "appProperties": {"doastra_line": LINE, "sha256": info["sha256"]}},
    )
    location = response.headers.get("Location")
    response.close()
    if not location:
        raise RuntimeError("Drive resumable upload location missing")
    offset = 0
    with source.open("rb") as stream:
        while offset < info["bytes"]:
            chunk = stream.read(CHUNK)
            if not chunk:
                raise RuntimeError("Archive ended before declared size")
            end = offset + len(chunk) - 1
            response = api.request(
                "PUT",
                location,
                expected=(200, 201, 308),
                headers={"Content-Length": str(len(chunk)), "Content-Range": f"bytes {offset}-{end}/{info['bytes']}"},
                data=chunk,
            )
            if response.status_code in (200, 201):
                offset = info["bytes"]
            else:
                confirmed = response.headers.get("Range", "")
                offset = int(confirmed.rsplit("-", 1)[1]) + 1 if confirmed else 0
                if offset <= end and offset == 0:
                    raise RuntimeError("Drive upload made no progress")
            response.close()
    meta = api.metadata(file_id)
    if int(meta.get("size", -1)) != info["bytes"]:
        raise RuntimeError("Drive metadata size mismatch")
    count = api.verify_bytes(file_id, info["sha256"], info["bytes"])
    if count != info["bytes"]:
        raise RuntimeError("Drive full readback length mismatch")
    return dict(file_id=file_id, name=name, parent_id=parent, **info, provider_readback="FULL_BYTE_SHA256_PASS", metadata=meta)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("process", "teacher", "native"), required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError("Preserve existing Drive archive receipt")
    archive = None
    result: dict[str, object] = {"schema": "ab-a-drive-archive-upload-v1", "kind": args.kind, "observed_utc": datetime.now(timezone.utc).isoformat(), "provider_mutations": 0, "automatic_replay": False}
    try:
        archive, manifest = build_archive(args.kind)
        result["manifest"] = manifest
        tr, tls = load_drive_transport()
        session = tls.make_session(route_mode="AUTO_EXISTING", read_seconds=30)
        api = tr.DriveAPI(RcloneAuth(RCLONE_CONFIG), session=session)
        parent, created = find_or_create_folder(api)
        result["folder_id"] = parent
        result["folder_created"] = created
        uploaded = upload(api, archive, parent, f"ab_a_{args.kind}_20261108_{manifest['archive']['sha256'][:12]}.tar")
        result.update(status="DRIVE_ARCHIVE_FULL_SHA_COMMITTED", provider_mutations=1, uploaded=uploaded)
        session.close()
        archive.unlink()
    except Exception as error:
        result.update(status="DRIVE_ARCHIVE_NOT_CONFIRMED", error_type=type(error).__name__, error=str(error)[:500], traceback=traceback.format_exc())
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "traceback"}, ensure_ascii=False))
    return 0 if result["status"] == "DRIVE_ARCHIVE_FULL_SHA_COMMITTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
