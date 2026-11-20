"""Publish an already completed A02 archive through the Secret-attached editor."""

import hashlib
import json
from pathlib import Path
import signal
import tarfile
from urllib.parse import urlsplit

from a02_cloud_native import digest, write_json
from act_drive_transport import DriveSession, load_secret


DRIVE = "https://www.googleapis.com/drive/v3/files"


def main(binding):
    spec = binding["spec"]
    archive = binding["archive"]
    work = Path("/kaggle/working")
    receipt_path = work / "AB_A_DRIVE_RECEIPT.json"
    if receipt_path.exists() or (work / "AB_A_ARCHIVE_INTENT.json").exists():
        raise FileExistsError("Reconcile the existing archive publication")
    def deadline(*_):
        raise TimeoutError("A02 publication exceeded its time limit")
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(600)
    stage = "mount"
    try:
        matches = list(Path("/kaggle/input").rglob(archive["name"]))
        if len(matches) != 1:
            raise ValueError("The exact completed A02 archive is not uniquely mounted")
        path = matches[0]
        if path.stat().st_size != archive["bytes"] or digest(path) != archive["sha256"]:
            raise ValueError("The mounted A02 archive has different bytes")
        members = {row["name"]: row for row in archive["files"]}
        if set(members) != {"native_trace.npz", "AB_A_NATIVE_RESULT.json"}:
            raise ValueError("Unexpected A02 archive members")
        with tarfile.open(path, "r:gz") as stream:
            if {m.name for m in stream.getmembers()} != set(members):
                raise ValueError("The mounted archive inventory differs")
            for member in stream.getmembers():
                if not member.isfile() or member.size != members[member.name]["bytes"]:
                    raise ValueError("Unexpected A02 archive member")
                body = stream.extractfile(member)
                digest_value = hashlib.file_digest(body, "sha256").hexdigest()
                body.close()
                if digest_value != members[member.name]["sha256"]:
                    raise ValueError("An A02 archive member differs")
            body = stream.extractfile("AB_A_NATIVE_RESULT.json").read()
        if hashlib.sha256(body).hexdigest() != binding["compact_result"]["sha256"]:
            raise ValueError("The compact result differs from the completed computation")
        stage = "drive_admission"
        drive = DriveSession(load_secret())
        with drive.request("GET", f"{DRIVE}/{spec['folder_id']}",
                           params={"fields": "id,trashed,capabilities(canAddChildren)"}) as response:
            folder = response.json()
        if folder["id"] != spec["folder_id"] or folder["trashed"] or not folder["capabilities"]["canAddChildren"]:
            raise ValueError("The A-line Drive destination is unavailable")
        with drive.request("GET", DRIVE, params={"fields": "files(id),nextPageToken", "q":
                f"'{spec['folder_id']}' in parents and trashed=false and "
                f"appProperties has {{ key='run_id' and value='{spec['run_id']}' }}"}) as response:
            existing = response.json()
        if existing.get("files") or existing.get("nextPageToken"):
            raise FileExistsError("Reconcile the existing Drive object for this run")
        with drive.request("GET", f"{DRIVE}/generateIds", params={"count": 1, "space": "drive"}) as response:
            file_id, = response.json()["ids"]
        receipt = {"schema": "cloud-direct-write-v1", "run_id": spec["run_id"], "folder_id": spec["folder_id"],
                   "archive": archive, "intended_file_id": file_id, "automatic_replay": False,
                   "compute": binding["compute"], "scientific_calls": 0}
        write_json(work / "AB_A_ARCHIVE_INTENT.json", receipt)
        stage = "upload"
        with drive.request(
            "POST", "https://www.googleapis.com/upload/drive/v3/files",
            params={"uploadType": "resumable", "fields": "id"},
            headers={"X-Upload-Content-Length": str(archive["bytes"]),
                     "X-Upload-Content-Type": "application/gzip"},
            json={"id": file_id, "name": archive["name"], "parents": [spec["folder_id"]],
                  "appProperties": {"doastra_line": "ab_a", "run_id": spec["run_id"], "sha256": archive["sha256"]}},
        ) as response:
            upload = response.headers["Location"]
        parsed = urlsplit(upload)
        if (parsed.scheme, parsed.netloc) != ("https", "www.googleapis.com"):
            raise ValueError("Unexpected Drive upload endpoint")
        drive.resume_upload(upload, path, archive["bytes"])
        stage = "readback"
        with drive.request("GET", f"{DRIVE}/{file_id}",
                           params={"fields": "id,name,size,parents,sha256Checksum,trashed"}) as response:
            stored = response.json()
        if (stored["id"], stored["name"], int(stored["size"]), stored["parents"], stored["sha256Checksum"],
                stored["trashed"]) != (file_id, archive["name"], archive["bytes"],
                [spec["folder_id"]], archive["sha256"], False):
            raise ValueError("Drive archive metadata differs")
        if drive.readback_sha(file_id) != (archive["bytes"], archive["sha256"]):
            raise ValueError("Drive archive full-byte readback failed")
        receipt.update(status="FULL_BYTE_SHA256_PASS",
                       uploaded={"file_id": file_id, "provider_readback": "FULL_BYTE_SHA256_PASS",
                                 **{key: archive[key] for key in ("name", "bytes", "sha256")}},
                       compact_results=[binding["compact_result"]])
        write_json(receipt_path, receipt)
        (work / "AB_A_NATIVE_RESULT.json").write_bytes(body)
        print("A02_ARCHIVE_PUBLICATION_PASS")
    except Exception as error:
        write_json(work / "AB_A_PUBLISH_FAILURE.json", {"run_id": spec["run_id"], "status": "A02_PUBLICATION_PENDING",
                   "stage": stage, "error_type": type(error).__name__, "automatic_replay": False})
        raise RuntimeError(f"A02 publication failed at {stage}: {type(error).__name__}") from None
    finally:
        signal.alarm(0)
