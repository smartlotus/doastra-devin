"""Exercise a Drive request, checkpoint, process exit, and explicit resume."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit

from qualification_process import publish, read, require, sha, spawn

FILES = "https://www.googleapis.com/drive/v3/files"
UPLOAD = "https://www.googleapis.com/upload/drive/v3/files"
FIELDS = "id,name,parents,description,trashed,shared"
TOTAL = 16
SAFE_BOUNDARY = 4
POLL_SECONDS = 2


def request_value(spec, command, **extra):
    return dict(run_id=spec["run_id"], trial=spec["trial"], command=command, **extra)


def mailbox(drive, spec, role, value=None):
    object_id = spec[role + "_id"]
    require(re.fullmatch(r"[A-Za-z0-9_-]{10,128}", object_id), "Invalid mailbox ID")
    options = dict(params={"fields": FIELDS})
    if value is not None:
        description = json.dumps(value, separators=(",", ":"), allow_nan=False)
        require(len(description) <= 2048, "Mailbox payload exceeds its bound")
        options["json"] = {"description": description}
    with drive.request("PATCH" if value is not None else "GET", f"{FILES}/{object_id}", **options) as response:
        metadata = response.json()
    require(metadata["id"] == object_id and metadata["name"] == spec["run_id"] + "_" + role
            and metadata["parents"] == [spec["folder_id"]] and metadata["trashed"] is False
            and metadata["shared"] is False, "Unexpected Drive mailbox identity or access")
    raw = metadata["description"]
    require(len(raw) <= 2048, "Mailbox response exceeds its bound")
    observed = json.loads(raw)
    require((observed["run_id"], observed["trial"]) == (spec["run_id"], spec["trial"]),
            "Mailbox belongs to a different run")
    if value is not None:
        require(observed == value, "Drive did not confirm the requested write")
    return observed


def wait_until(predicate, deadline):
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(min(POLL_SECONDS, max(0, deadline - time.monotonic())))
    raise TimeoutError("No matching command before the deadline")


def advance(value, first, last):
    for index in range(first, last):
        value = hashlib.sha256(f"{index}:{value}".encode()).hexdigest()
    return value


def execute(payload, directory):
    work = Path(payload["work"])
    stage = payload["stage"]
    spec = payload["spec"]
    first, state = 0, sha(work / "SPEC.json")
    if stage == "resume":
        checkpoint = work / "CHECKPOINT.json"
        require(sha(checkpoint) == payload["checkpoint_sha256"], "Resume checkpoint hash differs")
        saved = read(checkpoint)
        require(saved["spec_sha256"] == state and saved["committed"] == SAFE_BOUNDARY,
                "Resume checkpoint binding differs")
        first, state = saved["committed"], saved["state"]
    if stage == "start":
        state = advance(state, first, SAFE_BOUNDARY)
        publish(work / "SAFE_BOUNDARY.json", {"committed": SAFE_BOUNDARY})
        stop = work / "STOP.json"
        wait_until(stop.exists, payload["deadline"])
        require(read(stop) == request_value(spec, "STOP"), "Scoped STOP request differs")
        checkpoint = work / "CHECKPOINT.json"
        publish(checkpoint, dict(spec_sha256=sha(work / "SPEC.json"), committed=SAFE_BOUNDARY,
                                 state=state, request_sha256=sha(stop)))
        return dict(stage=stage, committed=SAFE_BOUNDARY, checkpoint_sha256=sha(checkpoint))
    require(stage in {"resume", "reference"}, "Unexpected fixture stage")
    return dict(stage=stage, first=first, committed=TOTAL, state=advance(state, first, TOTAL))


def rehearse(work, spec, drive, *, deadline):
    """Run in a fresh cloud working directory using the existing process gate."""
    publish(work / "SPEC.json", spec)
    require(mailbox(drive, spec, "request") == request_value(spec, "WAIT")
            and mailbox(drive, spec, "proof") == request_value(spec, "WAIT"),
            "The rehearsal already started or the initial mailbox state differs")
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith(("KAGGLE", "DOASTRA", "PYTHON")):
            del env[key]

    def child(stage, **extra):
        return spawn(python=sys.executable, environment=env, source_root=work,
                     entry_module="live_stop_rehearsal", source_sha256=sha(work / "live_stop_rehearsal.py"),
                     payload=dict(work=str(work), spec=spec, stage=stage, deadline=deadline, **extra),
                     directory=work / stage, cwd=work, deadline=deadline)

    reference = child("reference")
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(child, "start")

        def worker_at_boundary():
            if pending.done():
                pending.result()
                raise ValueError("Worker exited before STOP request")
            return (work / "SAFE_BOUNDARY.json").exists()

        wait_until(worker_at_boundary, deadline)
        mailbox(drive, spec, "proof", request_value(spec, "ARMED", committed=SAFE_BOUNDARY))
        stop = request_value(spec, "STOP")
        wait_until(lambda: mailbox(drive, spec, "request") == stop, deadline)
        publish(work / "STOP.json", stop)
        paused = pending.result(timeout=max(1, deadline - time.monotonic()))

    exit_record = read(work / "start/RETURN.json")
    checkpoint = work / "CHECKPOINT.json"
    digest = sha(checkpoint)
    require(exit_record["returncode"] == 0 and exit_record["forced_exit"] is False
            and paused["payload"] == dict(stage="start", committed=SAFE_BOUNDARY, checkpoint_sha256=digest)
            and read(checkpoint)["request_sha256"] == sha(work / "STOP.json"),
            "Pause acknowledgement lacks a committed checkpoint and clean process exit")
    ack = request_value(spec, "PAUSED", committed=SAFE_BOUNDARY, checkpoint_sha256=digest)
    publish(work / "PAUSE_ACK.json", mailbox(drive, spec, "proof", ack))
    resume = request_value(spec, "RESUME", checkpoint_sha256=digest)
    wait_until(lambda: mailbox(drive, spec, "request") == resume, deadline)
    publish(work / "RESUME_REQUEST.json", resume)
    resumed = child("resume", checkpoint_sha256=digest)
    require(resumed["payload"]["first"] == SAFE_BOUNDARY
            and resumed["payload"]["committed"] == reference["payload"]["committed"] == TOTAL
            and resumed["payload"]["state"] == reference["payload"]["state"],
            "Resumed fixture did not match the uninterrupted reference")
    def identity(result):
        value = result["identity"]
        return value["pid"], value["os_creation_identity"]

    require(len({identity(reference), identity(paused), identity(resumed)}) == 3,
            "The exact continuation requires distinct verified processes")
    result = dict(run_id=spec["run_id"], trial=spec["trial"], checkpoint_sha256=digest,
                  fixture_committed=TOTAL, resumed_first=SAFE_BOUNDARY, clean_exit=True,
                  exact_reference_match=True, real_native_qualified=False, model_loads=0,
                  policy_queries=0, optimizer_updates=0, automatic_replay=False)
    publish(work / "RESULT_SUMMARY.json", result)
    return result


def archive(work, spec, drive):
    from drive_export import make_archive

    members = [
        dict(name=file.relative_to(work).as_posix(), bytes=file.stat().st_size, sha256=sha(file))
        for file in sorted(work.rglob("*")) if file.is_file()
    ]
    publish(work / "MANIFEST.json", {"files": members})
    pending = work.parent / (spec["run_id"] + ".tar.gz")
    files = make_archive(work, pending)
    digest, size = sha(pending), pending.stat().st_size
    require(size <= 256 * 1024 and len(files) <= 48, "Rehearsal archive exceeded its bound")
    name = f'doastra_{spec["run_id"]}_{digest[:16]}.tar.gz'
    pending.rename(pending.with_name(name))
    archive_path = pending.with_name(name)
    file_id = spec["archive_id"]
    manifest = dict(name=name, bytes=size, sha256=digest, files=files)
    publish(work.parent / "LIVE_STOP_ARCHIVE_INTENT.json", dict(archive=manifest, file_id=file_id))
    metadata = dict(id=file_id, name=name, parents=[spec["folder_id"]],
                    mimeType="application/gzip", appProperties={"run_id": spec["run_id"], "sha256": digest})
    with drive.request("POST", UPLOAD, params={"uploadType": "resumable",
                      "fields": "id,name,size,parents,shared,trashed"},
                       json=metadata, headers={"X-Upload-Content-Type": "application/gzip",
                       "X-Upload-Content-Length": str(size)}) as response:
        location = response.headers["Location"]
    parsed = urlsplit(location)
    require((parsed.scheme, parsed.netloc) == ("https", "www.googleapis.com"),
            "Unexpected Drive resumable upload endpoint")
    actual = drive.resume_upload(location, archive_path, size)
    require(actual["id"] == file_id and actual["name"] == name and actual["size"] == str(size)
            and actual["parents"] == [spec["folder_id"]] and actual["shared"] is False
            and actual["trashed"] is False, "Uploaded archive identity differs")
    require(drive.readback_sha(file_id) == (size, digest), "Full stored-byte readback differs")
    return dict(archive=manifest, uploaded=dict(name=name, bytes=size, sha256=digest,
                file_id=file_id, provider_readback="FULL_BYTE_SHA256_PASS"))
