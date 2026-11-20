"""Publish the completed A02 run with an isolated private GitHub cloud runner."""

import argparse
import configparser
from contextlib import contextmanager
import ctypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import operate_a02_cloud as editor
import operate_a02_native_runtime as runtime
from operate_a02_publisher import binding
from a02_cloud_native import write_json


REPO = "smartlotus/doastraforgpt"
WORKFLOW = ".github/workflows/ab_a_cloud_transfer.yml"
WORKER = "research/ab_a/a02_ci_transfer.py"
FOLDER = runtime.ROOT / runtime.CASES[runtime.CURRENT_COMPUTE][0] / "ci_publisher"


def command(*args, data=None, timeout=60):
    result = subprocess.run(args, cwd=runtime.TASK, input=data, capture_output=True,
                            text=True, encoding="utf8", timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{args[0]} {args[1]} failed, exit {result.returncode}")
    return result.stdout.strip()


@contextmanager
def writer(folder=FOLDER):
    import msvcrt
    folder.mkdir(exist_ok=True)
    with (folder / ".writer.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise RuntimeError("Another A02 archive writer is active") from None
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def protect(raw):
    """Keep the resumable session in the current Windows user's DPAPI store."""
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_byte))]

    buffer = ctypes.create_string_buffer(raw)
    source = Blob(len(raw), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_byte)))
    target = Blob()
    crypt = ctypes.windll.crypt32.CryptProtectData
    crypt.argtypes = [ctypes.POINTER(Blob), wintypes.LPCWSTR, ctypes.c_void_p,
                      ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    crypt.restype = wintypes.BOOL
    if not crypt(ctypes.byref(source), "A02 resumable archive session", None, None, None, 1,
                 ctypes.byref(target)):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(target.data, target.length)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(target.data, ctypes.c_void_p))


def drive_session():
    from research.act_cloud_first.drive_export import DriveSession

    if editor.digest(runtime.PROJECT / "research/act_cloud_first/drive_export.py") != editor.TRANSPORT_SHA:
        raise ValueError("The verified Drive transport changed")
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(Path(os.environ["APPDATA"]) / "rclone/rclone.conf", encoding="utf8")
    remote = cfg["gdrive"]
    if remote["type"] != "drive" or remote["scope"] != "drive.file":
        raise ValueError("The existing Drive remote identity differs")
    token = json.loads(remote["token"])
    expiry = datetime.fromisoformat(token["expiry"]).timestamp()
    drive = DriveSession(dict(client_id=remote["client_id"], client_secret=remote["client_secret"],
                              refresh_token=token["refresh_token"], expiry_epoch=expiry,
                              access_token=token["access_token"] if expiry > time.time() + 1500 else ""))
    proxy = os.environ.get("AB_A_DRIVE_PROXY", "http://127.0.0.1:1095")
    drive.session.trust_env = False
    drive.session.proxies.update(http=proxy, https=proxy)
    return drive


def allowed(folder=FOLDER):
    for path in (runtime.PROJECT / "STOP", editor.REPORT / "STOP", folder.parent / "STOP", folder / "STOP"):
        if path.exists():
            raise RuntimeError("STOP applies to A02 archival publication")
    if (folder.parent / "publisher/SAVE_ATTEMPT.json").exists():
        raise RuntimeError("An editor publisher already owns this archive")


def dispatch(source_commit, *, folder=FOLDER, bound=None):
    allowed(folder)
    bound = binding() if bound is None else bound
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("An exact reviewed cloud workflow commit is required")
    if command("gh", "repo", "view", REPO, "--json", "isPrivate", "--jq", ".isPrivate") != "true":
        raise ValueError("The archive runner requires the existing private repository")
    for path in (WORKER, WORKFLOW):
        command("git", "cat-file", "-e", f"{source_commit}:{path}")
    worker_oid = command("git", "rev-parse", f"{source_commit}:{WORKER}")
    if worker_oid != command("git", "hash-object", str(runtime.TASK / WORKER)):
        raise ValueError("The cloud worker differs from its reviewed local source")
    if (folder / "TRANSFER_ATTEMPT.json").exists():
        raise FileExistsError("Reconcile the same A02 transfer; never dispatch it twice")
    archive = bound["archive"]
    run_id = bound["spec"]["run_id"]
    location = runtime.read(folder.parent / "ARCHIVE_LOCATION.private.json")
    if (location["archive"] != archive or location["identity"] != {
            key: value for key, value in bound["compute"].items() if key != "archive"}):
        raise ValueError("The original Kaggle archive binding differs")
    folder_id = bound["spec"]["folder_id"]
    # Validate the complete archive profile before allocating a Drive object or
    # upload session. Placeholder transport fields are never sent to a provider.
    from a02_ci_transfer import parse_spec
    parse_spec(json.dumps(dict(source_url=location["url"],
        upload_url="https://www.googleapis.com/upload/drive/v3/files?upload_id=preflight",
        drive_access_token="preflight_credential_for_profile_only", drive_expiry_epoch=time.time()+3600,
        folder_id=folder_id, drive_file_id="preflight_0000000000", run_id=run_id,
        archive=archive, prep=bound["compute"], compact_results=[bound["compact_result"]])))
    drive = drive_session()
    base = "https://www.googleapis.com/drive/v3/files"
    with drive.request("GET", f"{base}/{folder_id}", params={
            "fields": "id,trashed,capabilities(canAddChildren)"}) as response:
        folder_meta = response.json()
    if folder_meta["id"] != folder_id or folder_meta["trashed"] or not folder_meta["capabilities"]["canAddChildren"]:
        raise ValueError("The A-line Drive destination is unavailable")
    with drive.request("GET", base, params={"fields": "files(id),nextPageToken", "q":
            f"'{folder_id}' in parents and trashed=false and "
            f"(name='{archive['name']}' or appProperties has {{ key='run_id' and value='{run_id}' }})"}) as response:
        prior = response.json()
    if prior.get("files") or prior.get("nextPageToken"):
        raise FileExistsError("Reconcile the existing Drive object for this A02 run")
    with drive.request("GET", base + "/generateIds", params={"count": 1, "space": "drive"}) as response:
        file_id, = response.json()["ids"]
    suffix = f"A02_{time.time_ns()}"
    branch = "codex/ab-a-transfer-" + suffix.lower()
    secret = "AB_A_TRANSFER_" + suffix
    tree = command("git", "rev-parse", f"{source_commit}^{{tree}}")
    head = command("git", "commit-tree", tree, "-p", source_commit, "-m", suffix)
    attempt = dict(run_id=run_id, archive=archive, compute=bound["compute"],
                   folder_id=folder_id, drive_file_id=file_id, branch=branch, head=head,
                   secret=secret, source_commit=source_commit, automatic_replay=False,
                   scientific_calls=0, local_archive_download=False)
    write_json(folder / "BINDING.json", bound)
    # Persist the intended provider ID before initiating a potentially uncertain upload.
    write_json(folder / "TRANSFER_ATTEMPT.json", attempt)
    with drive.request("POST", "https://www.googleapis.com/upload/drive/v3/files",
            params={"uploadType": "resumable", "fields": "id"},
            headers={"X-Upload-Content-Length": str(archive["bytes"]),
                     "X-Upload-Content-Type": "application/gzip"},
            json={"id": file_id, "name": archive["name"], "parents": [folder_id],
                  "appProperties": {"doastra_line": "ab_a", "run_id": run_id,
                                    "sha256": archive["sha256"]}}) as response:
        upload_url = response.headers["Location"]
    spec = dict(source_url=location["url"], upload_url=upload_url,
                drive_access_token=drive.access_token, drive_expiry_epoch=drive.expiry,
                folder_id=folder_id, drive_file_id=file_id, run_id=run_id,
                archive=archive, prep=bound["compute"], compact_results=[bound["compact_result"]])
    raw = json.dumps(spec)
    parse_spec(raw)
    with (folder / "TRANSFER_SESSION.dpapi").open("xb") as stream:
        stream.write(protect(raw.encode()))
    allowed(folder)
    command("gh", "secret", "set", secret, "--repo", REPO, data=raw)
    allowed(folder)
    command("git", "-c", "gc.auto=0", "push", "origin", f"{head}:refs/heads/{branch}", timeout=90)
    remote = command("git", "ls-remote", "origin", f"refs/heads/{branch}").split()[0]
    if remote != head:
        raise ValueError("The transfer branch was not verified remotely")
    write_json(folder / "TRANSFER_PUSHED.json", {"head": head, "branch": branch})
    return attempt


def observe(*, folder=FOLDER, bound=None, accept=None, compact_name="AB_A_NATIVE_RESULT.json"):
    attempt = runtime.read(folder / "TRANSFER_ATTEMPT.json")
    bound = binding() if bound is None else bound
    if bound != runtime.read(folder / "BINDING.json") or attempt["compute"] != bound["compute"]:
        raise ValueError("The original A02 compute identity changed")
    rows = json.loads(command("gh", "run", "list", "--repo", REPO, "--branch", attempt["branch"],
        "--commit", attempt["head"], "--limit", "4", "--json", "databaseId,status,conclusion,headSha,headBranch,event"))
    if not rows:
        return {"run_id": attempt["run_id"], "status": "CLOUD_TRANSFER_EVENT_PENDING", "automatic_replay": False}
    run, = rows
    if (run["headSha"], run["headBranch"], run["event"]) != (attempt["head"], attempt["branch"], "push"):
        raise ValueError("The cloud transfer provider identity differs")
    if run["status"] != "completed":
        return {"run_id": attempt["run_id"], "status": run["status"], "github_run": run["databaseId"]}
    secrets = json.loads(command("gh", "secret", "list", "--repo", REPO, "--json", "name"))
    if any(row["name"] == attempt["secret"] for row in secrets):
        command("gh", "secret", "delete", attempt["secret"], "--repo", REPO)
    if run["conclusion"] != "success":
        return {"status": "CLOUD_TRANSFER_NEEDS_SAME_OBJECT_RECONCILIATION", "github_run": run["databaseId"],
                "drive_file_id": attempt["drive_file_id"], "automatic_replay": False}
    jobs = json.loads(command("gh", "run", "view", str(run["databaseId"]), "--repo", REPO, "--json", "jobs"))["jobs"]
    job, = jobs
    if job["name"] != "transfer" or job["conclusion"] != "success":
        raise ValueError("The archive runner job identity differs")
    log = command("gh", "api", "--allow-escape-sequences", f"repos/{REPO}/actions/jobs/{job['databaseId']}/logs")
    rows = re.findall(r"AB_A_TRANSFER_RECEIPT (\{[^\r\n]*\})", log)
    if len(rows) != 1:
        raise ValueError("An exact full-byte transfer receipt is required")
    receipt = json.loads(rows[0])
    if (receipt["compute"] != bound["compute"] or receipt["archive"] != bound["archive"]
            or receipt["intended_file_id"] != attempt["drive_file_id"] or receipt["scientific_calls"] != 0):
        raise ValueError("The transfer receipt differs from the intended computation")
    identity = dict(provider="github-actions", github_run=run["databaseId"],
                    head=attempt["head"], branch=attempt["branch"])
    bodies = {"AB_A_DRIVE_RECEIPT.json": json.dumps(receipt).encode(),
              compact_name: (folder.parent / compact_name).read_bytes()}
    accepted = (editor.accept if accept is None else accept)(bound["spec"], bodies, identity)
    accepted.update(compute=bound["compute"], publisher=identity)
    for name, value in (("AB_A_DRIVE_RECEIPT.json", receipt), ("ACCEPTANCE.json", accepted)):
        path = folder / name
        if not path.exists():
            write_json(path, value)
        elif name != "ACCEPTANCE.json" and runtime.read(path) != value:
            raise ValueError("The immutable cloud receipt changed")
    return runtime.read(folder / "ACCEPTANCE.json")


def main():
    # Keep local Drive admission and independent metadata acceptance on the
    # same process-only proxy; callers may override it when the port changes.
    os.environ.setdefault("AB_A_DRIVE_PROXY", "http://127.0.0.1:1095")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("dispatch", "observe"))
    parser.add_argument("--source-commit")
    args = parser.parse_args()
    with writer():
        value = dispatch(args.source_commit or "") if args.operation == "dispatch" else observe()
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Provider exceptions and subprocess arguments may contain signed URLs.
        raise SystemExit(f"A02 archival publication stopped: {type(error).__name__}; reconcile the saved transfer identity") from None
