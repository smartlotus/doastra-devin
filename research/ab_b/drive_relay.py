"""Transfer one exact B01 Kaggle terminal archive through a private cloud runner."""

from __future__ import annotations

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
import sys
import tempfile
import time
from urllib.request import build_opener

import drive_relay_worker as worker


REPO = "smartlotus/doastraforgpt"
DRIVE = "https://www.googleapis.com/drive/v3/files"
MIME_FOLDER = "application/vnd.google-apps.folder"
DRIVE_TRANSPORT_SHA = "df966e19dc16fa498b0feb827a7553fa47c110d549436bc24af79fea94c83292"
WORKER = "research/ab_b/drive_relay_worker.py"
WORKFLOW_PATH = ".github/workflows/ab_b_b01_cloud_transfer.yml"
MAX_RESULT_BYTES = 256 * 1024
WORKFLOW = """name: B01 cloud archive transfer

on:
  push:
    branches:
      - 'codex/ab-b-b01-transfer-*'

permissions:
  contents: read

concurrency:
  group: ab-b-b01-cloud-transfer-${{ github.ref }}
  cancel-in-progress: false

jobs:
  transfer:
    if: github.event.repository.private && github.run_attempt == 1
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - name: Check out exact B01 transfer worker
        uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2
        with:
          persist-credentials: false
          sparse-checkout: research/ab_b/drive_relay_worker.py
          sparse-checkout-cone-mode: false
      - name: Transfer and verify all archived bytes
        env:
          AB_B_TRANSFER_SPEC: ${{ secrets[format('AB_B_TRANSFER_{0}', github.event.head_commit.message)] }}
        run: python3 -I -B research/ab_b/drive_relay_worker.py
"""


class RelayError(RuntimeError):
    """An operator-facing failure without any transport credential."""


def require(condition, message):
    if not condition:
        raise RelayError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def proof(body):
    return {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}


def write_once(path, body):
    if path.exists():
        require(path.read_bytes() == body, f"Immutable relay record differs: {path.name}")
        return
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("xb") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_json(path, value):
    write_once(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


@contextmanager
def writer(folder):
    import msvcrt

    folder.mkdir(exist_ok=True)
    with (folder / ".relay.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise RelayError("Another B01 relay owner is active") from None
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def protect(raw):
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_byte))]

    buffer = ctypes.create_string_buffer(raw)
    source = Blob(len(raw), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_byte)))
    target = Blob()
    crypt = ctypes.windll.crypt32.CryptProtectData
    crypt.argtypes = (ctypes.POINTER(Blob), wintypes.LPCWSTR, ctypes.c_void_p, ctypes.c_void_p,
                      ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob))
    crypt.restype = wintypes.BOOL
    if not crypt(ctypes.byref(source), "B01 relay upload session", None, None, None, 1, ctypes.byref(target)):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(target.data, target.length)
    finally:
        free = ctypes.windll.kernel32.LocalFree
        free.argtypes, free.restype = (ctypes.c_void_p,), ctypes.c_void_p
        free(target.data)


def command(project, *args, data=None, timeout=60, env=None):
    if isinstance(data, str):
        data = data.encode()
    result = subprocess.run(args, cwd=project, input=data, capture_output=True, timeout=timeout, env=env)
    require(not result.returncode, f"{args[0]} {args[1]} failed with exit {result.returncode}")
    return result.stdout.decode("utf8").strip()


def drive_session(project):
    transport = project / "research/act_cloud_first/drive_export.py"
    require(proof(transport.read_bytes())["sha256"] == DRIVE_TRANSPORT_SHA,
            "The verified Drive transport changed")
    from research.act_cloud_first.drive_export import DriveSession

    config = configparser.ConfigParser(interpolation=None)
    config.read(Path(os.environ["APPDATA"]) / "rclone/rclone.conf", encoding="utf8")
    remote = config["gdrive"]
    require((remote["type"], remote["scope"]) == ("drive", "drive.file"),
            "The existing Drive OAuth remote identity differs")
    token = json.loads(remote["token"])
    expiry = datetime.fromisoformat(token["expiry"]).timestamp()
    drive = DriveSession(dict(client_id=remote["client_id"], client_secret=remote["client_secret"],
                              refresh_token=token["refresh_token"], expiry_epoch=expiry,
                              access_token=token["access_token"] if expiry > time.time() + 1500 else ""))
    proxy = os.environ.get("AB_B_DRIVE_PROXY", "http://127.0.0.1:1095")
    require(re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", proxy), "Use the existing loopback Drive proxy")
    drive.session.trust_env = False
    drive.session.proxies.update(http=proxy, https=proxy)
    return drive


def probe_folder(drive, folder_id, folder_name):
    require(worker.DRIVE_ID.fullmatch(folder_id) and folder_name.startswith("doastra-ab-b-"),
            "A dedicated doastra-ab-b- Drive folder ID and name are required")
    fields = "id,name,mimeType,trashed,shared,capabilities(canAddChildren)"
    with drive.request("GET", f"{DRIVE}/{folder_id}", params={"fields": fields}) as response:
        meta = response.json()
    require((meta.get("id"), meta.get("name"), meta.get("mimeType"), meta.get("trashed"),
             meta.get("shared"), meta.get("capabilities", {}).get("canAddChildren")) ==
            (folder_id, folder_name, MIME_FOLDER, False, False, True),
            "B Drive folder is unavailable, shared, or differs from its expected identity")
    return meta


def bind_compute(project, folder, args):
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest,
    )
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.kaggle_adapter_20261024.account import authenticated_api

    require(re.fullmatch(r"lotus30/doastra-ab-b-[a-z0-9-]+", args.ref)
            and args.kernel_id > 0 and args.version > 0 and worker.RUN_ID.fullmatch(args.run_id),
            "An exact B Kaggle ref, kernel ID, version, and run ID are required")

    def query(kind):
        value = kind()
        value.user_name, value.kernel_slug = args.ref.split("/")
        return value

    def cells(notebook):
        return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]

    api = authenticated_api()
    notebook = folder / "notebook.ipynb"
    source = notebook.read_bytes()
    require(proof(source)["sha256"] == args.notebook_sha256, "Frozen B notebook SHA-256 differs")
    actual = sdk_read(api, "get_kernel", query(ApiGetKernelRequest))
    meta = actual.metadata
    require((meta.ref, meta.id, meta.current_version_number, meta.is_private) ==
            (args.ref, args.kernel_id, args.version, True)
            and cells(json.loads(actual.blob.source)) == cells(json.loads(source)),
            "The exact private Kaggle version or notebook source differs")
    status = sdk_read(api, "get_kernel_session_status", query(ApiGetKernelSessionStatusRequest)).status.name
    require(status == "COMPLETE", f"The exact Kaggle session cannot be relayed ({status})")
    request = query(ApiListKernelSessionOutputRequest)
    # Kaggle can expose the run's flat evidence directory in addition to the
    # two publication files. Index it without transferring any of those bodies.
    request.page_size = 100
    with api.build_kaggle_client() as client:
        listing = client.kernels.kernels_api_client.list_kernel_session_output(request)
    after = sdk_read(api, "get_kernel", query(ApiGetKernelRequest))
    require((after.metadata.id, after.metadata.current_version_number, after.blob.source) ==
            (args.kernel_id, args.version, actual.blob.source), "Kaggle version changed during output listing")
    entries = list(listing.files or [])
    files = {entry.file_name: entry.url for entry in entries}
    require(not listing.next_page_token and len(files) == len(entries)
            and {worker.RESULT_NAME, worker.SOURCE_ARCHIVE} <= files.keys(),
            "B01 Kaggle inventory must contain a unique compact result and native tar")
    with worker.source_response(build_opener(worker.NoRedirect()), files[worker.RESULT_NAME]) as response:
        require(response.status == 200, "Compact Kaggle result could not be read")
        body = response.read(MAX_RESULT_BYTES + 1)
    require(0 < len(body) <= MAX_RESULT_BYTES, "Compact Kaggle result exceeds the local bound")
    archive = result_archive(json.loads(body), args.run_id)
    compute = dict(ref=args.ref, kernel_id=args.kernel_id, version=args.version, provider_status=status,
                   source_sha256=proof(actual.blob.source.encode())["sha256"], run_id=args.run_id,
                   automatic_replay=False)
    result = dict(name=worker.RESULT_NAME, **proof(body))
    return compute, archive, result, body, files[worker.SOURCE_ARCHIVE]


def result_archive(result, run_id):
    require(result["run_id"] == run_id and result["automatic_replay"] is False,
            "The B01 output run identity differs")
    require(result["status"] in {"B01_EIGHT_CUT_NATIVE_PARITY_PASS", "B01_NATIVE_QUALIFICATION_FAILED",
                                 "B01_NATIVE_PAUSED"}, "B01 output has no recognized worker terminal status")
    source = result["archive"]
    require(set(source) == {"name", "bytes", "sha256", "members"} and source["name"] == worker.SOURCE_ARCHIVE,
            "Unexpected Kaggle archive identity")
    files = []
    for member in source["members"]:
        require(set(member) == {"path", "bytes", "sha256"} and "/" not in member["path"],
                "Expected an exact flat B01 archive manifest")
        files.append({"name": member["path"], "bytes": member["bytes"], "sha256": member["sha256"]})
    archive = dict(name=f"doastra_ab_b_{run_id}_{source['sha256'][:16]}.tar", bytes=source["bytes"],
                   sha256=source["sha256"], files=files)
    worker.validate_archive(archive, run_id)
    return archive


def check_stop(folder):
    # Closing out an already admitted compute lease preserves its paused evidence.
    require(not (folder / "drive_relay/STOP").exists(), "STOP applies to this B01 archival dispatch")


def prepare_transfer_ref(project, args, suffix):
    require(command(project, "gh", "repo", "view", REPO, "--json", "isPrivate", "--jq", ".isPrivate") == "true",
            "B01 relay requires the existing private project repository")
    remote = command(project, "git", "remote", "get-url", "--push", "origin")
    require(remote in {f"https://github.com/{REPO}", f"https://github.com/{REPO}.git",
                       f"git@github.com:{REPO}.git"}, "Unexpected B01 transfer remote")
    require(re.fullmatch(r"codex/[a-z0-9-]+", args.ancestor_branch)
            and re.fullmatch(r"[a-f0-9]{40}", args.ancestor),
            "An exact private remote ancestor branch and SHA are required")
    branch = f"codex/ab-b-b01-transfer-{suffix.lower()}"
    ancestor_ref = f"refs/heads/{args.ancestor_branch}"
    require(command(project, "git", "ls-remote", "origin", ancestor_ref).split() ==
            [args.ancestor, ancestor_ref], "Transfer ancestor differs from its verified remote SHA")
    require(not command(project, "git", "ls-remote", "origin", f"refs/heads/{branch}"),
            "The single-use B transfer branch already exists")
    with tempfile.TemporaryDirectory(prefix="b01-relay-index-", dir=args.run_folder) as temporary:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(temporary) / "index")}
        command(project, "git", "read-tree", args.ancestor, env=env)
        for name, content in ((WORKFLOW_PATH, WORKFLOW), (WORKER, Path(worker.__file__).read_bytes())):
            oid = command(project, "git", "hash-object", "-w", "--stdin", data=content, env=env)
            command(project, "git", "update-index", "--add", "--cacheinfo", f"100644,{oid},{name}", env=env)
        tree = command(project, "git", "write-tree", env=env)
        head = command(project, "git", "commit-tree", tree, "-p", args.ancestor, "-m", suffix, env=env)
    return branch, head


def dispatch(project, folder, args):
    relay = folder / "drive_relay"
    check_stop(folder)
    require(not (relay / "TRANSFER_ATTEMPT.json").exists(), "Reconcile the existing B01 relay intent")
    compute, archive, result, body, source_url = bind_compute(project, folder, args)
    worker.source_endpoint(source_url)
    drive = drive_session(project)
    probe_folder(drive, args.folder_id, args.folder_name)
    with drive.request("GET", DRIVE, params={"fields": "files(id),nextPageToken", "q":
            f"'{args.folder_id}' in parents and trashed=false and (name='{archive['name']}' or "
            f"appProperties has {{ key='relay_source' and value='{args.kernel_id}_v{args.version}' }})"}) as response:
        prior = response.json()
    require(not prior.get("files") and not prior.get("nextPageToken"), "Reconcile the existing B01 Drive object")
    suffix = f"B01_{time.time_ns()}"
    branch, head = prepare_transfer_ref(project, args, suffix)
    check_stop(folder)
    with drive.request("GET", f"{DRIVE}/generateIds", params={"count": 1, "space": "drive"}) as response:
        file_id, = response.json()["ids"]
    require(worker.DRIVE_ID.fullmatch(file_id) and file_id != args.folder_id, "Invalid reserved B01 Drive ID")
    secret = "AB_B_TRANSFER_" + suffix
    intent = dict(compute=compute, archive=archive, result=result, worker_status=json.loads(body)["status"],
                  folder_id=args.folder_id, folder_name=args.folder_name,
                  drive_file_id=file_id, branch=branch, head=head, secret=secret, ancestor=args.ancestor,
                  notebook_sha256=args.notebook_sha256,
                  automatic_replay=False, local_archive_download=False)
    write_once(relay / worker.RESULT_NAME, body)
    write_json(relay / "TRANSFER_ATTEMPT.json", intent)
    with drive.request("POST", "https://www.googleapis.com/upload/drive/v3/files",
            params={"uploadType": "resumable", "fields": "id"},
            headers={"X-Upload-Content-Length": str(archive["bytes"]), "X-Upload-Content-Type": worker.ARCHIVE_TYPE},
            json={"id": file_id, "name": archive["name"], "parents": [args.folder_id],
                  "appProperties": {"doastra_line": "ab_b", "run_id": args.run_id, "sha256": archive["sha256"],
                                    "relay_source": f"{args.kernel_id}_v{args.version}"}}) as response:
        upload_url = response.headers["Location"]
    require(drive.expiry > time.time() + 1200, "B01 Drive access lifetime is insufficient")
    spec = dict(source_url=source_url, upload_url=upload_url, drive_access_token=drive.access_token,
                drive_expiry_epoch=drive.expiry, folder_id=args.folder_id, drive_file_id=file_id,
                run_id=args.run_id, archive=archive, compute=compute, result=result)
    raw = json.dumps(spec, separators=(",", ":"))
    worker.parse_spec(raw)
    write_once(relay / "TRANSFER_SESSION.dpapi", protect(raw.encode()))
    check_stop(folder)
    command(project, "gh", "secret", "set", secret, "--repo", REPO, data=raw)
    if (relay / "STOP").exists():
        command(project, "gh", "secret", "delete", secret, "--repo", REPO)
        raise RelayError("B01 archival dispatch stopped before publishing the transfer ref")
    target = f"refs/heads/{branch}"
    command(project, "git", "-c", "gc.auto=0", "push", "origin", f"{head}:{target}", timeout=90)
    require(command(project, "git", "ls-remote", "origin", target).split() == [head, target],
            "Reconcile the exact B01 branch push")
    write_json(relay / "TRANSFER_PUSHED.json", {"head": head, "branch": branch})
    return {"status": "B01_RELAY_DISPATCHED", "head": head, "branch": branch, "drive_file_id": file_id}


def verify_receipt(receipt, intent):
    archive = intent["archive"]
    expected = dict({key: archive[key] for key in ("name", "bytes", "sha256")},
                    file_id=intent["drive_file_id"], provider_readback="FULL_BYTE_SHA256_PASS")
    require(receipt.get("schema") == "cloud-direct-write-v1" and receipt.get("status") == "FULL_BYTE_SHA256_PASS"
            and receipt.get("automatic_replay") is False and receipt.get("scientific_calls") == 0
            and receipt.get("compute") == intent["compute"] and receipt.get("archive") == archive
            and receipt.get("run_id") == intent["compute"]["run_id"] and receipt.get("uploaded") == expected
            and receipt.get("folder_id") == intent["folder_id"] and receipt.get("compact_results") == [intent["result"]]
            and receipt.get("intended_file_id") == intent["drive_file_id"], "B01 hosted relay receipt differs")


def observe(project, folder):
    relay = folder / "drive_relay"
    intent = read_json(relay / "TRANSFER_ATTEMPT.json")
    branch, head, secret = (intent[key] for key in ("branch", "head", "secret"))
    require(re.fullmatch(r"codex/ab-b-b01-transfer-b01_[0-9]+", branch)
            and re.fullmatch(r"[0-9a-f]{40}", head) and secret == "AB_B_TRANSFER_" + branch.split("transfer-")[1].upper(),
            "B01 relay intent identity is invalid")
    result_body = (relay / worker.RESULT_NAME).read_bytes()
    result = json.loads(result_body)
    require(dict(name=worker.RESULT_NAME, **proof(result_body)) == intent["result"]
            and result_archive(result, intent["compute"]["run_id"]) == intent["archive"]
            and result["status"] == intent["worker_status"],
            "B01 compact result changed after dispatch")
    rows = json.loads(command(project, "gh", "run", "list", "--repo", REPO, "--branch", branch, "--commit", head,
                              "--limit", "4", "--json", "databaseId,status,conclusion,headSha,headBranch,event"))
    if not rows:
        return dict(status="B01_RELAY_EVENT_PENDING", head=head, automatic_replay=False)
    run, = rows
    require((run["headSha"], run["headBranch"], run["event"]) == (head, branch, "push"),
            "Hosted B01 relay identity differs")
    if run["status"] != "completed":
        return dict(status=run["status"], github_run=run["databaseId"], automatic_replay=False)
    secrets = json.loads(command(project, "gh", "secret", "list", "--repo", REPO, "--json", "name"))
    if any(item["name"] == secret for item in secrets):
        command(project, "gh", "secret", "delete", secret, "--repo", REPO)
    if run["conclusion"] != "success":
        return dict(status="B01_RELAY_NEEDS_SAME_OBJECT_RECONCILIATION", github_run=run["databaseId"],
                    drive_file_id=intent["drive_file_id"], automatic_replay=False)
    jobs = json.loads(command(project, "gh", "run", "view", str(run["databaseId"]),
                              "--repo", REPO, "--json", "jobs"))["jobs"]
    job, = jobs
    require(job["name"] == "transfer" and job["conclusion"] == "success", "B01 relay job identity differs")
    log = command(project, "gh", "api", "--allow-escape-sequences",
                  f"repos/{REPO}/actions/jobs/{job['databaseId']}/logs", timeout=90)
    rows = re.findall(r"AB_B_TRANSFER_RECEIPT (\{[^\r\n]*\})", log)
    require(len(rows) == 1, "B01 requires one hosted full-byte relay receipt")
    receipt = json.loads(rows[0])
    verify_receipt(receipt, intent)
    with drive_session(project).request("GET", f"{DRIVE}/{intent['drive_file_id']}",
            params={"fields": "id,name,parents,size,sha256Checksum,trashed,shared,appProperties"}) as response:
        meta = response.json()
    archive = intent["archive"]
    compute = intent["compute"]
    app = meta.get("appProperties", {})
    require((meta.get("id"), meta.get("name"), meta.get("parents"), meta.get("size"), meta.get("sha256Checksum"),
             meta.get("trashed"), meta.get("shared"), app.get("doastra_line"), app.get("run_id"),
             app.get("sha256"), app.get("relay_source")) ==
            (intent["drive_file_id"], archive["name"], [intent["folder_id"]], str(archive["bytes"]), archive["sha256"],
             False, False, "ab_b", compute["run_id"], archive["sha256"], f"{compute['kernel_id']}_v{compute['version']}"),
            "Independent Drive metadata does not match B01")
    receipt["github"] = dict(run_id=run["databaseId"], head=head, branch=branch)
    receipt["worker_status"] = intent["worker_status"]
    write_json(relay / "TRANSFER_RECEIPT.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    sub.add_parser("workflow")
    for operation in ("probe-folder", "dispatch", "observe"):
        entry = sub.add_parser(operation)
        entry.add_argument("--project-root", type=Path, required=True)
        if operation != "probe-folder":
            entry.add_argument("--run-folder", type=Path, required=True)
        if operation != "observe":
            entry.add_argument("--folder-id", required=True)
            entry.add_argument("--folder-name", required=True)
        if operation == "dispatch":
            entry.add_argument("--ref", required=True)
            entry.add_argument("--kernel-id", type=int, required=True)
            entry.add_argument("--version", type=int, required=True)
            entry.add_argument("--run-id", required=True)
            entry.add_argument("--notebook-sha256", required=True)
            entry.add_argument("--ancestor-branch", default="codex/ab-b-20261110")
            entry.add_argument("--ancestor", required=True)
    args = parser.parse_args()
    if args.operation == "workflow":
        print(WORKFLOW, end="")
        return
    project = args.project_root.resolve(strict=True)
    sys.path.insert(0, str(project))
    if args.operation == "probe-folder":
        value = probe_folder(drive_session(project), args.folder_id, args.folder_name)
    else:
        folder = args.run_folder.resolve(strict=True)
        require(folder.is_relative_to(project / ".runtime") and not folder.is_relative_to(project / ".runtime/ops_ab_b"),
                "Use the isolated B01 runtime folder outside its source worktree")
        args.run_folder = folder
        with writer(folder / "drive_relay"):
            value = dispatch(project, folder, args) if args.operation == "dispatch" else observe(project, folder)
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (RelayError, worker.TransferError) as error:
        raise SystemExit(str(error)) from None
    except Exception as error:
        # Transport exceptions can contain signed URLs or request credentials.
        raise SystemExit(f"B01 relay stopped ({type(error).__name__}). Reconcile the exact saved identity.") from None
