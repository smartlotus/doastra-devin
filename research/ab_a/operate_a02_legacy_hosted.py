"""Archive exact failed Kaggle checkpoints through the private cloud runner."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time

import operate_a02_ci_publish as publisher
import operate_a02_native_runtime as runtime
from a02_ci_transfer import source_endpoint
from a02_cloud_native import write_json

RUN_ID = "ab_a_a02_evidence_20261111_002"
FOLDER = runtime.ROOT / RUN_ID
DESTINATION = "1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am"
WORKER = "research/ab_a/a02_legacy_hosted.py"
IDS = (144409049, 144413355, 144418820, 144424527)
PHASE_LOGS = {f"NATIVE_PHASE1_{name}" for name in ("STDOUT.txt", "STDERR.txt", "RETURN.json")}


def collect_sources(api):
    from kagglesdk.kernels.types.kernels_api_service import (ApiGetKernelRequest,
        ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest)
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    runs = []
    for index, kernel_id in enumerate(IDS, start=8):
        run_id = f"ab_a_a02_native_qualification_20261110_{index:03}"
        ref = f"lotus30/doastra-ab-a-native-qualification-20261110-{index:03}"
        audit = runtime.read(runtime.ROOT / run_id / "CONTROL_AUDIT.json")
        checkpoint = audit["compact_evidence"][f"{run_id}/CHECKPOINT.json"]
        if checkpoint["controls_before_stop"] != 16 or checkpoint["next_control"] != 16:
            raise ValueError("Legacy checkpoint control audit differs")

        def request(kind):
            req = kind()
            req.user_name, req.kernel_slug, req.version_label = *ref.split("/"), "v1"
            return req

        kernel = sdk_read(api, "get_kernel", request(ApiGetKernelRequest))
        meta = kernel.metadata
        status = sdk_read(api, "get_kernel_session_status", request(ApiGetKernelSessionStatusRequest)).status.name
        if (meta.id, meta.ref, meta.current_version_number, meta.is_private, status) != (kernel_id, ref, 1, True, "ERROR"):
            raise ValueError("The exact failed Kaggle version differs")
        digest = hashlib.sha256(kernel.blob.source.encode()).hexdigest()
        req = request(ApiListKernelSessionOutputRequest)
        req.page_size = 100
        with api.build_kaggle_client() as client:
            output = client.kernels.kernels_api_client.list_kernel_session_output(req)
        if output.next_page_token:
            raise ValueError("Legacy provider output inventory exceeded the bound")
        required = {f"{run_id}/{name}" for name in ("ATTEMPT.json", "CHECKPOINT.json", "checkpoint.pkl")}
        entries = {row.file_name: row.url for row in output.files or [] if row.file_name in required | PHASE_LOGS}
        if not required <= entries.keys():
            raise ValueError("The original legacy checkpoint bytes are not available")
        for url in entries.values():
            source_endpoint(url)
        runs.append(dict(run_id=run_id, kernel_id=kernel_id, ref=ref, version=1,
            source_sha256=digest, checkpoint=checkpoint,
            files=[dict(name=name, url=url) for name, url in sorted(entries.items())]))
    return runs


def public_runs(runs):
    return [{**{key: value for key, value in row.items() if key != "files"},
             "files": [f"legacy/{row['run_id']}/{file['name'].rsplit('/', 1)[-1]}"
                       for file in row["files"]]} for row in runs]


def dispatch(source_commit):
    from research.kaggle_adapter_20261024.account import authenticated_api

    publisher.allowed(FOLDER)
    if (FOLDER / "TRANSFER_ATTEMPT.json").exists():
        raise FileExistsError("Reconcile the same hosted archive attempt")
    if publisher.command("gh", "repo", "view", publisher.REPO, "--json", "isPrivate", "--jq", ".isPrivate") != "true":
        raise ValueError("The legacy archive runner requires the existing private repository")
    for path in (WORKER, publisher.WORKER):
        if publisher.command("git", "rev-parse", f"{source_commit}:{path}") != publisher.command(
                "git", "hash-object", str(runtime.TASK / path)):
            raise ValueError("Hosted archive source differs from the reviewed commit")
    workflow = publisher.command("git", "show", f"{source_commit}:{publisher.WORKFLOW}")
    if WORKER not in workflow or "a02_legacy_hosted import main" not in workflow:
        raise ValueError("Hosted archive workflow is not bound to the reviewed worker")
    runs = collect_sources(authenticated_api())
    drive = publisher.drive_session()
    base = "https://www.googleapis.com/drive/v3/files"
    with drive.request("GET", f"{base}/{DESTINATION}", params={"fields": "id,trashed,capabilities(canAddChildren)"}) as response:
        folder = response.json()
    if folder["id"] != DESTINATION or folder["trashed"] or not folder["capabilities"]["canAddChildren"]:
        raise ValueError("The existing A-line Drive folder is unavailable")
    with drive.request("GET", base, params={"fields": "files(id),nextPageToken", "q":
            f"'{DESTINATION}' in parents and trashed=false and appProperties has {{ key='run_id' and value='{RUN_ID}' }}"}) as response:
        prior = response.json()
    if prior.get("files") or prior.get("nextPageToken"):
        raise FileExistsError("Reconcile the existing legacy Drive archive")
    with drive.request("GET", base + "/generateIds", params={"count": 1, "space": "drive"}) as response:
        file_id, = response.json()["ids"]
    suffix = f"A02_{time.time_ns()}"
    branch = "codex/ab-a-transfer-" + suffix.lower()
    secret = "AB_A_TRANSFER_" + suffix
    tree = publisher.command("git", "rev-parse", f"{source_commit}^{{tree}}")
    head = publisher.command("git", "commit-tree", tree, "-p", source_commit, "-m", suffix)
    raw = json.dumps(dict(run_id=RUN_ID, folder_id=DESTINATION, drive_file_id=file_id,
        drive_access_token=drive.access_token, drive_expiry_epoch=drive.expiry, legacy_runs=runs))
    if len(raw.encode()) > 48 * 1024:
        raise ValueError("Legacy archive secret exceeds its bound")
    attempt = dict(run_id=RUN_ID, folder_id=DESTINATION, drive_file_id=file_id,
        branch=branch, head=head, secret=secret, source_commit=source_commit,
        legacy_runs=public_runs(runs), scientific_calls=0, automatic_replay=False)
    write_json(FOLDER / "TRANSFER_ATTEMPT.json", attempt)
    with (FOLDER / "TRANSFER_SESSION.dpapi").open("xb") as stream:
        stream.write(publisher.protect(raw.encode()))
    publisher.allowed(FOLDER)
    publisher.command("gh", "secret", "set", secret, "--repo", publisher.REPO, data=raw)
    publisher.command("git", "-c", "gc.auto=0", "push", "origin", f"{head}:refs/heads/{branch}", timeout=90)
    if publisher.command("git", "ls-remote", "origin", f"refs/heads/{branch}").split()[0] != head:
        raise ValueError("Legacy archive transfer branch was not verified")
    write_json(FOLDER / "TRANSFER_PUSHED.json", dict(head=head, branch=branch))
    return dict(run_id=RUN_ID, status="HOSTED_ARCHIVE_DISPATCHED", head=head, branch=branch, drive_file_id=file_id)


def observe():
    attempt = runtime.read(FOLDER / "TRANSFER_ATTEMPT.json")
    rows = json.loads(publisher.command("gh", "run", "list", "--repo", publisher.REPO, "--branch", attempt["branch"],
        "--commit", attempt["head"], "--limit", "4", "--json", "databaseId,status,conclusion,headSha,headBranch,event"))
    if not rows:
        return dict(run_id=RUN_ID, status="CLOUD_TRANSFER_EVENT_PENDING")
    run, = rows
    if (run["headSha"], run["headBranch"], run["event"]) != (attempt["head"], attempt["branch"], "push"):
        raise ValueError("Hosted archive provider identity differs")
    if run["status"] != "completed":
        return dict(run_id=RUN_ID, status=run["status"], github_run=run["databaseId"])
    secrets = json.loads(publisher.command("gh", "secret", "list", "--repo", publisher.REPO, "--json", "name"))
    if any(item["name"] == attempt["secret"] for item in secrets):
        publisher.command("gh", "secret", "delete", attempt["secret"], "--repo", publisher.REPO)
    if run["conclusion"] != "success":
        return dict(run_id=RUN_ID, status="CLOUD_TRANSFER_NEEDS_SAME_OBJECT_RECONCILIATION",
                    github_run=run["databaseId"], drive_file_id=attempt["drive_file_id"])
    job, = json.loads(publisher.command("gh", "run", "view", str(run["databaseId"]), "--repo", publisher.REPO,
                                       "--json", "jobs"))["jobs"]
    if job["name"] != "transfer" or job["conclusion"] != "success":
        raise ValueError("Hosted archive job identity differs")
    logs = publisher.command("gh", "api", "--allow-escape-sequences",
                             f"repos/{publisher.REPO}/actions/jobs/{job['databaseId']}/logs")
    proofs = re.findall(r"AB_A_LEGACY_HOSTED_RECEIPT (\{[^\r\n]*\})", logs)
    if len(proofs) != 1 or len(proofs[0].encode()) > 256 * 1024:
        raise ValueError("Hosted archive receipt missing or oversized")
    receipt = json.loads(proofs[0])
    archive, uploaded = receipt["archive"], receipt["uploaded"]
    if (receipt["schema"] != "ab-a-legacy-hosted-v1" or receipt["status"] != "FULL_BYTE_SHA256_PASS"
            or receipt["run_id"] != RUN_ID or receipt["folder_id"] != DESTINATION
            or receipt["automatic_replay"] is not False or receipt["scientific_calls"] != 0
            or receipt["legacy_controls_preserved"] != 64 or receipt["compute"] != attempt["legacy_runs"]
            or uploaded["file_id"] != attempt["drive_file_id"] or uploaded["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or any(archive[key] != uploaded[key] for key in ("name", "bytes", "sha256"))):
        raise ValueError("Hosted archive full-byte receipt differs")
    with publisher.drive_session().request("GET", f"https://www.googleapis.com/drive/v3/files/{uploaded['file_id']}",
            params={"fields": "id,name,parents,size,sha256Checksum,trashed"}) as response:
        current = response.json()
    if (current["id"] != uploaded["file_id"] or current["name"] != archive["name"]
            or current["parents"] != [DESTINATION] or current["trashed"]
            or int(current["size"]) != archive["bytes"] or current["sha256Checksum"] != archive["sha256"]):
        raise ValueError("Legacy Drive object metadata differs")
    accepted = dict(receipt, github_run=run["databaseId"], provider_job=job["databaseId"], a03_open=False)
    path = FOLDER / "ACCEPTANCE.json"
    if path.exists():
        if runtime.read(path) != accepted:
            raise ValueError("Immutable legacy archive acceptance changed")
    else:
        write_json(path, accepted)
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("dispatch", "observe"))
    parser.add_argument("--source-commit")
    args = parser.parse_args()
    with publisher.writer(FOLDER):
        result = dispatch(args.source_commit or "") if args.operation == "dispatch" else observe()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(f"Hosted legacy archive stopped: {type(error).__name__}; reconcile the same run") from None
