"""Read one B01 Save and publish only its exact terminal archive."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from cloud_qualification import REF, RUN_ID, read, write
import drive_relay


def status(project, folder):
    sys.path.insert(0, str(project))
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.kaggle_adapter_20261024.account import authenticated_api
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiGetKernelSessionStatusRequest

    def query(kind):
        value = kind()
        value.user_name, value.kernel_slug = REF.split("/")
        return value

    def cells(notebook):
        return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]

    saved = read(folder / "SAVE_RESPONSE.json")
    api = authenticated_api()
    actual = sdk_read(api, "get_kernel", query(ApiGetKernelRequest))
    meta = actual.metadata
    if ((meta.ref, meta.id, meta.current_version_number) != (REF, saved["kernelId"], 1)
            or not meta.is_private or not meta.enable_gpu
            or cells(json.loads(actual.blob.source)) != cells(read(folder / "notebook.ipynb"))):
        raise ValueError("saved B01 notebook identity or source changed")
    state = sdk_read(api, "get_kernel_session_status", query(ApiGetKernelSessionStatusRequest)).status.name
    return dict(ref=REF, kernel_id=meta.id, version=1, provider_status=state,
                observed_utc=datetime.now(timezone.utc).isoformat(), automatic_replay=False)


def event(folder, value):
    with (folder / "FOLLOWER.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def accept(folder, receipt):
    compact = read(folder / "drive_relay/AB_B_B01_RESULT.json")
    if compact["run_id"] != RUN_ID or receipt["worker_status"] != compact["status"]:
        raise ValueError("independent archive and compact result disagree")
    if compact["status"] != "B01_EIGHT_CUT_NATIVE_PARITY_PASS":
        result = dict(status="B01_TERMINAL_EVIDENCE_ARCHIVED_QUALIFICATION_FAILED",
                      run_id=RUN_ID, compact=compact, publication=receipt, B02_admitted=False)
    else:
        matrix = compact["matrix"]
        members = {m["path"]: m for m in compact["archive"]["members"]}
        matrix_bytes = (json.dumps(matrix, allow_nan=False) + "\n").encode()
        if (members["MATRIX.json"]["sha256"] != sha256(matrix_bytes).hexdigest()
                or members["MATRIX.json"]["bytes"] != len(matrix_bytes)):
            raise ValueError("cloud compact matrix does not match its archived member")
        rows = matrix["cases"]
        counts = matrix["counts"]
        expected_controls = 84 + sum(6 + 2 * r["compared_controls"] for r in rows)
        expected_teacher = 2 * sum(r["queries_each_branch"] for r in rows if r["policy"] == "ddim25")
        expected_fte = 2 * sum(r["queries_each_branch"] for r in rows if r["policy"] == "fte6")
        if ([r["case"] for r in rows] != list(range(1, 9))
                or [r["policy"] for r in rows] != ["ddim25"] * 4 + ["fte6"] * 4
                or len({r["physical_root_sha256"] for r in rows}) != 8
                or [r["external_stop_resume"] for r in rows] != [True] + [False] * 7
                or any(not 0 < r["compared_controls"] <= 23 for r in rows)
                or counts["controls"] != expected_controls or expected_controls > 500
                or counts["physics_steps"] != expected_controls * 50 or counts["resets"] != 8
                or counts["teacher_queries"] != expected_teacher or counts["teacher_nfe"] != 25 * expected_teacher
                or counts["fte_queries"] != expected_fte or counts["optimizer_updates"] != 0
                or counts["pending"] is not None):
            raise ValueError("archived B01 result does not meet the frozen matrix or cost identity")
        result = dict(status="B01_NATIVE_QUALIFICATION_ACCEPTED", run_id=RUN_ID,
                      counts=counts, matrix=matrix, publication=receipt,
                      B02_requires_own_freeze=True)
    write(folder / "ACCEPTANCE.json", result)
    return result["status"]


def follow(project, folder, worktree, ancestor):
    current = subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "HEAD"]).decode().strip()
    if current != ancestor:
        raise ValueError("observing code differs from the frozen remote revision")
    preflight = read(folder / "FREEZE.json")
    deadline = datetime.fromisoformat(preflight["spec"]["latest_compute_start_utc"]) + timedelta(minutes=70)
    binding = read(folder / "DRIVE_BINDING.json")
    relay = folder / "drive_relay"
    phase = "compute"
    delay = 30
    terminal = {"ERROR", "CANCELLED", "CANCELED", "CANCEL_ACKNOWLEDGED"}
    while datetime.now(timezone.utc) < deadline:
        try:
            if phase == "compute":
                observed = status(project, folder)
                event(folder, observed)
                if observed["provider_status"] in terminal:
                    return observed["provider_status"]
                if observed["provider_status"] == "COMPLETE":
                    args = SimpleNamespace(
                        folder_id=binding["folder_id"], folder_name=binding["name"], ref=REF,
                        kernel_id=observed["kernel_id"], version=1, run_id=RUN_ID, run_folder=folder,
                        notebook_sha256=preflight["notebook"]["sha256"],
                        ancestor=ancestor, ancestor_branch="codex/ab-b-20261110",
                    )
                    with drive_relay.writer(relay):
                        if not (relay / "TRANSFER_ATTEMPT.json").exists():
                            dispatched = drive_relay.dispatch(project, folder, args)
                            event(folder, dispatched)
                    phase = "publication"
                    delay = 30
            else:
                with drive_relay.writer(relay):
                    if (relay / "TRANSFER_RECEIPT.json").exists():
                        observed = read(relay / "TRANSFER_RECEIPT.json")
                    else:
                        observed = drive_relay.observe(project, folder)
                event(folder, {"publication_status": observed["status"]})
                if observed["status"] == "FULL_BYTE_SHA256_PASS":
                    return accept(folder, observed)
                if observed["status"] == "B01_RELAY_NEEDS_SAME_OBJECT_RECONCILIATION":
                    return observed["status"]
        except (drive_relay.RelayError, ValueError) as error:
            # Exact identity/refusal is not a transient transport retry.
            event(folder, {"phase": phase, "error_type": type(error).__name__,
                           "requires_exact_reconciliation": True})
            raise
        except Exception as error:
            event(folder, {"phase": phase, "error_type": type(error).__name__})
            # An uncertain transfer submission can only be observed, not repeated.
            if (relay / "TRANSFER_ATTEMPT.json").exists():
                phase = "publication"
        time.sleep(delay)
        delay = min(300, int(delay * 1.5))
    event(folder, {"status": "OBSERVATION_DEADLINE", "automatic_replay": False})
    return "OBSERVATION_DEADLINE"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("status", "follow"))
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--ancestor")
    args = parser.parse_args()
    project, folder = args.project_root.resolve(strict=True), args.folder.resolve(strict=True)
    if folder != project / ".runtime/ab_b_local_20261110/cloud_native_001":
        parser.error("use the exact isolated B01 attempt path")
    if args.operation == "status":
        print(json.dumps(status(project, folder), indent=2))
    else:
        print(follow(project, folder, Path(__file__).resolve().parents[2], args.ancestor))
