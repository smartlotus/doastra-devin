"""Stage byte-pinned historical episodes for one private bottleneck input version."""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile


REF = "lotus30/doastra-ab-b-bottleneck-input-20261111-001"
RUNTIME = Path(".runtime/ab_b_local_20261110/bottleneck_inputs_001")


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def proof(path):
    with path.open("rb") as stream:
        return dict(bytes=path.stat().st_size, sha256=file_digest(stream, "sha256").hexdigest())


def prepare(project):
    audit_path = project / ".runtime/ops_ab_b_b02a/reports/ab_b/B02a/BOTTLENECK_INPUT_BYTES_001.json"
    audit = read(audit_path)
    if audit["status"] != "HISTORICAL_RGB_INPUT_BYTES_VERIFIED":
        raise ValueError("historical RGB byte audit is required")
    folder = project / RUNTIME
    folder.mkdir(exist_ok=False)
    staging = folder / "staging"
    staging.mkdir()
    rows = []
    for row in audit["episodes"]:
        original = (project / row["relative_material"] / "episode.npz").resolve(strict=True)
        if not original.is_relative_to(project) or proof(original) != row["source_episode"]:
            raise ValueError("original historical episode changed")
        name = row["ancestor"] + ".npz"
        os.link(original, staging / name)
        rows.append(dict(ancestor=row["ancestor"], partition=row["partition"], reset_seed=row["reset_seed"],
                         steps=row["steps"], h6_windows=row["h6_windows"], file=name,
                         **row["source_episode"], selected_frame_indices=row["selected_frame_indices"],
                         selected_cameras=row["selected_cameras"],
                         executed_h6_label_sha256=row["executed_h6_label_sha256"]))
    stats_path = project / audit["action_stats"]["path"]
    if proof(stats_path) != {key: audit["action_stats"][key] for key in ("bytes", "sha256")}:
        raise ValueError("historical training action statistics changed")
    (staging / "ACTION_STATS.json").write_bytes(stats_path.read_bytes())
    manifest = dict(schema="ab-b-bottleneck-input-v1", dataset_ref=REF, version=1, private=True,
                    source_audit=proof(audit_path), episodes=rows, counts=audit["counts"],
                    action_stats=proof(staging / "ACTION_STATS.json"),
                    learner_fields=["cam_top", "cam_side", "joint_state", "action_xy"],
                    privileged_original_fields="Excluded from learner tensors and preserved only as original source bytes.",
                    automatic_replay=False)
    write(staging / "AB_B_BOTTLENECK_INPUT.json", manifest)
    write(staging / "dataset-metadata.json", dict(title=REF.split("/")[1], id=REF,
                                                 licenses=[dict(name="CC0-1.0")]))
    packet = {p.name: proof(p) for p in staging.iterdir() if p.name != "dataset-metadata.json"}
    result = dict(status="BOTTLENECK_INPUT_STAGED", dataset_ref=REF, files=packet,
                  local_source_bytes_duplicated=0, hardlinks=len(rows), scientific_calls=0)
    write(folder / "STAGING.json", result)
    return result


def create(project):
    from research.kaggle_adapter_20261024.account import authenticated_api

    folder = project / RUNTIME
    staged = read(folder / "STAGING.json")
    if (folder / "CREATE_INTENT.json").exists():
        raise RuntimeError("Reconcile the existing dataset create intent before any mutation")
    for name, pin in staged["files"].items():
        if proof(folder / "staging" / name) != pin:
            raise ValueError("immutable staged dataset changed")
    api = authenticated_api()
    write(folder / "CREATE_INTENT.json", dict(dataset_ref=REF, private=True, version=1,
                                              files=staged["files"], automatic_replay=False,
                                              observed_utc=datetime.now(timezone.utc).isoformat()))
    private_temp = folder / "temporary"
    private_temp.mkdir()
    old_temp, original_retry = tempfile.tempdir, api.with_retry
    tempfile.tempdir = str(private_temp.resolve())

    def retry_policy(function, *args, **kwargs):
        if getattr(function, "__name__", None) == "create_dataset":
            return original_retry(function, max_retries=1)
        return original_retry(function, *args, **kwargs)

    api.with_retry = retry_policy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            response = api.dataset_create_new(str((folder / "staging").resolve()), public=False,
                                              quiet=True, convert_to_csv=False, dir_mode="skip").to_dict()
        write(folder / "CREATE_RESPONSE.json", response)
    except Exception as error:
        write(folder / "CREATE_ERROR.json", dict(error_type=type(error).__name__, automatic_replay=False))
        raise RuntimeError(f"Dataset create requires same-identity reconciliation ({type(error).__name__})") from None
    finally:
        api.with_retry, tempfile.tempdir = original_retry, old_temp
    return dict(status="CREATE_RETURNED_UNVERIFIED", dataset_ref=REF, automatic_replay=False)


def observe(project):
    from research.b1_remaining_kaggle_20261025.dataset_transport import indexed_files, metadata
    from research.kaggle_adapter_20261024.account import authenticated_api

    folder = project / RUNTIME
    intent = read(folder / "CREATE_INTENT.json")
    api = authenticated_api()
    if metadata(api, REF) != dict(private=True, version=1):
        raise ValueError("exact private historical input version is unavailable")
    actual = indexed_files(api, REF + "/1")
    expected = {name: pin["bytes"] for name, pin in intent["files"].items()}
    if actual != expected:
        return dict(status="PRIVATE_INPUT_INDEX_PENDING", files=len(actual), automatic_replay=False)
    receipt = dict(status="PRIVATE_INPUT_VERSION1_INDEX_VERIFIED", dataset_ref=REF + "/1", files=intent["files"],
                   private=True, new_controls=0, model_calls=0, cloud_byte_verification="PENDING_MOUNTED_READBACK")
    write(folder / "INDEX_VERIFIED.json", receipt)
    return dict(status=receipt["status"], dataset_ref=receipt["dataset_ref"], files=len(actual))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "create", "observe"))
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)
    import sys
    sys.path.insert(0, str(project))
    result = {"prepare": prepare, "create": create, "observe": observe}[args.action](project)
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, indent=2))
