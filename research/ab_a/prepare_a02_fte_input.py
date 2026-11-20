"""Preserve the small legacy FTE heads as a private cloud input, without inference."""

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile

import operate_a02_cloud as original
from a02_cloud_native import digest, write_json


ROOT = original.PROJECT
RUN = ROOT / ".runtime/ab_a_cloud/ab_a_fte_heads_20261110_001"
STAGE = RUN / "input"
REF = "lotus30/doastra-ab-a-fte-heads-20261110-001"
VERIFY = RUN / "cloud_verify"
VERIFY_REF = "lotus30/doastra-ab-a-fte-input-check-20261110-001"
ENV_REF = "lotus30/doastra-original-cp313-environment-20261024-v2/1"
ENV_SHA = "008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c"
VERIFY_FILE = "AB_A_FTE_INPUT_CHECK.json"
NAMES = ["features.json"] + [name for seed in (6101, 6102) for name in
    (f"head_{seed}.safetensors", f"head_config_{seed}.json", f"action_stats_{seed}.json")]


def prepare():
    if STAGE.exists():
        raise FileExistsError("Reconcile the existing FTE input packet")
    export_path = ROOT / "reports/standalone_fte_20261017/EXPORT.json"
    export = original.read(export_path)
    if export["source_teacher"] != "db77f7246d85489a0c47b699c0926f8bc0855b3b60faa68bbf4ff8a884bc6a14":
        raise ValueError("The original G05 teacher differs")
    sources = ROOT / "data/standalone_fte_20261017"
    for name in NAMES:
        if original.proof(sources / name) != export["files"][name]:
            raise ValueError("An original FTE head or metadata member differs")
    STAGE.mkdir(parents=True)
    for name in NAMES:
        # Initial legacy inputs already exist locally. Hardlinks avoid creating
        # another physical copy; subsequent encoder extraction stays in Kaggle.
        os.link(sources / name, STAGE / name)
    manifest = dict(schema="ab-a-fte-serving-input-v1", dataset_ref=REF, version=1,
        private=True, files={name: export["files"][name] for name in NAMES},
        export_manifest_sha256=digest(export_path),
        teacher=dict(ref="lotus30/doastra-ab-a-g05-teacher-input-20261107-001/2",
                     sha256=export["source_teacher"]),
        encoder=dict(derive_in_cloud_from="diffusion.rgb_encoder.*", local_encoder_uploaded=False,
                     historical_serialized_proof=export["files"]["encoder.safetensors"]),
        sources={name: digest(ROOT / name) for name in (
            "research/skill_recovery/teacher_feature_bridge.py", "research/standalone_fte_20261017.py")},
        model_input_admitted=False, scientific_calls=0, optimizer_steps=0, automatic_replay=False)
    write_json(STAGE / "AB_A_FTE_MANIFEST.json", manifest)
    write_json(STAGE / "dataset-metadata.json", dict(title="AB A FTE frozen heads 20261110 001",
        id=REF, licenses=[dict(name="CC0-1.0")], description="Private legacy input packet; no training or new model output."))
    write_json(RUN / "PREPARED.json", dict(dataset_ref=REF, files=len(NAMES),
        payload_bytes=sum(export["files"][name]["bytes"] for name in NAMES),
        manifest=original.proof(STAGE / "AB_A_FTE_MANIFEST.json"),
        large_artifacts_created=False, scientific_calls=0, automatic_replay=False))
    return original.read(RUN / "PREPARED.json")


def validate():
    prepared = original.read(RUN / "PREPARED.json")
    manifest_path = STAGE / "AB_A_FTE_MANIFEST.json"
    if prepared["manifest"] != original.proof(manifest_path):
        raise ValueError("The frozen FTE packet manifest changed")
    manifest = original.read(manifest_path)
    if set(path.name for path in STAGE.iterdir()) != set(NAMES) | {"AB_A_FTE_MANIFEST.json", "dataset-metadata.json"}:
        raise ValueError("Unexpected FTE packet member")
    for name in NAMES:
        if original.proof(STAGE / name) != manifest["files"][name]:
            raise ValueError("An FTE packet member changed")
    return prepared, manifest


def create(api):
    prepared, manifest = validate()
    marker = RUN / "CREATE_INTENT.json"
    if marker.exists():
        raise FileExistsError("Reconcile the same private dataset; never repeat create")
    write_json(marker, prepared)
    retry = api.with_retry
    old_temp = tempfile.tempdir
    upload_temp = RUN / "upload_temp"
    upload_temp.mkdir(exist_ok=True)
    tempfile.tempdir = str(upload_temp)
    def once(function, *args, **kwargs):
        return retry(function, max_retries=1) if getattr(function, "__name__", None) == "create_dataset" else retry(function, *args, **kwargs)
    api.with_retry = once
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            saved = api.dataset_create_new(str(STAGE), public=False, quiet=True,
                convert_to_csv=False, dir_mode="skip").to_dict()
        write_json(RUN / "CREATE_RESPONSE.json", saved)
    except Exception as error:
        write_json(RUN / "CREATE_ERROR.json", dict(error_type=type(error).__name__,
            status="UNKNOWN_RECONCILE_SAME_DATASET", automatic_replay=False))
        raise RuntimeError("FTE input upload requires same-dataset reconciliation") from None
    finally:
        api.with_retry = retry
        tempfile.tempdir = old_temp
    return dict(status="CREATE_RETURNED_REQUIRES_CLOUD_BYTE_VERIFICATION", dataset_ref=REF, automatic_replay=False)


def inspect(api):
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata, indexed_files
    prepared, manifest = validate()
    if metadata(api, REF) != dict(private=True, version=1):
        raise ValueError("The private FTE dataset version differs")
    actual = indexed_files(api, REF + "/1")
    expected = {name: row["bytes"] for name, row in manifest["files"].items()}
    expected["AB_A_FTE_MANIFEST.json"] = (STAGE / "AB_A_FTE_MANIFEST.json").stat().st_size
    if actual != expected:
        return dict(status="INDEX_PENDING_NOT_ADMITTED", indexed_files=len(actual), dataset_ref=REF + "/1")
    value = dict(status="PRIVATE_VERSION_AND_INDEX_VERIFIED_BYTES_PENDING_CLOUD_PROBE",
        dataset_ref=REF + "/1", files=actual, manifest=prepared["manifest"],
        cloud_byte_verification=False, model_input_admitted=False, scientific_calls=0, automatic_replay=False)
    path = RUN / "INDEX_READBACK.json"
    if not path.exists():
        write_json(path, value)
    return value


def cloud_check(spec):
    import hashlib
    import zipfile

    def checked(root, name, pin):
        path = root / name
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != pin["sha256"] or path.stat().st_size != pin["bytes"]:
            raise ValueError(f"Cloud member differs: {name}")
        return path

    inputs = Path("/kaggle/input")
    heads, = inputs.rglob("AB_A_FTE_MANIFEST.json")
    checked(heads.parent, heads.name, spec["manifest"])
    head_files = json.loads(heads.read_bytes())["files"]
    for name, pin in head_files.items():
        checked(heads.parent, name, pin)
    environments = [path for path in inputs.rglob("manifest.json")
                    if hashlib.sha256(path.read_bytes()).hexdigest() == spec["environment_sha256"]]
    env, = environments
    wheel, = [row for row in json.loads(env.read_bytes())["assets"]
              if row["relative_path"].startswith("wheels/lerobot-") and row["relative_path"].endswith(".whl")]
    path = checked(env.parent, wheel["relative_path"], {**wheel, "bytes": wheel["size_bytes"]})
    module_names = ("lerobot.policies.diffusion.modeling_diffusion", "lerobot.policies.utils", "lerobot.policies.factory")
    with zipfile.ZipFile(path) as package:
        sources = {name: hashlib.sha256(package.read(name.replace(".", "/") + ".py")).hexdigest()
                   for name in module_names}
    receipt = {**spec, "status": "FTE_INPUT_CLOUD_BYTES_AND_WHEEL_SOURCES_VERIFIED",
               "head_files": head_files, "lerobot_wheel": wheel, "runtime_sources": sources,
               "model_calls": 0, "native_controls": 0, "optimizer_steps": 0, "automatic_replay": False}
    with (Path("/kaggle/working") / "AB_A_FTE_INPUT_CHECK.json").open("x", encoding="utf8") as stream:
        json.dump(receipt, stream, indent=2)


def verify_notebook(spec):
    import inspect as python_inspect

    code = "from pathlib import Path\nimport json\n" + python_inspect.getsource(cloud_check) + f"\ncloud_check({spec!r})\n"
    compile(code, VERIFY_REF, "exec")
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
            "cells": [{"cell_type": "code", "id": "ab-a-fte-input-check", "source": code.splitlines(True),
                       "metadata": {}, "execution_count": None, "outputs": []}]}


def verify_launch(api):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    if VERIFY.exists():
        raise FileExistsError("Reconcile the existing exact FTE verification")
    if any(path.exists() for path in (ROOT / "STOP", original.REPORT / "STOP", RUN / "STOP")):
        raise RuntimeError("STOP applies to FTE input verification")
    indexed = inspect(api)
    if indexed["status"] != "PRIVATE_VERSION_AND_INDEX_VERIFIED_BYTES_PENDING_CLOUD_PROBE":
        raise ValueError("The exact private FTE dataset index is required")
    if metadata(api, ENV_REF.rsplit("/", 1)[0]) != {"private": True, "version": 1}:
        raise ValueError("The original environment dataset changed")
    targeted_absence(api, VERIFY_REF, {"ref": "lotus30/doastra-ab-a-a02-envcheck-20261110-002"})
    spec = {"dataset_ref": REF + "/1", "manifest": indexed["manifest"], "environment_ref": ENV_REF,
            "environment_sha256": ENV_SHA}
    notebook = verify_notebook(spec)
    VERIFY.mkdir()
    write_json(VERIFY / "notebook.ipynb", notebook)
    write_json(VERIFY / "SAVE_ATTEMPT.json", {**spec, "ref": VERIFY_REF, "version": 1, "automatic_replay": False})
    req = ApiSaveKernelRequest()
    req.slug, req.new_title, req.text = VERIFY_REF, VERIFY_REF.split("/")[1], json.dumps(notebook)
    req.kernel_type, req.language, req.is_private = "notebook", "python", True
    req.enable_gpu, req.enable_tpu, req.enable_internet = False, False, False
    req.dataset_data_sources = [REF + "/1", ENV_REF]
    req.session_timeout_seconds = 600
    req.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(req).to_dict()
    write_json(VERIFY / "SAVE_RESPONSE.json", saved)
    if (saved["versionNumber"], saved["ref"].removeprefix("/code/")) != (1, VERIFY_REF):
        raise ValueError("Unexpected Save response; reconcile the same FTE verifier")
    return saved


def verify_observe(api):
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest)
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from operate_a02_native_runtime import query

    saved = original.read(VERIFY / "SAVE_RESPONSE.json")
    intent = original.read(VERIFY / "SAVE_ATTEMPT.json")
    slug = VERIFY_REF.split("/")[1]
    current = sdk_read(api, "get_kernel", query(ApiGetKernelRequest, slug))
    meta = current.metadata
    if ((meta.id, meta.ref, meta.current_version_number) != (saved["kernelId"], VERIFY_REF, 1)
            or not meta.is_private or meta.enable_gpu or meta.enable_internet
            or original.code_cells(json.loads(current.blob.source)) !=
            original.code_cells(original.read(VERIFY / "notebook.ipynb"))):
        raise ValueError("The FTE verifier provider identity differs")
    status = sdk_read(api, "get_kernel_session_status", query(ApiGetKernelSessionStatusRequest, slug)).status.name
    identity = {"ref": VERIFY_REF, "version": 1, "kernel_id": meta.id, "provider_status": status,
                "automatic_replay": False}
    if status != "COMPLETE":
        return identity
    request = query(ApiListKernelSessionOutputRequest, slug)
    request.page_size = 20
    with api.build_kaggle_client() as client:
        files = client.kernels.kernels_api_client.list_kernel_session_output(request)
    if files.next_page_token:
        raise ValueError("Unexpected FTE verifier output inventory")
    item, = [row for row in files.files or [] if row.file_name == VERIFY_FILE]
    result = json.loads(original.read_compact(item.url))
    if (any(result[key] != intent[key] for key in ("manifest", "dataset_ref", "environment_ref", "environment_sha256"))
            or result["status"] != "FTE_INPUT_CLOUD_BYTES_AND_WHEEL_SOURCES_VERIFIED"
            or result["head_files"] != validate()[1]["files"] or result["automatic_replay"] is not False
            or [result[key] for key in ("model_calls", "native_controls", "optimizer_steps")] != [0, 0, 0]):
        raise ValueError("The FTE verifier receipt differs from the frozen input")
    result.update(identity=identity)
    path = VERIFY / VERIFY_FILE
    if path.exists() and original.read(path) != result:
        raise ValueError("The exact FTE verifier receipt changed")
    if not path.exists():
        write_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "create", "inspect", "verify-launch", "verify-observe"))
    args = parser.parse_args()
    if args.operation == "prepare":
        value = prepare()
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api
        operations = {"create": create, "inspect": inspect, "verify-launch": verify_launch, "verify-observe": verify_observe}
        value = operations[args.operation](authenticated_api())
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(f"FTE input preparation stopped: {type(error).__name__}; preserve existing intent") from None
