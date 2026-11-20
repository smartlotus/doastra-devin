"""Build the next bounded FTE parity notebook after native archive acceptance."""

import argparse
import hashlib
import json
from pathlib import Path

import operate_a02_ci_publish as publisher
import operate_a02_native_runtime as runtime
import prepare_a02_fte_input as inputs
from a02_cloud_native import digest, write_json


RUN_ID = "ab_a_a02_fte_parity_20261110_001"
REF = "lotus30/doastra-ab-a-fte-parity-20261110-001"
BRIDGE = "research/skill_recovery/teacher_feature_bridge.py"
BRIDGE_PIN = "082cb0543a34b39b49fcb12b6c8c37656ff537bf3b2f2b401fffebad4bef09ec"


def notebook(spec):
    local = Path(__file__).parent
    project = runtime.PROJECT
    source_paths = {name: local / name for name in ("a02_fte_parity.py", "a02_cloud_native.py")}
    source_paths.update({"environment.py": project / "research/kaggle_adapter_20261024/environment.py",
                         "act_drive_transport.py": project / "research/act_cloud_first/drive_export.py",
                         BRIDGE: project / BRIDGE})
    if digest(source_paths[BRIDGE]) != BRIDGE_PIN:
        raise ValueError("Historical bridge source differs")
    if digest(source_paths["act_drive_transport.py"]) != runtime.original.TRANSPORT_SHA:
        raise ValueError("Pinned archive transport source differs")
    modules = {name: path.read_bytes() for name, path in source_paths.items()}
    cell = ("from pathlib import Path\nimport sys,tempfile\n"
            "with tempfile.TemporaryDirectory(prefix='ab-a-fte-src-') as folder:\n"
            "    root=Path(folder)\n"
            f"    modules={modules!r}\n"
            "    for name,body in modules.items():\n"
            "        path=root/name\n"
            "        path.parent.mkdir(parents=True,exist_ok=True)\n"
            "        path.write_bytes(body)\n"
            "    sys.path.insert(0,folder)\n"
            "    from a02_fte_parity import cloud_job\n"
            f"    cloud_job({spec!r},root)\n")
    compile(cell, REF, "exec")
    return ({"nbformat": 4, "nbformat_minor": 5,
             "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
             "cells": [{"cell_type": "code", "id": "ab-a-fte-serving-parity", "source": cell.splitlines(True),
                        "metadata": {}, "execution_count": None, "outputs": []}]},
            {name: hashlib.sha256(body).hexdigest() for name, body in modules.items()})


def freeze():
    folder = runtime.ROOT / RUN_ID
    if folder.exists():
        raise FileExistsError("Preserve and reconcile the existing FTE freeze")
    if any(path.exists() for path in (runtime.PROJECT / "STOP", runtime.original.REPORT / "STOP")):
        raise RuntimeError("STOP applies to the FTE parity workload")
    accepted = runtime.read(publisher.FOLDER / "ACCEPTANCE.json")
    drive = runtime.read(publisher.FOLDER / "AB_A_DRIVE_RECEIPT.json")
    cloud = runtime.read(inputs.VERIFY / inputs.VERIFY_FILE)
    source = runtime.read(publisher.FOLDER.parent / "AB_A_COMPUTE_RECEIPT.json")
    saved = runtime.read(publisher.FOLDER.parent / "SAVE_RESPONSE.json")
    run_id, slug = runtime.CASES[runtime.CURRENT_COMPUTE]
    expected = {"run_id": run_id, "ref": "lotus30/" + slug, "kernel_id": saved["kernelId"], "version": 1}
    if (publisher.FOLDER.parent.name != run_id or saved["versionNumber"] != expected["version"]
            or saved["ref"].removeprefix("/code/").lstrip("/") != expected["ref"]
            or any(accepted["compute"][key] != value for key, value in expected.items())
            or accepted["status"] != "A02_NON_RESET_TEACHER_QUERY_PASS_ENGINEERING_ONLY"
            or drive["uploaded"] != accepted["archive"] or drive["archive"] != source["archive"]
            or drive["status"] != "FULL_BYTE_SHA256_PASS"
            or cloud["status"] != "FTE_INPUT_CLOUD_BYTES_AND_WHEEL_SOURCES_VERIFIED"):
        raise ValueError("Native archival acceptance and FTE cloud input verification are required")
    spec = {"run_id": RUN_ID, "device": "cpu", "accepted_compute": accepted, "expected_compute": expected,
            "trace_manifest": drive["archive"]["files"], "head_manifest": cloud["manifest"],
            "teacher_manifest": {"bytes": 1918, "sha256": "6e281dd8aa3d46d9a39760df73890224f21c1c7efcd0c0e852319e438e695b16"},
            "environment_sha256": cloud["environment_sha256"],
            "runtime_sources": {**cloud["runtime_sources"], "research.skill_recovery.teacher_feature_bridge": BRIDGE_PIN},
            "versions": {"torch": "2.10.0+cu128", "torchvision": "0.25.0+cu128", "lerobot": "0.4.4", "fsspec": "2026.2.0"}}
    draft, sources = notebook(spec)
    folder.mkdir()
    write_json(folder / "notebook.ipynb", draft)
    output = {"status": "FTE_PARITY_PREPARED_NOT_SUBMITTED", "ref": REF, "spec": spec,
              "notebook": runtime.original.proof(folder / "notebook.ipynb"), "source_sha256": sources,
              "dataset_sources": [runtime.SOURCES[0], cloud["environment_ref"], cloud["dataset_ref"]],
              "kernel_sources": [accepted["compute"]["ref"] + "/1"], "enable_gpu": False, "enable_internet": False,
              "science_scope": {"conditioning_forwards": 8, "head_forwards": 16, "native_controls": 0,
                                "optimizer_steps": 0, "probe_seconds": 600},
              "launch_blocker": "Bind a full-byte Drive publisher for this distinct FTE archive before dispatch",
              "automatic_replay": False}
    write_json(folder / "FREEZE.json", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("check", "freeze"))
    args = parser.parse_args()
    result = {"source_sha256": notebook({})[1]} if args.operation == "check" else freeze()
    print(json.dumps(result, indent=2))
