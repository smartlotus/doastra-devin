"""Freeze eight training-root native A02 restore and STOP/resume qualification."""

import hashlib
import json
from pathlib import Path

import operate_a02_fte as fte
import operate_a02_native_runtime as runtime
from a02_cloud_native import digest, write_json


RUN_ID = "ab_a_a02_native_qualification_20261110_011"
REF = "lotus30/doastra-ab-a-native-qualification-20261110-011"
SPLIT_SHA = "07d4456aeab24700d4ab1ec0dd8373d6cf88df5083db9272d538ab88491f065b"
NATIVE_ENVIRONMENT = {"bytes": 34088960, "sha256": "6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378",
                      "manifest_sha256": "198c2e4592432598ceb3180917f39a653bd496988eebdf3abc1d1171103e3bc6"}
NATIVE_PACKET = {"bytes": 32409600, "sha256": "5cba33ae4118d741bd732335be5f6ea88a48045dc55852ef8c9928d3a774d863",
                 "manifest_sha256": "e617ac57f44c2df30f1897c9843d3fc0d2dbd1632e57e1bf17b327c9787b6237"}


def freeze():
    folder = runtime.ROOT / RUN_ID
    if folder.exists() and any(path.name != "PUBLISHER_SOURCE.json" and
                               not (path.name == "ci_publisher" and
                                    all(child.name == ".writer.lock" for child in path.iterdir()))
                               for path in folder.iterdir()):
        raise FileExistsError("Preserve the existing native qualification freeze")
    if runtime.read(fte.PUBLISH / "ACCEPTANCE.json")["status"] != "A02_FTE_SERVING_PARITY_PASS_ENGINEERING_ONLY":
        raise ValueError("FTE cloud acceptance is required")
    split = runtime.PROJECT / "runs/fte_bridge_20261007/FTE_SPLIT.json"
    if digest(split) != SPLIT_SHA:
        raise ValueError("Training split source differs")
    rows = [row for row in json.loads(split.read_bytes())["train"] if row["steps"] >= 32][:8]
    if len(rows) != 8 or len({row["reset_seed"] for row in rows}) != 8:
        raise ValueError("Eight distinct 32-step training roots are required")
    local = Path(__file__).parent
    paths = {"a02_native_qualification.py": local / "a02_native_qualification.py",
             "a02_cloud_native.py": local / "a02_cloud_native.py",
             "environment.py": runtime.PROJECT / "research/kaggle_adapter_20261024/environment.py",
             "act_drive_transport.py": runtime.PROJECT / "research/act_cloud_first/drive_export.py"}
    if digest(paths["act_drive_transport.py"]) != runtime.original.TRANSPORT_SHA:
        raise ValueError("Pinned Drive transport source differs")
    modules = {name: path.read_bytes() for name, path in paths.items()}
    spec = {"run_id": RUN_ID, "device": "cpu", "roots": rows,
            "native_environment": NATIVE_ENVIRONMENT, "native_packet": NATIVE_PACKET, "split_sha256": SPLIT_SHA,
            "environment_sha256": "008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c",
            "environment_ref": "lotus30/doastra-original-cp313-environment-20261024-v2/1",
            "native_dataset_ref": "lotus30/doastra-mx-native-environment-20261025-v1/1",
            "packet_dataset_ref": "lotus30/doastra-smol-native-qual-input-20261101-028/1",
            "versions": {"torch": "2.10.0+cu128", "torchvision": "0.25.0+cu128", "lerobot": "0.4.4", "fsspec": "2026.2.0"},
            "source_sha256": {name: hashlib.sha256(body).hexdigest() for name, body in modules.items()},
            "runtime_sources": {"a02_native_qualification": hashlib.sha256(modules["a02_native_qualification.py"]).hexdigest()},
            "controls": 512, "branches": 16, "controls_per_branch": 32, "stop_control": 16,
            "model_queries": 0, "optimizer_steps": 0, "automatic_replay": False}
    code = ("from pathlib import Path\nimport sys,tempfile\n"
            "with tempfile.TemporaryDirectory(prefix='ab-a-native-qual-src-') as folder:\n"
            "    root=Path(folder)\n"
            f"    modules={modules!r}\n"
            "    for name,body in modules.items():\n"
            "        (root/name).write_bytes(body)\n"
            "    sys.path.insert(0,folder)\n"
            "    from a02_native_qualification import cloud_job\n"
            f"    cloud_job({spec!r},root)\n")
    compile(code, REF, "exec")
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
                "cells": [{"cell_type": "code", "id": "ab-a-native-qualification", "source": code.splitlines(True),
                           "metadata": {}, "execution_count": None, "outputs": []}]}
    folder.mkdir(exist_ok=True)
    write_json(folder / "notebook.ipynb", notebook)
    value = {"status": "NATIVE_QUALIFICATION_FROZEN_NOT_SUBMITTED", "ref": REF, "spec": spec,
             "notebook": runtime.original.proof(folder / "notebook.ipynb"),
             "dataset_sources": [spec["environment_ref"], spec["native_dataset_ref"], spec["packet_dataset_ref"]],
             "kernel_sources": [], "enable_gpu": False, "enable_internet": True,
             "science_scope": {"native_controls": 512, "branches": 16, "roots": 8,
                                "controls_per_branch": 32, "native_restores": 1,
                                "model_queries": 0, "optimizer_steps": 0, "probe_seconds": 3300},
             "automatic_replay": False}
    write_json(folder / "FREEZE.json", value)
    return value


if __name__ == "__main__":
    print(json.dumps(freeze(), indent=2))
