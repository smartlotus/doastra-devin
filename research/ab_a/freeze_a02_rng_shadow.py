"""Freeze five original G05 RNG/shadow queries after durable FTE acceptance."""

import hashlib
from pathlib import Path

import operate_a02_fte as fte
import operate_a02_native_runtime as runtime
from a02_cloud_native import digest, write_json
from a02_rng_shadow import ORDER, SEEDS


RUN_ID = "ab_a_a02_rng_shadow_20261110_001"
REF = "lotus30/doastra-ab-a-rng-shadow-20261110-001"


def freeze():
    folder = runtime.ROOT / RUN_ID
    if folder.exists():
        raise FileExistsError("Preserve the original RNG/shadow freeze")
    accepted = runtime.read(fte.PUBLISH / "ACCEPTANCE.json")
    if (accepted["status"] != "A02_FTE_SERVING_PARITY_PASS_ENGINEERING_ONLY"
            or accepted["archive"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or accepted["compute"]["kernel_id"] != 144306500):
        raise ValueError("The exact FTE cloud archive must be fully accepted")
    previous = fte.freeze()
    spec = {key: value for key, value in previous["spec"].items() if key != "head_manifest"}
    spec.update(run_id=RUN_ID, device="cuda:0", seeds=SEEDS, query_order=list(ORDER), query_cap=5,
                runtime_sources={name: sha for name, sha in spec["runtime_sources"].items() if name.startswith("lerobot.")})
    local = Path(__file__).parent
    paths = {name: local / name for name in ("a02_rng_shadow.py", "a02_fte_parity.py", "a02_cloud_native.py")}
    paths.update({"environment.py": runtime.PROJECT / "research/kaggle_adapter_20261024/environment.py",
                  "act_drive_transport.py": runtime.PROJECT / "research/act_cloud_first/drive_export.py"})
    if digest(paths["act_drive_transport.py"]) != runtime.original.TRANSPORT_SHA:
        raise ValueError("The verified archive transport source differs")
    modules = {name: path.read_bytes() for name, path in paths.items()}
    code = ("from pathlib import Path\nimport sys,tempfile\n"
            "with tempfile.TemporaryDirectory(prefix='ab-a-rng-src-') as folder:\n"
            "    root=Path(folder)\n"
            f"    modules={modules!r}\n"
            "    for name,body in modules.items():\n"
            "        (root/name).write_bytes(body)\n"
            "    sys.path.insert(0,folder)\n"
            "    from a02_rng_shadow import cloud_job\n"
            f"    cloud_job({spec!r},root)\n")
    compile(code, REF, "exec")
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
                "cells": [{"cell_type": "code", "id": "ab-a-rng-shadow", "source": code.splitlines(True),
                           "metadata": {}, "execution_count": None, "outputs": []}]}
    folder.mkdir()
    write_json(folder / "notebook.ipynb", notebook)
    value = dict(ref=REF, spec=spec, notebook=runtime.original.proof(folder / "notebook.ipynb"),
                 source_sha256={name: hashlib.sha256(body).hexdigest() for name, body in modules.items()},
                 dataset_sources=previous["dataset_sources"][:2], kernel_sources=previous["kernel_sources"],
                 enable_gpu=True, enable_internet=False, automatic_replay=False,
                 fte_acceptance=runtime.original.proof(fte.PUBLISH / "ACCEPTANCE.json"),
                 science_scope={"model_queries": 5, "active_queries": 4, "shadow_queries": 1,
                                "conditioning_forwards": 1, "native_controls": 0, "optimizer_steps": 0,
                                "probe_seconds": 600}, status="RNG_SHADOW_FROZEN_NOT_SUBMITTED")
    write_json(folder / "FREEZE.json", value)
    return value


if __name__ == "__main__":
    import json
    print(json.dumps(freeze(), indent=2))
