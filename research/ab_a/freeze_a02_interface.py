"""Freeze the bounded A controller qualification using accepted cloud inputs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import operate_a02_native_runtime as runtime
from a02_cloud_native import digest, write_json

ATTEMPT = os.environ.get("AB_A_INTERFACE_ATTEMPT", "001")
if ATTEMPT not in {"001", "002"}:
    raise ValueError("Unknown A02 interface attempt")
RUN_ID = f"ab_a_a02_interface_20261111_{ATTEMPT}"
REF = f"lotus30/doastra-ab-a-interface-20261111-{ATTEMPT}"
FOLDER = runtime.ROOT / RUN_ID
SPLIT_SHA = "07d4456aeab24700d4ab1ec0dd8373d6cf88df5083db9272d538ab88491f065b"
PROCESSORS = ("config.json", "policy_preprocessor.json", "policy_postprocessor.json",
              "policy_preprocessor_step_3_normalizer_processor.safetensors",
              "policy_postprocessor_step_0_unnormalizer_processor.safetensors")


def source_modules():
    local = Path(__file__).parent
    paths = {"ab_a/" + name: local / name for name in
             ("__init__.py", "native_interface.py", "interface.py", "bank.py", "ledger.py", "gate.py", "proposals.py")}
    paths.update({name: local / name for name in
                  ("a02_interface_cloud.py", "a02_cloud_runtime.py", "a02_cloud_native.py")})
    shared = runtime.PROJECT / ".runtime/ops_ab_b/research/ab_b"
    paths.update({"_shared/" + name: shared / name for name in
                  ("native_state.py", "native_policy.py", "serving.py")})
    modules = {name: path.read_bytes() for name, path in paths.items()}
    modules["_shared/__init__.py"] = b"# Frozen shared native adapters; no B state ownership.\n"
    for name, body in modules.items():
        compile(body, name, "exec")
    return modules


def input_spec():
    project, root = runtime.PROJECT, runtime.ROOT
    native = runtime.read(root / "ab_a_a02_native_20261110_006/SAVE_ATTEMPT.json")
    fte = runtime.read(root / "ab_a_a02_fte_parity_20261110_001/ci_publisher/AB_A_DRIVE_RECEIPT.json")
    rng = runtime.read(root / "ab_a_a02_rng_shadow_20261110_001/ci_publisher/ACCEPTANCE.json")
    if (fte["status"] != "FULL_BYTE_SHA256_PASS" or
            fte["uploaded"]["provider_readback"] != "FULL_BYTE_SHA256_PASS" or
            rng["status"] != "A02_RNG_SHADOW_PASS_ENGINEERING_ONLY"):
        raise ValueError("Accepted FTE and RNG evidence is required")
    split = project / "runs/fte_bridge_20261007/FTE_SPLIT.json"
    if digest(split) != SPLIT_SHA:
        raise ValueError("Training split differs")
    roots = [row for row in runtime.read(split)["train"] if row["steps"] >= 32][:8]
    if [(row["reset_seed"], row["condition"]) for row in roots] != [
            (46005, "home"), (46010, "home"), (46020, "home"), (46025, "home"),
            (46030, "home"), (46001, "target_x_m020"), (46011, "target_x_m020"), (46016, "target_x_m020")]:
        raise ValueError("Frozen engineering root order differs")
    teacher = runtime.read(runtime.TASK / "reports/ab_a/A02/DRIVE_ARCHIVE_TEACHER_001.json")
    teacher_files = {Path(row["archive_name"]).name: {key: row[key] for key in ("bytes", "sha256")}
                     for row in teacher["manifest"]["files"]}
    if (teacher["uploaded"]["provider_readback"] != "FULL_BYTE_SHA256_PASS" or
            teacher_files["model.safetensors"]["sha256"] != native["spec"]["teacher_sha256"]):
        raise ValueError("Durable teacher input identity differs")
    processors = {name: teacher_files[name] for name in PROCESSORS}
    encoder, = [row for row in fte["archive"]["files"] if row["name"] == "encoder.safetensors"]
    processors["encoder.safetensors"] = {key: encoder[key] for key in ("bytes", "sha256")}
    head_path = root / "ab_a_fte_heads_20261110_001/input/AB_A_FTE_MANIFEST.json"
    heads = runtime.read(head_path)
    correction = runtime.read(runtime.TASK / "reports/ab_a/A02/NATIVE_CONTROL_ACCOUNTING_CORRECTION_001.json")
    if correction["total_completed_controls"] != 64 or len(correction["runs"]) != 4:
        raise ValueError("Prior failed-control accounting differs")
    for row in correction["runs"]:
        path = project / row["audit"]
        if digest(path) != row["audit_sha256"] or row["completed_controls"] != 16:
            raise ValueError("Prior control checkpoint evidence differs")
    spec = dict(run_id=RUN_ID, device="cpu", roots=roots, split_sha256=SPLIT_SHA, initial_controls=67,
        runtime=native["spec"], input_archive=fte["archive"],
        heads_manifest=dict(bytes=head_path.stat().st_size, sha256=digest(head_path)),
        processor_pins=processors, head_pins=heads["files"],
        prior_control_evidence=correction,
        additional_prior_components={"native_005": 1, "native_006": 1, "local_continuation_001": 1},
        limits=dict(initial_controls=67, controls=512, new_controls=445, planned_new_controls=440,
                    physics_steps=25600, resets=8, restores=17, renders=500,
                    active_queries=432, shadow_queries=216, optimizer_updates=0),
        branch_controls=27, adoption_period=8, stop_case=0, stop_copy=1, stop_branch_control=13,
        capture_xy_m=[.25, 0.0], action_bounds_m=[[.075, -.17], [.39, .17]],
        active_rng_seed=9281, shadow_rng_seed=9381,
        evidence_cap_bytes=128 * 1024**2, min_free_bytes=12 * 1024**3, active_seconds=3300,
        replay_scope="FULL_NATIVE_CUTS_AND_CONTROLLER_WITH_PER_CONTROL_HASHES",
        automatic_replay=False, optimizer_updates=0, a03_open=False)
    if ATTEMPT == "002":
        previous = root / "ab_a_a02_interface_20261111_001"
        terminal = runtime.read(previous / "READBACK.json")
        outcome = runtime.read(previous / "AB_A_INTERFACE_RESULT.json")
        archive = runtime.read(previous / "ci_publisher/ACCEPTANCE.json")
        if (terminal["kernel_id"] != 144433277 or terminal["version"] != 1
                or terminal["provider_status"] != "COMPLETE" or outcome["status"] != "CODE_NOT_QUALIFIED"
                or outcome["failure"]["stage"] != "inputs" or "counts" in outcome
                or archive["archive"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"
                or archive["result"] != outcome):
            raise ValueError("Prior input failure must be durably closed before a revised attempt")
        spec["prior_interface_attempt"] = dict(kernel_id=144433277, version=1, completed_controls=0,
            stage="inputs", result_sha256=digest(previous / "AB_A_INTERFACE_RESULT.json"),
            archive=archive["archive"])
    return spec


def notebook(spec, modules):
    cell = ("from pathlib import Path\nimport sys,tempfile\n"
            "with tempfile.TemporaryDirectory(prefix='ab-a-interface-src-') as folder:\n"
            "    root=Path(folder)\n"
            f"    modules={modules!r}\n"
            "    for name,body in modules.items():\n"
            "        path=root/name\n"
            "        path.parent.mkdir(parents=True,exist_ok=True)\n"
            "        path.write_bytes(body)\n"
            "    sys.path.insert(0,folder)\n"
            "    from a02_interface_cloud import cloud_job\n"
            f"    cloud_job({spec!r},root)\n")
    compile(cell, REF, "exec")
    return dict(nbformat=4, nbformat_minor=5,
        metadata={"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
        cells=[dict(cell_type="code", id="ab-a-interface-qualification", source=cell.splitlines(True),
                    metadata={}, execution_count=None, outputs=[])])


def freeze():
    if FOLDER.exists():
        raise FileExistsError("Reconcile the existing interface run; never rewrite or replay")
    if any(path.exists() for path in (runtime.PROJECT / "STOP", runtime.original.REPORT / "STOP")):
        raise RuntimeError("STOP applies to this qualification")
    modules = source_modules()
    spec = input_spec()
    spec["modules"] = {name: hashlib.sha256(body).hexdigest() for name, body in modules.items()}
    spec["binding"] = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    value = notebook(spec, modules)
    FOLDER.mkdir()
    write_json(FOLDER / "notebook.ipynb", value)
    result = dict(status="A02_INTERFACE_FROZEN_NOT_SUBMITTED", ref=REF, spec=spec,
        notebook=runtime.original.proof(FOLDER / "notebook.ipynb"),
        dataset_sources=runtime.SOURCES + ["lotus30/doastra-ab-a-fte-heads-20261110-001/1"],
        kernel_sources=["lotus30/doastra-ab-a-fte-parity-20261110-001/1"],
        enable_gpu=False, enable_internet=True,
        authorization="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016", automatic_replay=False)
    write_json(FOLDER / "FREEZE.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(freeze(), indent=2))
