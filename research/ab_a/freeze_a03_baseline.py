"""Freeze six baseline schedules on an already exposed training root."""
import hashlib
import json
import os
from pathlib import Path

import operate_a02_native_runtime as runtime
from a02_cloud_native import digest, write_json
from freeze_a02_interface import source_modules

ATTEMPT = os.environ.get("AB_A_BASELINE_ATTEMPT", "001")
if ATTEMPT not in {"001", "002", "003", "004"}:
    raise ValueError("Unknown A03 baseline attempt")
RUN_ID = f"ab_a_a03_baseline_20261111_{ATTEMPT}"
REF = f"lotus30/doastra-ab-a-baseline-20261111-{ATTEMPT}"
FOLDER = runtime.ROOT / RUN_ID
ARMS = ["H6", "H1", "TE", "RDE", "PACE", "H6_shadow"]
PACE_PINS = {"core.py": "2681dc9221ae41852cbfb1bde20bea869e111e32d72e2bab3996777593b0e56e",
             "calibration.py": "930fa22b1621bef85ac22a5f1f628503eabebda59e6d72504190134298dcca33"}


def prepare():
    parent = runtime.ROOT / "ab_a_a02_interface_20261111_002"
    accepted = runtime.read(parent / "ci_publisher/ACCEPTANCE.json")
    frozen = runtime.read(parent / "FREEZE.json")
    if (accepted["status"] != "A02_NATIVE_INTERFACE_PASS_ENGINEERING_ONLY" or
            accepted["archive"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"):
        raise ValueError("Native A02 acceptance is required")
    previous = frozen["spec"]
    local = Path(__file__).parent
    modules = source_modules()
    for name in ("a03_baseline_cloud.py",):
        modules[name] = (local / name).read_bytes()
    for name in ("a03_baseline_qualification.py", "execution_arms.py", "random_delay.py", "pace_pusht.py"):
        modules["ab_a/" + name] = (local / name).read_bytes()
    pace = runtime.PROJECT / "reports/ab_shared/novelty/sources/pace_5d0f4a92/pace/src/pace"
    modules["_pace/__init__.py"] = b"# Pinned author PACE implementation.\n"
    for name, expected in PACE_PINS.items():
        if digest(pace / name) != expected:
            raise ValueError("Pinned PACE author source changed")
        modules["_pace/" + name] = (pace / name).read_bytes()
    manifest_path = runtime.TASK / "reports/ab_a/A03/PACE_TRAIN_INPUTS_001.json"
    material = runtime.read(manifest_path)
    if material["split_sha256"] != previous["split_sha256"] or len(material["episodes"]) != 24:
        raise ValueError("PACE calibration must use the existing24-episode train split")
    episodes = []
    for row in material["episodes"]:
        path = runtime.PROJECT / row["path"]
        if row["split"] != "train" or path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError("Historical training command identity differs")
        name = row["episode_id"] + ".npy"
        modules["calibration_inputs/" + name] = path.read_bytes()
        episodes.append({key: row[key] for key in ("episode_id", "split", "bytes", "sha256", "steps")} |
                        dict(file=name, stored_rows=row["stored_rows"]))
    for name, body in modules.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    spec = {key: previous[key] for key in ("runtime", "input_archive", "heads_manifest", "processor_pins", "head_pins")}
    spec.update(run_id=RUN_ID, device="cpu", initial_controls=0, active_seconds=1800,
        branch_controls=24, reset_seed=46005, condition="home", heads=[6101, 6102], arms=ARMS,
        roots=[dict(reset_seed=46005, condition="home", split="train", exposure="ENGINEERING_EXPOSED")],
        policy_seed=93001, shadow_seed=94001, lag_seed=95001,
        action_bounds_m=[[.075, -.17], [.39, .17]],
        limits=dict(initial_controls=0, controls=288, new_controls=288, physics_steps=14400,
                    resets=12, renders=300, restores=0, active_queries=288, shadow_queries=48,
                    optimizer_updates=0),
        evidence_cap_bytes=128 * 1024**2, min_free_bytes=12 * 1024**3,
        calibration_manifest=dict(source_manifest_sha256=digest(manifest_path), episodes=episodes,
            config=material["calibration"], code_sha256=PACE_PINS),
        accepted_a02=dict(kernel_id=144438426, version=1, archive=accepted["archive"]),
        replay_scope="NUMERIC_AND_FEATURES_ONLY", automatic_replay=False, a03_open=False)
    if ATTEMPT in {"002", "003", "004"}:
        previous_run = runtime.ROOT / "ab_a_a03_baseline_20261111_001"
        closed = runtime.read(previous_run / "ci_publisher/ACCEPTANCE.json")
        outcome = closed["result"]
        if (closed["archive"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"
                or outcome["status"] != "CODE_NOT_QUALIFIED" or "counts" in outcome
                or outcome["worker_failure"]["error"] != "No module named 'scipy'"):
            raise ValueError("Close the exact dependency failure before a revised baseline attempt")
        spec["prior_attempt"] = dict(run_id=outcome["run_id"], completed_controls=0,
                                     model_queries=0, archive=closed["archive"])
        spec["scipy_wheel"] = dict(version="1.16.3", numpy_version="2.2.6",
            source="https://pypi.org/pypi/scipy/1.16.3/json",
            name="scipy-1.16.3-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
            bytes=35697297, sha256="7dc1360c06535ea6116a2220f760ae572db9f661aba2d88074fe30ec2aa1ff88",
            url="https://files.pythonhosted.org/packages/21/f6/4bfb5695d8941e5c570a04d9fcd0d36bce7511b7d78e6e75c8f9791f82d0/scipy-1.16.3-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl")
    if ATTEMPT in {"003", "004"}:
        cpu = runtime.read(runtime.ROOT / "ab_a_a03_baseline_20261111_002/ci_publisher/ACCEPTANCE.json")
        if cpu["status"] != "A03_BASELINE_QUALIFICATION_PASS_ENGINEERING_ONLY":
            raise ValueError("Accepted CPU baseline qualification is required")
        spec.update(device="cuda:0", render_vendor="NVIDIA",
            question="Can the six frozen baseline schedules retain H6 shadow identity with GPU inference and NVIDIA rendering within the original A03 time budget?",
            cpu_baseline_archive=cpu["archive"])
    if ATTEMPT == "004":
        previous_gpu = runtime.read(runtime.ROOT / "ab_a_a03_baseline_20261111_003/ci_publisher/ACCEPTANCE.json")
        if (previous_gpu["archive"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"
                or previous_gpu["result"]["counts"]["counts"]["controls"] != 144
                or previous_gpu["result"]["worker_failure"]["error"] != 'H6 shadow polluted active native trace for FTE6101'):
            raise ValueError("Close the exact NVIDIA failure before renderer qualification")
        spec.update(render_settings=dict(offsamples=0, dither=False, multisample=False, finish=True),
                    previous_gpu_archive=previous_gpu["archive"], prior_gpu_controls=144,
                    question="Does an explicit NVIDIA rendering revision with multisampling and dithering disabled produce exact H6 shadow trajectories?")
    spec["modules"] = {name: hashlib.sha256(body).hexdigest() for name, body in modules.items()}
    spec["binding"] = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return spec, modules


def freeze():
    if FOLDER.exists():
        raise FileExistsError("Reconcile the same baseline run")
    if any(path.exists() for path in (runtime.PROJECT / "STOP", runtime.original.REPORT / "STOP")):
        raise RuntimeError("STOP applies to baseline qualification")
    spec, modules = prepare()
    cell = ("from pathlib import Path\nimport sys,tempfile\n"
            "with tempfile.TemporaryDirectory(prefix='ab-a-baseline-src-') as directory:\n"
            "    root=Path(directory)\n"
            f"    modules={modules!r}\n"
            "    for name,body in modules.items():\n"
            "        path=root/name\n"
            "        path.parent.mkdir(parents=True,exist_ok=True)\n"
            "        path.write_bytes(body)\n"
            "    sys.path.insert(0,directory)\n"
            "    from a03_baseline_cloud import cloud_job\n"
            f"    cloud_job({spec!r},root)\n")
    compile(cell, REF, "exec")
    notebook = dict(nbformat=4, nbformat_minor=5,
        metadata={"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
        cells=[dict(cell_type="code", id="baseline-qualification", source=cell.splitlines(True),
                    metadata={}, execution_count=None, outputs=[])])
    FOLDER.mkdir()
    write_json(FOLDER / "notebook.ipynb", notebook)
    value = dict(status="A03_BASELINE_FROZEN_NOT_SUBMITTED", ref=REF, spec=spec,
        notebook=runtime.original.proof(FOLDER / "notebook.ipynb"), enable_gpu=spec["device"] == "cuda:0", enable_internet=True,
        dataset_sources=frozen_sources(), kernel_sources=["lotus30/doastra-ab-a-fte-parity-20261110-001/1"],
        automatic_replay=False, authorization="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016")
    write_json(FOLDER / "FREEZE.json", value)
    return value


def frozen_sources():
    return runtime.SOURCES + ["lotus30/doastra-ab-a-fte-heads-20261110-001/1"]


if __name__ == "__main__":
    print(json.dumps(freeze(), indent=2))
