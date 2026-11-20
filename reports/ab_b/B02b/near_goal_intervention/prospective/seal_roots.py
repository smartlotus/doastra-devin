"""Seal the predeclared prospective roots with the qualified local WSL reset path."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from seal_roots_worker import physical_digest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
B_FOLDER = HERE.parents[1]
RUNTIME = ROOT / ".runtime/ab_b_local_20261110"
NATIVE = RUNTIME / "local_visual_reset_qualification_001"
TARGET = RUNTIME / "near_goal_prospective_root_seal_001"
A_WORK = ROOT / ".runtime/ab_a_next_20261112"
A_PLAN = A_WORK / "plans/20261112_ab_a_next"
HELPERS = A_WORK / "research/ab_a_next"
PILOT = ROOT / ".runtime/ops_recovery_plan_20261118/plans/20261118_recovery_execution/prospective_pilot_v1/PILOT_CONTRACT_001.md"
PILOT_SHA = "28b33e912dd479e8a2ec111d8240e749704d98ba9fdbe11a026b6ed359007920"
ACT_SHA = "eb8a581f884ffc46fd17104bb66052d80c517e24bbf8c0a4d0c7a9513eb91af0"
ACT_UNKNOWN = ("2036103200/home/24_7101", "2036103204/home/24_7101")
MISSING = ("ACT 96 original root-condition transforms in the same physical namespace",
           "Historical A/B registered roots whose physical hashes use an unbridged namespace",
           "Complete ancestor and distinct demonstration cohort provenance for confirmation")


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def proof(path):
    data = path.read_bytes()
    return dict(bytes=len(data), sha256=sha256(data).hexdigest())


def wsl(path):
    path = path.resolve(strict=True)
    assert path.is_relative_to(ROOT) and path.drive.upper() == "C:"
    return "/mnt/c/" + path.as_posix()[3:]


def inputs():
    assert proof(PILOT)["sha256"] == PILOT_SHA
    b_path = B_FOLDER / "matched_recovery_fit_cpu/formal_cloud/CONTRACT_FROZEN.json"
    b = read(b_path)
    a_path = A_PLAN / "A2_SCOPED_PILOT_PROTOCOL_001.json"
    a = read(a_path)
    a_candidates = A_WORK / "reports/ab_a_next/scoped_candidate_cloud_001/PRECHECK.jsonl"
    a_rows = [json.loads(line) for line in a_candidates.read_bytes().splitlines()]
    assert len(a_rows) == len({row["reset_seed"] for row in a_rows}) == len({row["native_vector_sha256"] for row in a_rows}) == 320
    a_index = {row["id"]: row for row in a_rows}
    for row in a["roots"]:
        prior = a_index[row["root_id"]]
        assert (row["reset_seed"], row["native_vector_sha256"]) == (prior["reset_seed"], prior["native_vector_sha256"])
    receipt_path = ROOT / "reports/three_lines_completion_20261104/act/ACCEPTANCE029.json"
    receipt = read(receipt_path)
    act_path = (Path(receipt["source_output_root"]) / "formal_work/evaluation/CONTRACT.json").resolve(strict=True)
    assert act_path.is_relative_to(ROOT / ".runtime")
    act = read(act_path)
    assert sha256(json.dumps(act, sort_keys=True, allow_nan=False).encode()).hexdigest() == ACT_SHA
    units = act["units"]
    act_seeds = {row["root"] for row in units}
    model_roster = {row["model_id"] for row in units}
    assert len(act_seeds) == act["independent_roots"] == 48 and len(model_roster) == 4
    assert set(Counter((row["root"], row["condition"]) for row in units).values()) == {4}
    assert Counter(row["condition"] for row in units) == {"home": 192, "target_x_p030": 192}
    assert len({row["id"] for row in units}) == act["episode_denominator"] == 384
    assert set(ACT_UNKNOWN) <= {row["id"] for row in units}
    assert tuple(receipt["original_unknown_no_replay"]) == ACT_UNKNOWN
    training = RUNTIME / "bottleneck_inputs_001/staging/AB_B_BOTTLENECK_INPUT.json"
    stage = read(training)
    exposed_training_seeds = {row["reset_seed"] for row in stage["episodes"]}
    assert len(exposed_training_seeds) == len(stage["episodes"]) == 28
    witnesses = [dict(row, role="EXPOSED_B_WITNESS", historical_native_sha256=b["expected_paired_roots"][row["id"]])
                 for row in b["evaluation_roots"]]
    witnesses.append(dict(id="B_MATCHED_ENGINEERING", reset_seed=b["engineering_reset_seed"],
                          role="EXPOSED_B_WITNESS", historical_native_sha256=b["engineering_physical_root_sha256"]))
    assert len(witnesses) == len({row["reset_seed"] for row in witnesses}) == 9
    cohorts = (("feasibility", 2068111800, 8), ("validation", 2068111900, 32), ("confirmation", 2068112000, 128))
    rows = [dict(id=f"{cohort}-{i+1:03d}", role="REGISTERED_PROSPECTIVE_SEED", cohort=cohort, reset_seed=first+i)
            for cohort, first, count in cohorts for i in range(count)]
    exclusions = set(b["forbidden_reset_seeds"]) | exposed_training_seeds | act_seeds
    exclusions.update(row["reset_seed"] for row in witnesses + a_rows)
    assert len({row["reset_seed"] for row in rows}) == len(rows) == 168
    assert all(row["reset_seed"] not in exclusions for row in rows)
    known = set(b["forbidden_reset_sha256"]) | set(b["expected_paired_roots"].values())
    known.add(b["engineering_physical_root_sha256"])
    known.update(row["native_vector_sha256"] for row in a_rows)
    heads = [row for row in b["endpoints"] if row["arm"] == "RECOVERY"]
    assert [row["seed"] for row in heads] == [954111001, 954111002]
    return dict(rows=witnesses+rows, known_native_exclusions=sorted(known), numeric_exclusions=len(exclusions),
                act=dict(roots=48, states=96, units=384, unknown=list(ACT_UNKNOWN),
                         exact_canonical_contract_sha256=ACT_SHA, physical_transforms_verified=False),
                checkpoints=heads, matched_archive=b["fit_archive"], missing=list(MISSING),
                source_files={path.relative_to(ROOT).as_posix(): proof(path)
                              for path in (PILOT, b_path, a_path, a_candidates, receipt_path, act_path, training)})


def verify(spec):
    output = read(TARGET / "NATIVE_RESET_AUDIT.json")
    assert output["status"] == "REGISTERED_INITIAL_STATES_MATERIALIZED"
    assert output["rows_completed"] == output["original_reset_completed"] == len(spec["rows"])
    assert output["native_calls"] == output["native_api_completed"] == sum(spec["method_caps"].values())
    assert output["method_counts"] == {name: dict(attempted=n, completed=n) for name, n in spec["method_caps"].items()}
    assert all(output[key] == 0 for key in ("policy_model_loads", "policy_queries", "optimizer_updates", "physics_steps", "renders", "new_Y_labels"))
    rows = read(TARGET / "NATIVE_RESET_RECORDS.json")["rows"]
    witnessed, prospect = [], []
    known = set(spec["known_native_exclusions"])
    unique = set()
    for intended, row in zip(spec["rows"], rows, strict=True):
        assert all(row[key] == value for key, value in intended.items()) and row["configuration_matches"]
        fields = {key: np.asarray(value, dtype=np.int64 if key == "wrapper_step" else np.float64)
                  for key, value in row["native_fields"].items()}
        canonical = physical_digest(fields, 6, spec["worker_pins"]["human_env.xml"], np)
        assert canonical == row["full_precision_reset_sha256"] and canonical not in unique
        unique.add(canonical)
        target_quaternion = fields.pop("target_body_quaternion")
        assert target_quaternion.shape == (4,)
        legacy = sha256()
        for key, value in sorted(fields.items()):
            for text in (key, str(value.dtype), repr(value.shape)):
                legacy.update(text.encode())
            legacy.update(np.ascontiguousarray(value).tobytes())
        assert legacy.hexdigest() == row["native_vector_sha256"]
        if intended["role"] == "EXPOSED_B_WITNESS":
            assert legacy.hexdigest() == intended["historical_native_sha256"]
            witnessed.append(row["id"])
        else:
            assert legacy.hexdigest() not in known
            prospect.append(dict(intended, physical_reset_sha256=canonical, native_vector_sha256=legacy.hexdigest()))
    assert len(witnessed) == 9
    assert Counter(row["cohort"] for row in prospect) == {"feasibility": 8, "validation": 32, "confirmation": 128}
    return dict(status="PROSPECTIVE_RESET_SEAL_VERIFIED_ADMISSION_PENDING", witness=witnessed, roots=prospect,
                exact_known_native_exclusions=len(known), act=spec["act"], missing=spec["missing"],
                model_checkpoints=spec["checkpoints"], counts=output["method_counts"],
                full_native_records=proof(TARGET / "NATIVE_RESET_RECORDS.json"),
                frozen=proof(TARGET / "FROZEN.json"), prospective_outcomes_opened=0,
                policy_queries=0, physics_steps=0, optimizer_updates=0)


def main():
    assert not TARGET.exists() and not any((path / "STOP").exists() for path in (ROOT, RUNTIME, TARGET))
    spec = inputs()
    prepared = read(NATIVE / "PREPARED_001.json")
    for name, expected in prepared["scene"].items():
        assert proof(NATIVE / "scene" / name) == expected
    scene = NATIVE / "scene/environment/model/human_env.xml"
    site = NATIVE / "site"
    library = site / "mujoco/libmujoco.so.3.3.7"
    assert proof(library)["sha256"] == prepared["library_sha256"]
    rng_sources = {name: (site / name).read_text(encoding="utf-8")
                   for name in ("gymnasium/core.py", "gymnasium/utils/seeding.py")}
    witness = dict(gymnasium_sources=rng_sources,
                   PushT_source=(NATIVE / "scene/environment/src/env_gym_ee.py").read_text(encoding="utf-8"),
                   scene_xml=scene.read_text(encoding="utf-8"))
    TARGET.mkdir()
    write(TARGET / "WITNESS.json", witness)
    worker = HERE / "seal_roots_worker.py"
    pins = [worker, scene, TARGET / "WITNESS.json", HELPERS / "native_reset_worker.py", HELPERS / "frozen_rng_worker.py"]
    count = len(spec["rows"])
    spec.update(worker_pins={path.name: proof(path)["sha256"] for path in pins},
                method_caps=dict(compile_model=1, MjData=1, mj_name2id=2, mj_resetDataKeyframe=count, mj_forward=count),
                library_sha256=prepared["library_sha256"], worker_seconds=165, automatic_replay=False,
                observed_utc=datetime.now(timezone.utc).isoformat())
    write(TARGET / "FROZEN.json", spec)
    python = wsl(NATIVE / "python")
    stop = wsl(RUNTIME) + "/STOP"
    command = ["wsl.exe", "-d", "Ubuntu-24.04", "--exec", "env", f"PYTHONHOME={python}",
               f"LD_LIBRARY_PATH={python}/lib", "MUJOCO_GL=disable", "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2",
               f"{python}/bin/python3.13", "-I", "-B", wsl(worker),
               wsl(TARGET), wsl(HELPERS), wsl(site), wsl(scene), stop]
    subprocess.run(command, check=True, timeout=190)
    result = verify(spec)
    write(TARGET / "INDEPENDENT_AUDIT.json", result)
    print(json.dumps(dict(status=result["status"], witnesses=len(result["witness"]), roots=len(result["roots"]),
                          known_exclusions=result["exact_known_native_exclusions"], native_caps=result["counts"])))


if __name__ == "__main__":
    sys.exit(main())
