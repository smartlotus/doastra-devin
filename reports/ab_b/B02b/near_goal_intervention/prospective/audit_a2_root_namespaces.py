"""Bridge the outcome-free A2 root catalog into the B physical reset namespace."""
import json
import subprocess

import seal_roots as b


def main():
    assert not any((root / "STOP").exists() for root in (b.ROOT, b.RUNTIME))
    directory = b.A_WORK / "reports/ab_a_next/scoped_candidate_cloud_001"
    index = directory / "PRECHECK.jsonl"
    structural = b.A_PLAN / "A2_SCOPED_PILOT_PROTOCOL_001.json"
    original = b.read(b.TARGET / "FROZEN.json")
    catalog = [json.loads(line) for line in index.read_bytes().splitlines()]
    assert len(catalog) == 320 and [row["order"] for row in catalog] == list(range(320))
    mapped = {row["id"]: row for row in catalog}
    for row in b.read(structural)["roots"]:
        reference = mapped[row["root_id"]]
        assert (row["reset_seed"], row["native_vector_sha256"]) == (reference["reset_seed"], reference["native_vector_sha256"])
    assert {"a2s-candidate-318", "a2s-candidate-319"} <= mapped.keys()
    rows = [dict(id=row["id"], reset_seed=row["reset_seed"], role="EXPOSED_B_WITNESS",
                 historical_native_sha256=row["native_vector_sha256"]) for row in catalog]
    assert len({row["reset_seed"] for row in rows}) == len(rows)
    area = b.RUNTIME / "near_goal_prospective_a2_bridge_001"
    area.mkdir()
    frozen = dict(original, rows=rows, worker_seconds=180, method_caps=dict(
        compile_model=1, MjData=1, mj_name2id=2, mj_resetDataKeyframe=320, mj_forward=320))
    frozen["source_files"] = {file.relative_to(b.ROOT).as_posix(): b.proof(file) for file in (index, structural)}
    b.write(area / "FROZEN.json", frozen)
    with (area / "WITNESS.json").open("xb") as output:
        output.write((b.TARGET / "WITNESS.json").read_bytes())
    scene = b.NATIVE / "scene/environment/model/human_env.xml"
    python = b.wsl(b.NATIVE / "python")
    command = ["wsl.exe", "-d", "Ubuntu-24.04", "--exec", "env", f"PYTHONHOME={python}",
               f"LD_LIBRARY_PATH={python}/lib", "MUJOCO_GL=disable", "OPENBLAS_NUM_THREADS=2",
               f"{python}/bin/python3.13", "-I", "-B", b.wsl(b.HERE/"seal_roots_worker.py"),
               b.wsl(area), b.wsl(b.HELPERS), b.wsl(b.NATIVE/"site"), b.wsl(scene), b.wsl(b.RUNTIME)+"/STOP"]
    subprocess.run(command, check=True, timeout=205)
    result = b.read(area / "NATIVE_RESET_AUDIT.json")
    assert result["status"] == "REGISTERED_INITIAL_STATES_MATERIALIZED" and result["rows_completed"] == 320
    actual = b.read(area / "NATIVE_RESET_RECORDS.json")["rows"]
    assert all(row["reset_seed"] == target["reset_seed"]
               and row["native_vector_sha256"] == target["historical_native_sha256"]
               for row, target in zip(actual, rows, strict=True))
    namespace = {row["full_precision_reset_sha256"] for row in actual}
    prospective = b.read(b.TARGET / "INDEPENDENT_AUDIT.json")
    assert len(namespace) == 320 and not namespace & {row["physical_reset_sha256"] for row in prospective["roots"]}
    assert all(result[key] == 0 for key in ("physics_steps", "policy_queries", "renders", "optimizer_updates"))
    compact = dict(status="A2_CATALOG_PHYSICAL_NAMESPACES_BRIDGED", catalog_states=len(namespace),
                   exact_legacy_matches=len(actual), collisions=0, formal_outcomes_read=0,
                   native_method_counts=result["method_counts"], records=b.proof(area/"NATIVE_RESET_RECORDS.json"),
                   freeze=b.proof(area/"FROZEN.json"))
    b.write(area/"INDEPENDENT_AUDIT.json", compact)
    print(json.dumps(compact))


if __name__ == "__main__":
    main()
