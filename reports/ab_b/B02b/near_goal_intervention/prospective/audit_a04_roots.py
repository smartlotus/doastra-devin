"""Verify physical equivalence of the A04 and demonstration reset orderings."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time


CAPS = dict(compile_model=1, MjData=1, mj_name2id=2, mj_resetDataKeyframe=16, mj_forward=16)


def worker(area, helpers, site, scene, stop):
    sys.path[:0] = [str(helpers), str(Path(__file__).resolve().parent)]
    from native_reset_worker import publish, require, run, state_values
    from seal_roots_worker import physical_digest

    spec = json.loads((area / "INPUTS.json").read_bytes())
    witness = json.loads((area.parent / "near_goal_prospective_root_seal_001/WITNESS.json").read_bytes())
    assert sha256(Path(__file__).read_bytes()).hexdigest() == spec["entry_sha256"]
    for name, digest in spec["scene_pins"].items():
        assert sha256((scene.parents[2] / name).read_bytes()).hexdigest() == digest

    def collect(env, table, np, ledger):
        assert env.model.body_parentid[env.sign_body] == 0
        for row in table["rows"]:
            require(time.monotonic() < ledger.deadline and not stop.exists(), "A04 reset bridge stopped")
            goal = env.sign_home_xy + np.asarray(row["target_offset_xy_m"])
            env.target_xy = None if row["condition"] == "home" else goal
            ledger.value["original_reset_attempted"] += 1
            env.reset(seed=row["reset_seed"])
            ledger.value["original_reset_completed"] += 1
            fields = state_values(env, np)
            require(np.array_equal(fields["target_body_position"][:2], goal), "A04 frozen goal placement differs")
            fields["target_body_quaternion"] = env.model.body_quat[env.sign_body].copy()
            actual = physical_digest(fields, env.t_qpos_adr, spec["scene_sha256"], np)
            require(actual == row["teacher_physical_sha256"], "Changed reset order alters the physical root")
            ledger.rows.append(dict(root_id=row["root_id"], physical_reset_sha256=actual, configuration_matches=True))
            ledger.flush(records=True)
        ledger.value.update(status="A04_RESET_ORDER_PHYSICAL_EQUIVALENCE")
        return ledger.value.copy()

    result = run(site, witness, spec, scene, area, time.monotonic()+90, spec["library_sha256"],
                 evaluate=collect, method_caps=CAPS)
    publish(area / "AUDIT.json", result)
    return 0 if result["status"] == "A04_RESET_ORDER_PHYSICAL_EQUIVALENCE" else 2


def host():
    import seal_roots as b
    from audit_teacher_roots import DELTAS

    assert not any((root / "STOP").exists() for root in (b.ROOT, b.RUNTIME))
    a4 = b.ROOT / ".runtime/ab_a_native_env/reports/ab_a/A04"
    source = a4 / "FORMAL_PREPARED_002.json"
    accept = a4 / "FORMAL_ACCEPTANCE_002.json"
    prepared, accepted = b.read(source), b.read(accept)
    assert accepted["archive"]["provider_readback"] == "FULL_BYTE_SHA256_PASS"
    archive_result = a4 / "A04_ARCHIVE_JOURNAL_AUDIT_001.json"
    journal = b.read(archive_result)
    assert journal["archive_sha256"] == accepted["archive"]["sha256"]
    assert journal["binding"] == prepared["binding"]
    candidate = b.read(b.TARGET / "INDEPENDENT_AUDIT.json")
    teacher = b.RUNTIME / "near_goal_prospective_teacher_bridge_001"
    teacher_input, teacher_output = [b.read(teacher / file)["rows"] for file in ("INPUTS.json", "NATIVE_RESET_RECORDS.json")]
    assert b.read(teacher / "INDEPENDENT_AUDIT.json")["status"] == "TEACHER_DEMONSTRATION_RESET_ROSTER_EXCLUDED"
    source_rows = {(row["reset_seed"], row["condition"]): row for row in teacher_input}
    verified_rows = {(row["reset_seed"], row["condition"]): row for row in teacher_output}
    rows = []
    for row in prepared["roots"]:
        key = row["reset_seed"], row["condition"]
        assert source_rows[key]["ancestor"] == row["train_episode_id"]
        assert tuple(row["target_offset_xy_m"]) == DELTAS[row["condition"]]
        prior = verified_rows[key]
        assert prior["archived_pose_verified"]
        rows.append(dict(row, teacher_physical_sha256=prior["full_precision_reset_sha256"]))
    assert len(rows) == 16
    native = b.read(b.NATIVE / "PREPARED_001.json")
    scene = b.NATIVE / "scene/environment/model/human_env.xml"
    area = b.RUNTIME / "near_goal_prospective_a04_bridge_001"
    area.mkdir()
    native_source = b.ROOT / ".runtime/ab_a_native_env/research/ab_a/a04_native_pairs.py"
    b.write(area / "INPUTS.json", dict(rows=rows, frozen_roster=b.proof(source), archive=b.proof(accept),
            journal=b.proof(archive_result), implementation=b.proof(native_source),
            scene_pins={k: v["sha256"] for k, v in native["scene"].items()},
            scene_sha256=b.proof(scene)["sha256"], library_sha256=native["library_sha256"],
            entry_sha256=b.proof(Path(__file__))["sha256"], caps=CAPS))
    python = b.wsl(b.NATIVE / "python")
    command = ["wsl.exe", "-d", "Ubuntu-24.04", "--exec", "env", f"PYTHONHOME={python}",
               f"LD_LIBRARY_PATH={python}/lib", "MUJOCO_GL=disable", "OPENBLAS_NUM_THREADS=2",
               f"{python}/bin/python3.13", "-I", "-B", b.wsl(Path(__file__)), "--worker",
               b.wsl(area), b.wsl(b.HELPERS), b.wsl(b.NATIVE/"site"), b.wsl(scene), b.wsl(b.RUNTIME)+"/STOP"]
    subprocess.run(command, check=True, timeout=120)
    audit = b.read(area / "AUDIT.json")
    assert audit["method_counts"] == {k: dict(attempted=n, completed=n) for k, n in CAPS.items()}
    actual = b.read(area / "NATIVE_RESET_RECORDS.json")["rows"]
    assert [(row["root_id"], row["physical_reset_sha256"]) for row in actual] == [
        (row["root_id"], row["teacher_physical_sha256"]) for row in rows]
    assert not {r["physical_reset_sha256"] for r in actual} & {r["physical_reset_sha256"] for r in candidate["roots"]}
    report = dict(status="A04_REGISTERED_RESET_EXCLUSIONS_VERIFIED", roots=len(actual), paired_reset_order_matches=len(actual),
                  raw_archive_pose_bytes_read=0, collisions=0, method_caps=CAPS,
                  resets=b.proof(area/"NATIVE_RESET_RECORDS.json"), scope=b.proof(area/"INPUTS.json"),
                  policy_queries=0, physics_steps=0, optimizer_updates=0)
    b.write(area/"INDEPENDENT_AUDIT.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        sys.exit(worker(*map(Path, sys.argv[2:])))
    host()
