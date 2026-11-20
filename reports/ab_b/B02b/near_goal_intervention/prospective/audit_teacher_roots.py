"""Cross-check the 40 original demonstration attempts using reset metadata only."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time


DELTAS = {"home": (0., 0.), "target_x_m020": (-.02, 0.), "target_x_p020": (.02, 0.),
          "target_y_m020": (0., -.02), "target_y_p020": (0., .02)}
CAPS = dict(compile_model=1, MjData=1, mj_name2id=2, mj_resetDataKeyframe=40, mj_forward=80)


def worker(area, helpers, site, scene, stop):
    sys.path[:0] = [str(helpers), str(Path(__file__).resolve().parent)]
    from native_reset_worker import publish, require, run, state_digest, state_values
    from seal_roots_worker import physical_digest

    spec = json.loads((area / "INPUTS.json").read_bytes())
    assert sha256(Path(__file__).read_bytes()).hexdigest() == spec["entry_sha256"]
    witness = json.loads((area.parent / "near_goal_prospective_root_seal_001/WITNESS.json").read_bytes())
    root = scene.parents[2]
    for name, digest in spec["scene_pins"].items():
        assert sha256((root / name).read_bytes()).hexdigest() == digest
    assert sha256(scene.read_bytes()).hexdigest() == spec["scene_sha256"]

    def collect(env, table, np, ledger):
        import mujoco

        assert env.model.body_parentid[env.sign_body] == 0
        for row in table["rows"]:
            require(time.monotonic() < ledger.deadline and not stop.exists(), "Reset-only bridge stopped")
            seed = row["reset_seed"]
            delta = DELTAS[row["condition"]]
            env.target_xy = None
            ledger.value["original_reset_attempted"] += 1
            ledger.flush()
            env.reset(seed=seed)
            if row["condition"] != "home":
                env.model.body_pos[env.sign_body, :2] = env.sign_home_xy + np.asarray(delta, dtype=np.float64)
            ledger.call("mj_forward", mujoco.mj_forward, env.model, env.data)
            ledger.value["original_reset_completed"] += 1
            fields = state_values(env, np)
            expected = row.get("recorded_first_pose")
            if expected:
                for name, actual in (("qpos", fields["qpos"]), ("target_xy", fields["target_body_position"][:2])):
                    recorded = expected[name]
                    dtype = np.dtype(recorded["dtype"])
                    require(np.array_equal(actual.astype(dtype), np.array(recorded["values"], dtype=dtype)),
                            "Original stored initial pose differs in " + name)
            legacy = state_digest(fields, np)
            fields["target_body_quaternion"] = env.model.body_quat[env.sign_body].copy()
            canonical = physical_digest(fields, env.t_qpos_adr, spec["scene_sha256"], np)
            ledger.rows.append(dict(reset_seed=seed, condition=row["condition"], configuration_matches=True,
                                    native_vector_sha256=legacy, full_precision_reset_sha256=canonical,
                                    archived_pose_verified=expected is not None))
            ledger.flush(records=True)
        ledger.value.update(status="TEACHER_RESET_ROSTER_BRIDGED")
        return ledger.value.copy()

    result = run(site, witness, spec, scene, area, time.monotonic()+90, spec["library_sha256"],
                 evaluate=collect, method_caps=CAPS)
    publish(area / "AUDIT.json", result)
    return 0 if result["status"] == "TEACHER_RESET_ROSTER_BRIDGED" else 2


def host():
    import numpy as np
    import seal_roots as b

    assert not any((root / "STOP").exists() for root in (b.ROOT, b.RUNTIME))
    receipt_path = b.ROOT / "runs/rbc_teacher_rollouts_20261006/TEACHER_ROLLOUT_RECEIPT.json"
    audit_path = b.ROOT / ".runtime/ops_ab_b_b02a/reports/ab_b/B02a/BOTTLENECK_INPUT_BYTES_001.json"
    receipt = b.read(receipt_path)
    audit = b.read(audit_path)
    stage = b.read(b.RUNTIME / "bottleneck_inputs_001/staging/AB_B_BOTTLENECK_INPUT.json")
    assert b.proof(audit_path) == stage["source_audit"] and len(audit["episodes"]) == 28
    by_seed = {row["reset_seed"]: row for row in audit["episodes"]}
    assert len(by_seed) == 28
    rows = []
    for row in receipt["rows"]:
        seed, condition = row["reset_seed"], row["condition"]
        target = dict(reset_seed=seed, condition=condition)
        assert condition in DELTAS
        if seed in by_seed:
            original = by_seed[seed]
            source = b.ROOT / original["relative_material"] / "episode.npz"
            assert b.proof(source) == original["source_episode"]
            metadata = b.read(source.with_name("episode_meta.json"))
            assert metadata["seed"] == seed and metadata["episode_id"] == original["ancestor"]
            assert metadata["condition"]["id"] == condition and tuple(metadata["condition"]["delta"]) == DELTAS[condition]
            with np.load(source, allow_pickle=False) as raw:
                initial = {key: raw[key][0] for key in ("qpos", "target_xy")}
            target.update(ancestor=original["ancestor"], episode_sha256=original["source_episode"]["sha256"],
                          recorded_first_pose={key: dict(dtype=value.dtype.str, values=value.tolist())
                                               for key, value in initial.items()})
        rows.append(target)
    assert sorted(row["reset_seed"] for row in rows) == list(range(46000, 46040))
    prepared = b.read(b.NATIVE / "PREPARED_001.json")
    scene = b.NATIVE / "scene/environment/model/human_env.xml"
    area = b.RUNTIME / "near_goal_prospective_teacher_bridge_001"
    area.mkdir()
    b.write(area / "INPUTS.json", dict(rows=rows, receipt=b.proof(receipt_path), original_inputs=b.proof(audit_path),
            backend_source=b.proof(b.ROOT / "src/spatial/backend.py"),
            scene_pins={k: v["sha256"] for k, v in prepared["scene"].items()},
            scene_sha256=b.proof(scene)["sha256"], library_sha256=prepared["library_sha256"],
            entry_sha256=b.proof(Path(__file__))["sha256"], caps=CAPS, seconds=90))
    python = b.wsl(b.NATIVE / "python")
    command = ["wsl.exe", "-d", "Ubuntu-24.04", "--exec", "env", f"PYTHONHOME={python}",
               f"LD_LIBRARY_PATH={python}/lib", "MUJOCO_GL=disable", "OPENBLAS_NUM_THREADS=2",
               f"{python}/bin/python3.13", "-I", "-B", b.wsl(Path(__file__)), "--worker",
               b.wsl(area), b.wsl(b.HELPERS), b.wsl(b.NATIVE / "site"), b.wsl(scene), b.wsl(b.RUNTIME) + "/STOP"]
    subprocess.run(command, check=True, timeout=120)
    states = b.read(area / "NATIVE_RESET_RECORDS.json")["rows"]
    done = b.read(area / "AUDIT.json")
    assert done["method_counts"] == {name: dict(attempted=n, completed=n) for name, n in CAPS.items()}
    assert Counter(row["archived_pose_verified"] for row in states) == {True: 28, False: 12}
    initial_states = {row["full_precision_reset_sha256"] for row in states}
    candidate = b.read(b.TARGET / "INDEPENDENT_AUDIT.json")
    assert len(initial_states) == 40 and not initial_states & {row["physical_reset_sha256"] for row in candidate["roots"]}
    result = dict(status="TEACHER_DEMONSTRATION_RESET_ROSTER_EXCLUDED", registered_states=40,
                  archived_initial_pose_witnesses=28, collisions=0, method_caps=CAPS,
                  records=b.proof(area / "NATIVE_RESET_RECORDS.json"), freeze=b.proof(area / "INPUTS.json"),
                  policy_queries=0, physics_steps=0, renders=0, optimizer_updates=0)
    b.write(area / "INDEPENDENT_AUDIT.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        sys.exit(worker(*map(Path, sys.argv[2:])))
    host()
