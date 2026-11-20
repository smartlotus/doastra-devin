"""Materialize initial state identities with native physics and no policy execution."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
import time


def physical_digest(values, block_address, scene_sha, np):
    qpos = values["qpos"].copy()
    block_quaternion = qpos[block_address + 3:block_address + 7]
    goal_quaternion = values["target_body_quaternion"].copy()
    for quat in (block_quaternion, goal_quaternion):
        assert quat.shape == (4,) and np.isfinite(quat).all() and np.any(quat)
        if quat[np.flatnonzero(quat)[0]] < 0:
            quat *= -1
    fields = (qpos, values["target_body_position"], goal_quaternion)
    digest = sha256(b"SO100_HOME_PHYSICAL_RESET_V1" + bytes.fromhex(scene_sha))
    for value in fields:
        body = np.array(value, dtype="<f8", copy=True)
        assert body.ndim == 1 and np.isfinite(body).all()
        body[body == 0] = 0.0
        digest.update(struct.pack("<I", len(body)))
        digest.update(body.tobytes())
    return digest.hexdigest()


def main():
    area, helpers, site, scene, stop = map(Path, sys.argv[1:])
    frozen = json.loads((area / "FROZEN.json").read_bytes())
    paths = {"native_reset_worker.py": helpers / "native_reset_worker.py",
             "frozen_rng_worker.py": helpers / "frozen_rng_worker.py",
             "seal_roots_worker.py": Path(__file__),
             "WITNESS.json": area / "WITNESS.json",
             "human_env.xml": scene}
    for name, path in paths.items():
        assert sha256(path.read_bytes()).hexdigest() == frozen["worker_pins"][name]
    witness = json.loads(paths["WITNESS.json"].read_bytes())
    sys.path.insert(0, str(helpers))
    from native_reset_worker import publish, require, run, state_digest, state_values

    def collect(env, table, np, ledger):
        seen = set()
        require(env.model.body_parentid[env.sign_body] == 0, "Expected a world-rooted target body")
        for row in table["rows"]:
            require(time.monotonic() < ledger.deadline and not stop.exists() and not (area / "STOP").exists(),
                    "Local reset-only seal stopped before next reset")
            seed = row["reset_seed"]
            ledger.value.update(current_seed=seed, stage="original_reset")
            ledger.value["original_reset_attempted"] += 1
            ledger.flush()
            _, info = env.reset(seed=seed)
            ledger.value["original_reset_completed"] += 1
            fields = state_values(env, np)
            require(info == {} and fields["time"].item() == 76.026 and fields["wrapper_step"].item() == 0
                    and all(np.isfinite(value).all() for value in fields.values()), "Original reset boundary differs")
            old_digest = state_digest(fields, np)
            fields["target_body_quaternion"] = env.model.body_quat[env.sign_body].copy()
            canonical = physical_digest(fields, env.t_qpos_adr, frozen["worker_pins"]["human_env.xml"], np)
            if row["role"] == "EXPOSED_B_WITNESS":
                require(old_digest == row["historical_native_sha256"], "Original B witness did not reproduce")
            else:
                require(old_digest not in frozen["known_native_exclusions"] and canonical not in seen,
                        "Prospective physical collision. Preserve original roster and close this seal.")
            seen.add(canonical)
            ledger.rows.append(dict(row, configuration_matches=True, native_vector_sha256=old_digest,
                                    full_precision_reset_sha256=canonical,
                                    native_fields={name: value.tolist() for name, value in fields.items()}))
            ledger.flush(records=True)
        caps = frozen["method_caps"]
        require(ledger.value["method_counts"] == {name: dict(attempted=n, completed=n) for name, n in caps.items()},
                "Reset-only operation accounting differs")
        ledger.value.update(status="REGISTERED_INITIAL_STATES_MATERIALIZED", stage="complete", current_seed=None,
                            inputs_pinned=True)
        ledger.flush(records=True)
        return ledger.value.copy()

    result = run(site, witness, frozen, scene, area, time.monotonic() + frozen["worker_seconds"],
                 frozen["library_sha256"], evaluate=collect, method_caps=frozen["method_caps"])
    publish(area / "NATIVE_RESET_AUDIT.json", result)
    return 0 if result["status"] == "REGISTERED_INITIAL_STATES_MATERIALIZED" else 2


if __name__ == "__main__":
    sys.exit(main())
