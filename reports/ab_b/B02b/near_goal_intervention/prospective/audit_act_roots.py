"""Compare B prospective roots with the exact ACT home/target-shift reset generator."""
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time


WORLD_SHA = "3b99763c42cf0352d1d27f7db49b5d68e7bf050974a2488581f10e7ae390107e"
DELTAS = {"home": [0.0, 0.0], "target_x_p030": [0.03, 0.0]}
CAPS = {"model_constructors": 1, "data_constructors": 2, "scientific_reset": 96, "forward_calls": 96}


def worker(stage, assets, site, stop):
    sys.path[:0] = [str(site), str(Path(__file__).resolve().parent)]
    import numpy as np
    import mujoco
    from seal_roots_worker import physical_digest

    limits = json.loads((stage / "INPUTS.json").read_bytes())
    def sha(path):
        return sha256(path.read_bytes()).hexdigest()

    assert sha(Path(__file__)) == limits["script"]["sha256"]
    assert np.__version__ == "2.2.6" and mujoco.__version__ == "3.3.7"
    library = site / "mujoco/libmujoco.so.3.3.7"
    assert sha(library) == limits["library_sha256"]
    assert sha(assets / "MANIFEST.json") == limits["source_manifest"]["sha256"]
    native = json.loads((assets / "MANIFEST.json").read_bytes())
    for name, expected in native["files"].items():
        assert sha(assets / name) == expected
    entry, scene = [assets / native[k] for k in ("entry", "scene")]
    assert native["files"][native["entry"]] == WORLD_SHA
    assert native["files"][native["scene"]] == limits["scene_sha256"]
    source = importlib.util.spec_from_file_location("act_original_reset", entry)
    module = importlib.util.module_from_spec(source)
    source.loader.exec_module(module)
    counts = Counter()
    deadline = time.monotonic() + 90

    class Ledger:
        def charge(self, name, value=1):
            assert name in CAPS and counts[name] + value <= CAPS[name]
            assert time.monotonic() < deadline and not stop.exists() and not (stage / "STOP").exists()
            counts[name] += value

    world = module.World({"scene": str(scene)}, Ledger())
    try:
        assert world.model.body_parentid[world.goal] == 0 and world.block_q == 6
        rows = []
        for root, condition in limits["roster"]:
            reset = world.reset(root, DELTAS[condition])
            fields = dict(qpos=reset["qpos"], target_body_position=world.model.body_pos[world.goal].copy(),
                          target_body_quaternion=world.model.body_quat[world.goal].copy())
            witness = limits["witnesses"].get(f"{root}/{condition}")
            if witness:
                assert all(np.array_equal(reset[name], witness[name]) for name in ("qpos", "target_xy"))
            identity = physical_digest(fields, world.block_q, limits["scene_sha256"], np)
            rows.append(dict(root=root, condition=condition, physical_reset_sha256=identity,
                             archived_pose_match=witness is not None))
        assert counts == CAPS and len({row["physical_reset_sha256"] for row in rows}) == 96
        with (stage / "RESULT.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(rows=rows, counts=counts), stream, allow_nan=False)
    finally:
        world.close()


def host():
    import seal_roots as b

    assert not (b.ROOT / "STOP").exists() and not (b.RUNTIME / "STOP").exists()
    act = b.ROOT / "reports/three_lines_completion_20261104/act"
    first = act / "ACCEPTANCE029.json"
    original = Path(b.read(first)["source_output_root"]) / "formal_work/evaluation/CONTRACT.json"
    contract = b.read(original)
    assert sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest() == b.ACT_SHA
    units = {row["id"]: row for row in contract["units"]}
    roster = sorted({(row["root"], row["condition"]) for row in units.values()})
    assert len(roster) == 96 and len(units) == 384 and set(b.ACT_UNKNOWN) <= set(units)
    witnesses, proofs = {}, []
    unavailable = []
    for receipt_path in [first, *sorted(act.glob("continuation*/ACCEPTANCE*.json"))]:
        receipt = b.read(receipt_path)
        if receipt["contract_sha256"] != b.ACT_SHA:
            continue
        source = Path(receipt["source_output_root"]).resolve()
        episodes = source / "formal_work/evaluation/episodes"
        if not source.is_relative_to(b.ROOT) or not episodes.is_dir():
            unavailable.append(receipt_path.name)
            continue
        committed = {row["unit"]: row["files"]["INITIAL.json"] for row in receipt["native_commits"]}
        used = 0
        for opening in episodes.glob("*/OPEN.json"):
            key = b.read(opening)["unit"]
            if key not in committed or key in b.ACT_UNKNOWN:
                continue
            initial = opening.with_name("INITIAL.json")
            pin = b.proof(initial)
            assert pin["sha256"] == committed[key]
            value = b.read(initial)
            assert value["current_step"] == 0
            unit = units[key]
            identity = f"{unit['root']}/{unit['condition']}"
            pose = {name: value[name] for name in ("qpos", "target_xy")}
            assert witnesses.setdefault(identity, pose) == pose
            proofs.append(dict(unit=key, path=initial.relative_to(b.ROOT).as_posix(), **pin))
            used += 1
        assert used == len(committed)
    assert len(witnesses) >= 2 and all(any(key.endswith("/" + name) for key in witnesses) for name in DELTAS)
    seal = b.read(b.TARGET / "INDEPENDENT_AUDIT.json")
    prepared = b.read(b.NATIVE / "PREPARED_001.json")
    assets = b.ROOT / ".runtime/act_eval_suffix_20261024/inputs001/native"
    native = b.read(assets / "MANIFEST.json")
    scene_sha = prepared["scene"]["environment/model/human_env.xml"]["sha256"]
    original_model = {name.removeprefix("environment/model/"): pin["sha256"]
                      for name, pin in prepared["scene"].items() if name.startswith("environment/model/")}
    assert {name.removeprefix("scene/"): digest for name, digest in native["files"].items()
            if name.startswith("scene/") and name != "scene/LICENSE"} == original_model
    first_attempt = b.RUNTIME / "near_goal_prospective_act_bridge_001"
    assert (first_attempt / "INPUTS.json").exists() and not (first_attempt / "RESULT.json").exists()
    area = b.RUNTIME / "near_goal_prospective_act_bridge_002"
    area.mkdir()
    b.write(area / "INPUTS.json", dict(roster=roster, witnesses=witnesses, witness_receipts=proofs,
            library_sha256=prepared["library_sha256"], scene_sha256=scene_sha,
            source_manifest=b.proof(assets / "MANIFEST.json"), contract=b.proof(original),
            pre_native_import_failure=b.proof(first_attempt / "INPUTS.json"),
            original_act_unknown=b.ACT_UNKNOWN, caps=CAPS, seconds=90, script=b.proof(Path(__file__))))
    python = b.wsl(b.NATIVE / "python")
    stop = b.wsl(b.RUNTIME) + "/STOP"
    command = ["wsl.exe", "-d", "Ubuntu-24.04", "--exec", "env", f"PYTHONHOME={python}",
               f"LD_LIBRARY_PATH={python}/lib", "MUJOCO_GL=disable", "OPENBLAS_NUM_THREADS=2",
               f"{python}/bin/python3.13", "-I", "-B", b.wsl(Path(__file__)), "--worker",
               b.wsl(area), b.wsl(assets), b.wsl(b.NATIVE / "site"), stop]
    subprocess.run(command, check=True, timeout=120)
    checked = b.read(area / "RESULT.json")
    assert checked["counts"] == CAPS
    assert [(row["root"], row["condition"]) for row in checked["rows"]] == roster
    assert sum(row["archived_pose_match"] for row in checked["rows"]) == len(witnesses)
    act_hashes = {row["physical_reset_sha256"] for row in checked["rows"]}
    assert len(act_hashes) == 96
    assert not {row["physical_reset_sha256"] for row in seal["roots"]} & act_hashes
    report = dict(status="ACT_FROZEN_RESET_ROSTER_EXCLUDED", source_contract_sha256=b.ACT_SHA,
                  actual_archived_pose_witnesses=len(witnesses), archived_units_matched=len(proofs),
                  regenerated_states=len(roster), roster={"roots": 48, "conditions": sorted(DELTAS)},
                  preserved_unknown=list(b.ACT_UNKNOWN), receipts_without_local_initials=unavailable,
                  collisions=0, calls=CAPS,
                  inputs=b.proof(area / "INPUTS.json"), result=b.proof(area / "RESULT.json"),
                  outcome_rows_read=0, policy_calls=0, renders=0, physics_steps=0, updates=0)
    b.write(area / "INDEPENDENT_AUDIT.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*map(Path, sys.argv[2:]))
    else:
        host()
