"""Freeze the registered 288-episode A03 development matrix once."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import operate_a02_native_runtime as runtime
from a02_cloud_native import digest, write_json
from a03_exposure import audit
from freeze_a03_baseline import PACE_PINS

ROOT = runtime.ROOT / "ab_a_a03_mechanism_20261111"
SHARD = int(os.environ.get("AB_A_MATRIX_SHARD", "1"))
if SHARD not in (1, 2, 3, 4):
    raise ValueError("A03 has four frozen shards")
RUN_ID = f"ab_a_a03_mechanism_20261111_{SHARD:03}"
REF = f"lotus30/doastra-ab-a-mechanism-20261111-{SHARD:03}"
FOLDER = runtime.ROOT / RUN_ID
ARMS = ["H6", "H1", "TE", "RDE", "PACE", "H6_shadow"]
ROOT_SIGNATURE_FIELDS = ("physical_root_sha256", "initial_observation_sha256", "initial_rgb_sha256", "initial_success")


def root_signatures(roots):
    values = {row["root_id"]: {key: row[key] for key in ROOT_SIGNATURE_FIELDS} for row in roots}
    if len(values) != 24 or len(roots) != 24:
        raise ValueError("All24 materialized root identities are required")
    return values


def preceding_roots(contract, shard):
    """Later shards consume accepted identities, never regenerate a new cohort."""
    expected = None
    for index in range(1, shard):
        prior = runtime.ROOT / f"ab_a_a03_mechanism_20261111_{index:03}"
        accepted = runtime.read(prior / "ci_publisher/ACCEPTANCE.json")
        result = accepted["result"]
        if (accepted["status"] != "A03_MECHANISM_SHARD_COMPUTED"
                or accepted["archive"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"
                or result["contract_id"] != contract["contract_id"] or result["shard"] != index):
            raise ValueError("Accept the preceding shard before opening another")
        signatures = root_signatures(result["roots"])
        if expected is not None and signatures != expected:
            raise ValueError("Previously accepted shards disagree on their root population")
        expected = signatures
    return expected


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def source_modules():
    parent = runtime.ROOT / "ab_a_a03_baseline_20261111_004"
    frozen = runtime.read(parent / "FREEZE.json")
    # Recover the exact embedded input bytes from the saved source, without executing it.
    import ast
    code = runtime.original.code_cells(runtime.read(parent / "notebook.ipynb"))[0]
    tree = ast.parse(code)
    assignment, = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "modules" for target in node.targets)]
    modules = ast.literal_eval(assignment.value)
    for name, body in modules.items():
        if hashlib.sha256(body).hexdigest() != frozen["spec"]["modules"][name]:
            raise ValueError("Accepted baseline embedded sources differ")
    local = Path(__file__).parent
    for name in ("a03_mechanism_cloud.py",):
        modules[name] = (local / name).read_bytes()
    modules["ab_a/a03_mechanism_matrix.py"] = (local / "a03_mechanism_matrix.py").read_bytes()
    for name, body in modules.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    return modules


def freeze_contract():
    if ROOT.exists():
        raise FileExistsError("The A03 full matrix is already frozen")
    baseline = runtime.ROOT / "ab_a_a03_baseline_20261111_004"
    accepted = runtime.read(baseline / "ci_publisher/ACCEPTANCE.json")
    previous = runtime.read(baseline / "FREEZE.json")["spec"]
    if (accepted["status"] != "A03_BASELINE_QUALIFICATION_PASS_ENGINEERING_ONLY"
            or accepted["archive"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"):
        raise ValueError("GPU six-arm qualification and full-byte Drive receipt required")
    exposure = audit(runtime.PROJECT)
    if exposure["proposed"]["metadata_seed_conflicts"]:
        raise ValueError("Proposed development seeds overlap known exposed roots")
    pending = exposure["coverage"]["unresolved"]
    if any(row["source"] != "coverage" for row in pending):
        raise ValueError("Resolve the specific historical exposure metadata before freezing")
    roots = [dict(root_id=f"a03-r{index+1:02}", reset_seed=2026111101+index,
                  condition="home", split="development", parent_root=None) for index in range(24)]
    forbidden = exposure["registry"]["seed_ranges"]
    hashes = sorted({item for group in exposure["registry"]["physical_hashes"]
                     if group["namespace"] == "P1_ORIGINAL_RESET_NPZ_SHA256" for item in group["sha256"]})
    if len(hashes) != 100:
        raise ValueError("Original100-root physical exclusion identity differs")
    units = []
    randomizer = random.Random(2026111107)
    for index, root in enumerate(roots):
        for head in (6101, 6102):
            order = randomizer.sample(ARMS, len(ARMS))
            for arm in order:
                units.append(dict(unit_id=f"{root['root_id']}_{head}_{arm}", root_id=root["root_id"],
                    head=head, arm=arm, order=len(units),
                    query_seed=19300100+index, shadow_seed=19400100+index,
                    lag_seed=19500100+index))
    parent_keys = ("runtime", "input_archive", "heads_manifest", "processor_pins", "head_pins",
                   "scipy_wheel", "calibration_manifest", "render_settings", "device", "render_vendor")
    contract = {key: previous[key] for key in parent_keys}
    contract.update(schema="ab-a-a03-mechanism-v1", roots=roots, units=units,
        source_endpoints={str(seed): previous["head_pins"][f"head_{seed}.safetensors"] for seed in (6101, 6102)},
        authorization="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016",
        accepted_baseline_archive=accepted["archive"], calibration_archive=accepted["archive"],
        source_exposure_sha256=exposure["registry_sha256"], exposure_sources_sha256=exposure["source_pins_sha256"],
        forbidden_seeds_ranges=[[row["low"], row["high"]] for row in forbidden],
        forbidden_root_sha256=hashes,
        physical_root_gate="Materialize all24 standard resets and commit unique physical hashes before first policy call",
        max_controls=1000, active_seconds_total=14400, shard_active_seconds=3600,
        total_controls=288000, total_physics_steps=14400000, total_output_bytes=2*1024**3,
        action_bounds_m=[[.075, -.17], [.39, .17]], arms=ARMS,
        scientific_gate=dict(require_complete_matrix=True, require_all_shadow_pairs_equal=True,
            minimum_signal="At least one source has both successes and failures under H6 and a paired H6 success/H1 failure; inspect chunk/selection trajectories against TE,RDE,PACE before spending on paired training cuts",
            failure_disposition="INCONCLUSIVE or STOP_CANDIDATE with complete denominators; preserve UNKNOWN and known NOT_RUN"),
        replay_scope="NUMERIC_AND_FEATURES_ONLY", automatic_replay=False)
    modules = source_modules()
    contract["modules"] = {name: hashlib.sha256(body).hexdigest() for name, body in modules.items()}
    contract["contract_id"] = canonical(contract)
    ROOT.mkdir()
    write_json(ROOT / "CONTRACT.json", contract)
    write_json(ROOT / "EXPOSURE.json", exposure)
    return contract


def prepare_shard():
    if FOLDER.exists():
        raise FileExistsError("Reconcile the same frozen A03 shard")
    contract = runtime.read(ROOT / "CONTRACT.json")
    expected = dict(contract)
    contract_id = expected.pop("contract_id")
    if canonical(expected) != contract_id:
        raise ValueError("Frozen A03 contract drift")
    modules = source_modules()
    if {name: hashlib.sha256(body).hexdigest() for name, body in modules.items()} != contract["modules"]:
        raise ValueError("A03 scientific source differs from the full matrix freeze")
    root_ids = {root["root_id"] for root in contract["roots"][(SHARD-1)*6:SHARD*6]}
    units = [unit for unit in contract["units"] if unit["root_id"] in root_ids]
    spec = dict(contract, run_id=RUN_ID, shard=SHARD, units=units, active_seconds=3600,
        evidence_cap_bytes=512*1024**2, min_free_bytes=12*1024**3,
        limits=dict(initial_controls=0, controls=72000, new_controls=72000, physics_steps=3600000,
                    resets=96, renders=72096, restores=0, active_queries=72000,
                    shadow_queries=12000, optimizer_updates=0))
    expected_roots = preceding_roots(contract, SHARD)
    if expected_roots is not None:
        spec["expected_roots"] = expected_roots
    spec["binding"] = canonical(spec)
    cell = ("from pathlib import Path\nimport sys,tempfile\n"
            "with tempfile.TemporaryDirectory(prefix='ab-a-mechanism-src-') as directory:\n"
            "    root=Path(directory)\n"
            f"    modules={modules!r}\n"
            "    for name,body in modules.items():\n"
            "        path=root/name\n"
            "        path.parent.mkdir(parents=True,exist_ok=True)\n"
            "        path.write_bytes(body)\n"
            "    sys.path.insert(0,directory)\n"
            "    from a03_mechanism_cloud import cloud_job\n"
            f"    cloud_job({spec!r},root)\n")
    compile(cell, REF, "exec")
    notebook = dict(nbformat=4, nbformat_minor=5,
        metadata={"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
        cells=[dict(cell_type="code", id="mechanism-shard", source=cell.splitlines(True), metadata={}, execution_count=None, outputs=[])])
    FOLDER.mkdir()
    write_json(FOLDER / "notebook.ipynb", notebook)
    value = dict(status="A03_MECHANISM_SHARD_FROZEN_NOT_SUBMITTED", ref=REF, spec=spec,
        notebook=runtime.original.proof(FOLDER / "notebook.ipynb"), enable_gpu=True, enable_internet=True,
        dataset_sources=runtime.SOURCES+["lotus30/doastra-ab-a-fte-heads-20261110-001/1"],
        kernel_sources=["lotus30/doastra-ab-a-fte-parity-20261110-001/1"], automatic_replay=False)
    write_json(FOLDER / "FREEZE.json", value)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "prepare"))
    args = parser.parse_args()
    print(json.dumps(freeze_contract() if args.operation == "freeze" else prepare_shard(), indent=2))
