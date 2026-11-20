"""Validate a finite B02a proposal and prepare its exact post-B01 cloud shards."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
from hashlib import sha256
import inspect
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace

from cloud_preflight import ENV_COMMIT, MODULES, SOURCES, proof, read, write


TASK = Path(__file__).resolve().parents[2]
DRAFT = TASK / "plans/ab_b/B02A_DRAFT.json"
B01 = Path(".runtime/ab_b_local_20261110/cloud_native_001")
B02A = Path(".runtime/ab_b_local_20261110/b02a")
SHARED_RELAY = Path(".runtime/ops_ab_b/research/ab_b")
RELAY_FILES = ("drive_relay.py", "drive_relay_worker.py")
OUTPUT = "AB_B_B02A_RESULT.json"
ARCHIVE = "AB_B_B02A_NATIVE.tar"
FILES = ("b02a_worker.py", "native_state.py", "native_policy.py", "qualification.py", "serving.py")
GRAPH_MODE = False
LEGACY_B02A = B02A
GRAPH_B01 = Path(".runtime/ab_b_local_20261110/graph_mesa_qualification_001")
OPENED_RESET_REGISTRIES = (
    "runs/feedback_cycle_20261010/RESETS_MATERIALIZED.json",
    "runs/ensemble_split_20261010/RESETS_MATERIALIZED.json",
    "runs/pool_confirmation_20261011/RESETS_MATERIALIZED.json",
    "runs/fte_recovery_validation_20261008/screen/RESETS_MATERIALIZED.json",
)


class DeliveryUnavailable(RuntimeError):
    pass


def configure_graph():
    """Select an independent backend; default eager paths and pins stay unchanged."""
    global GRAPH_MODE, DRAFT, B01, B02A, FILES, OUTPUT, ARCHIVE
    GRAPH_MODE = True
    DRAFT = TASK / "reports/ab_b/B02a/GRAPH_DRAFT.json"
    B01, B02A = GRAPH_B01, Path(".runtime/ab_b_local_20261110/b02a_graph")
    FILES = ("b02a_worker.py", "native_state.py", "native_policy.py", "qualification.py", "serving.py", "cuda_graph.py")
    # The private relay routes by unique contract/run ID and has a fixed B02a
    # output profile. Keep its wire filenames for both independent contracts.
    OUTPUT, ARCHIVE = "AB_B_B02A_RESULT.json", "AB_B_B02A_NATIVE.tar"


def configure_student_state():
    global DRAFT, B02A
    configure_graph()
    DRAFT = TASK / "reports/ab_b/B02a/GRAPH_STUDENT_STATE_DIAGNOSIS_DRAFT.json"
    B02A = Path(".runtime/ab_b_local_20261110/student_state_001")


def source_paths(project):
    return {name: ((project / SHARED_RELAY if GRAPH_MODE and name != "b02a_worker.py"
                    else TASK / "research/ab_b") / name) for name in FILES}


def shard_ref(frozen, shard):
    if frozen.get("diagnostic_type") == "student_state_correction":
        return f"lotus30/doastra-ab-b-student-state-20261111-{frozen['contract_id'][:10]}"
    backend = "b02a-graph" if frozen.get("teacher_backend") == "cuda_graph_unet" else "b02a"
    return f"lotus30/doastra-ab-b-{backend}-20261110-s{shard:02d}-{frozen['contract_id'][:10]}"


def legacy_prefix(project):
    folder = project / LEGACY_B02A
    frozen = read(folder / "CONTRACT_FROZEN.json")
    if frozen["contract_id"] != "b9786e98707ad9565e6948727ac76951f6c721c8180395e38127ef9997792053":
        raise ValueError("old B02a identity differs")
    result_path = folder / "shard_01/drive_relay/AB_B_B02A_RESULT.json"
    result = read(result_path)
    accepted_path = folder / "shard_01/ARCHIVE_ACCEPTANCE.json"
    accepted = read(accepted_path)
    if (result["contract_id"] != frozen["contract_id"] or result["shard"] != 1
            or accepted["contract_id"] != frozen["contract_id"]
            or accepted["compact_result"] != proof(result_path)
            or accepted["provider_readback"] != "FULL_BYTE_SHA256_PASS"):
        raise ValueError("old B02a prefix needs exact archived evidence")
    opened_ids = {row["root_id"] for row in result["episodes"]}
    # A timeout may leave a reset trace before its episode result was committed.
    opened_ids.update(row["root_id"] for row in result["samples"])
    if opened_ids != {"b02a-r01", "b02a-r02"}:
        raise ValueError("reconcile actual old opened roots before drawing a new screen")
    seeds = {r["reset_seed"] for r in frozen["roots"] if r["id"] in opened_ids}
    physical = {r["physical_root_sha256"] for r in result["episodes"] if r.get("physical_root_sha256")}
    if (result["counts"]["controls"], result["counts"]["teacher_queries"], result["counts"]["teacher_nfe"]) != (1576, 94, 2350):
        raise ValueError("old B02a consumed prefix differs")
    return frozen, seeds, physical, {str(p.relative_to(project)).replace("\\", "/"): proof(p)
        for p in (folder / "CONTRACT_FROZEN.json", result_path, accepted_path)}


def opened_registry(project, parent, accepted):
    old_roots = set(parent["forbidden_reset_sha256"])
    old_roots.update(row["physical_root_sha256"] for row in accepted["matrix"]["cases"])
    opened_seeds = {r["reset_seed"] for r in parent["cases"]}
    opened = {}
    for relative in OPENED_RESET_REGISTRIES:
        path = project / relative
        data = read(path)
        rows = data["resets"]
        if len(rows) != data["count"]:
            raise ValueError("opened reset registry is incomplete")
        old_roots.update(r["initial_state_sha256"] for r in rows)
        opened_seeds.update(r["seed"] for r in rows + data["substituted"])
        opened[relative] = proof(path)
    evidence = sorted((project / "runs/recovery_learning_20261012/evaluation/units/evaluation").glob("*.json"))
    if len(evidence) != 12:
        raise ValueError("N33 opened root registry is incomplete")
    for path in evidence:
        row = read(path)["row"]
        old_roots.add(row["initial_state_sha256"])
        opened_seeds.add(row["reset_seed"])
        opened[path.relative_to(project).as_posix()] = proof(path)
    return old_roots, opened_seeds, opened


def audit_graph_draft(project):
    proposal = read(DRAFT)
    validate(proposal)
    # Freshness preparation is allowed before backend acceptance, without a freeze.
    eager = project / ".runtime/ab_b_local_20261110/cloud_native_001"
    parent = read(eager / "FREEZE.json")["spec"]
    accepted = read(eager / "ACCEPTANCE.json")
    roots, seeds, evidence = opened_registry(project, parent, accepted)
    old, old_seeds, old_physical, old_evidence = legacy_prefix(project)
    roots.update(old_physical)
    seeds.update(old_seeds)
    evidence.update(old_evidence)
    selected = {r["reset_seed"] for r in proposal["roots"]}
    if selected & seeds:
        raise ValueError("new Graph screen overlaps previously opened reset seeds")
    return dict(status="B02A_GRAPH_FRESH_SEEDS_AUDITED", execution_enabled=False,
        selected_reset_seeds=sorted(selected), excluded_reset_seeds=sorted(seeds),
        forbidden_reset_sha256=sorted(roots), evidence=evidence,
        old_contract_id=old["contract_id"], old_opened_ids=["b02a-r01", "b02a-r02"],
        physical_freshness="checked at actual reset and across shards; no physical calls in this audit",
        prior_consumption=dict(active_seconds_cap=1600, controls=1576, teacher_queries=94, teacher_nfe=2350),
        B02_caps=dict(active_seconds=21600, controls=168000, teacher_queries=5000),
        B02b="recompute actual cumulative remaining allowance before any B02b freeze")


def validate(proposal):
    graph = proposal.get("teacher_backend") == "cuda_graph_unet"
    schema = "ab-b-b02a-graph-prospective-v1" if graph else "ab-b-b02a-prospective-v1"
    if proposal["schema"] != schema or proposal["execution_enabled"] is not False:
        raise ValueError("expected the isolated prospective B02a proposal")
    roots = proposal["roots"]
    if len(roots) != 24 or len({r["id"] for r in roots}) != 24 or len({r["reset_seed"] for r in roots}) != 24:
        raise ValueError("the denominator is exactly 24 unique prospective roots")
    rng = [r["query_seed"] for r in roots] + [seed for r in roots for seed in r["sample_seeds"]]
    if len(rng) != 56 or len(set(rng)) != 56:
        raise ValueError("all 24 rollout and 32 cut seeds must be unique")
    for index, r in enumerate(roots, 1):
        if sorted(r["arm_order"]) != ["ddim25", "fte6"]:
            raise ValueError("every physical root requires both fixed policies")
        wanted = (120, 4) if index <= 8 else (None, 0)
        if (r["draw_at_step"], len(r["sample_seeds"])) != wanted:
            raise ValueError("fixed conditional draw assignment differs")
    shards = proposal["shards"]
    if [s["id"] for s in shards] != list(range(1, 7)):
        raise ValueError("six exact finite shard IDs required")
    for shard in shards:
        rows = [r for r in roots if r["shard"] == shard["id"]]
        draws = sum(len(r["sample_seeds"]) for r in rows)
        if (len(rows) != 4 or sum(r["arm_order"][0] == "ddim25" for r in rows) != 2
                or shard["limits"] != dict(controls=8000, physics_steps=400000,
                                           teacher_queries=668+draws, teacher_nfe=25*(668+draws)+(4 if graph else 0),
                                           **({"teacher_preparation_nfe": 4} if graph else {}),
                                           fte_queries=668, resets=8, optimizer_updates=0)):
            raise ValueError("B02a shard or budget arithmetic differs")
        if graph and (shard["active_seconds"], shard["lease_seconds"]) != (3200, 3400):
            raise ValueError("Graph screen requires six separate 3200-second active caps")
    totals = {key: sum(s["limits"][key] for s in shards)
              for key in ("controls", "physics_steps", "teacher_queries", "teacher_nfe", "fte_queries", "optimizer_updates")}
    totals["active_seconds"] = sum(s["active_seconds"] for s in shards)
    if totals != {k: proposal["totals"][k] for k in totals} or totals != dict(
            controls=48000, physics_steps=2400000, teacher_queries=4040, teacher_nfe=101024 if graph else 101000,
            fte_queries=4008, optimizer_updates=0, active_seconds=19200 if graph else 9600):
        raise ValueError("B02a finite budget differs from the registered matrix")
    if graph:
        legacy = read(TASK / "plans/ab_b/B02A_DRAFT.json")
        for key in ("task", "accelerator", "fte_seed", "teacher", "action_bounds_m", "screen", "min_free_bytes"):
            if proposal[key] != legacy[key]:
                raise ValueError("Graph screen changed original scientific semantics")
        if proposal.get("render_vendor") != "Mesa" or proposal["totals"].get("teacher_preparation_nfe") != 24:
            raise ValueError("Graph screen needs the qualified Mesa renderer and 24 preparation NFE")
    return totals


def admitted_parent(project):
    runtime = project / B01
    if not (runtime / "ACCEPTANCE.json").is_file():
        raise RuntimeError("B02a is closed until the exact B01 matrix and Drive archive are accepted")
    acceptance = read(runtime / "ACCEPTANCE.json")
    result = read(runtime / "drive_relay/AB_B_B01_RESULT.json")
    receipt = acceptance["publication"]
    freeze = read(runtime / "FREEZE.json")
    if (acceptance["status"] != "B01_NATIVE_QUALIFICATION_ACCEPTED"
            or acceptance["run_id"] != ("ab-b-b01-graph-mesa-so100-20261110-001" if GRAPH_MODE else "ab-b-b01-so100-20261110-001")
            or receipt["compute"]["kernel_id"] != (144308323 if GRAPH_MODE else 144225368) or receipt["compute"]["version"] != 1
            or receipt["uploaded"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or receipt["uploaded"]["sha256"] != result["archive"]["sha256"]
            or receipt["archive"]["sha256"] != result["archive"]["sha256"]
            or len(acceptance["matrix"]["cases"]) != 8
            or acceptance["matrix"] != result["matrix"]):
        raise ValueError("exact qualified B01 and its durable archive are required")
    if receipt["compute"]["run_id"] != freeze["run_id"] or not acceptance["B02_requires_own_freeze"]:
        raise ValueError("parent/child authorization differs")
    if proof(runtime / "notebook.ipynb") != freeze["notebook"]:
        raise ValueError("parent notebook drift")
    if GRAPH_MODE:
        counts = acceptance["counts"]
        if (freeze.get("render_vendor") != "Mesa" or freeze["spec"].get("teacher_backend") != "cuda_graph_unet"
                or acceptance["matrix"].get("teacher_backend") != "cuda_graph_unet"
                or counts.get("teacher_preparation_nfe") != 8
                or counts["teacher_nfe"] != 25 * counts["teacher_queries"] + 8
                or (counts["controls"], counts["teacher_queries"]) != (416, 32)
                or counts.get("pending") is not None):
            raise ValueError("exact Mesa Graph restore and preparation accounting required")
    return freeze, acceptance


def validate_student_state(proposal):
    import math

    if proposal["schema"] != "ab-b-student-state-correction-draft-v1" or proposal["execution_enabled"] is not False:
        raise ValueError("student-state diagnosis needs an unexecuted independent draft")
    roots = proposal["root_order"]
    if [r["root_id"] for r in roots] != ["b02ag-r02", "b02ag-r19", "b02ag-r20", "b02ag-r21"]:
        raise ValueError("student-state diagnosis must retain all four selected roots")
    for row in roots:
        expected_cut = max(120, 6 * math.ceil(row["recorded_error_plateau_first_control"] / 6))
        if row["cut_after_executed_control"] != expected_cut or row["remaining_controls_per_branch"] != 1000 - expected_cut:
            raise ValueError("student-state cut or original deadline differs")
        if row["teacher_queries_max"] != math.ceil((1000 - expected_cut) / 6):
            raise ValueError("student-state query reservation differs")
    controls = sum(r["cut_after_executed_control"] + 2 * r["remaining_controls_per_branch"] for r in roots)
    queries = sum(r["teacher_queries_max"] for r in roots)
    limits = proposal["limits"]
    required = dict(controls=controls, physics_steps=50 * controls, teacher_queries=queries,
                    teacher_nfe=25 * queries + 4, teacher_preparation_nfe=4, fte_queries=668,
                    captures=4, restores=8, resets=4, optimizer_updates=0, active_seconds=4000,
                    archive_cap_bytes=64 * 1024**2, automatic_replay=False, cloud_worker_processes=1)
    if limits != required or (controls, queries) != (6992, 500):
        raise ValueError("student-state diagnosis finite budget differs")
    if (proposal["parent_screen_status"], proposal["existing_method_status"], proposal["fte_seed"],
            proposal["absolute_last_control"], proposal["action_bounds_m"]) != (
            "INCONCLUSIVE", "NOT_DISTINCT", 6101, 1000, [[.075, -.17], [.39, .17]]):
        raise ValueError("student-state diagnosis changed an old gate or task")
    return required


def student_state_references(project, proposal):
    import base64
    import io
    import tarfile
    import zlib

    references = {}
    parent = project / ".runtime/ab_b_local_20261110/b02a_graph"
    for shard in sorted({r["source_shard"] for r in proposal["root_order"]}):
        compact = read(parent / f"shard_{shard:02d}/drive_relay/{OUTPUT}")
        acceptance = read(parent / f"shard_{shard:02d}/ARCHIVE_ACCEPTANCE.json")
        if (acceptance["status"] != "B02A_SHARD_ARCHIVED" or acceptance["provider_readback"] != "FULL_BYTE_SHA256_PASS"
                or compact["contract_id"] != proposal["parent_contract_id"]):
            raise ValueError("student-state source archive is unqualified")
        archive = compact["archive"]
        run = f"ab-b-b02a-{proposal['parent_contract_id'][:12]}-s{shard:02d}"
        remote = f"gdrive:doastra-ab-b-20261110/doastra_ab_b_{run}_{archive['sha256'][:16]}.tar"
        response = subprocess.run(["rclone", "cat", remote], capture_output=True, timeout=120)
        if response.returncode or len(response.stdout) != archive["bytes"] or sha256(response.stdout).hexdigest() != archive["sha256"]:
            raise ValueError("student-state source archive byte proof failed")
        with tarfile.open(fileobj=io.BytesIO(response.stdout), mode="r:") as tar:
            for root in (r for r in proposal["root_order"] if r["source_shard"] == shard):
                row = next(r for r in compact["episodes"] if r["root_id"] == root["root_id"] and r["arm"] == "fte6")
                teacher = next(r for r in compact["episodes"] if r["root_id"] == root["root_id"] and r["arm"] == "ddim25")
                if (row["status"], teacher["status"], row["physical_root_sha256"], teacher["physical_root_sha256"]) != (
                        "TIMEOUT", "SUCCESS", root["physical_root_sha256"], root["physical_root_sha256"]):
                    raise ValueError("student-state paired selection differs")
                body = tar.extractfile(f"{root['root_id']}_fte6_TRACE.jsonl").read()
                if len(body) != row["trace_bytes"] or sha256(body).hexdigest() != root["source_fte_trace_sha256"]:
                    raise ValueError("student-state trace byte proof failed")
                events = [json.loads(line) for line in body.splitlines()]
                references[root["root_id"]] = dict(
                    reset=events[0], controls=[r for r in events if r["kind"] == "control"],
                    queries={str(r["step"]): {k: r[k] for k in (
                        "raw_sha256", "served_sha256", "observation_sha256", "eligible_lanes")}
                             for r in events if r["kind"] == "query"})
    raw = json.dumps(references, separators=(",", ":"), allow_nan=False).encode()
    return base64.b64encode(zlib.compress(raw, 9)).decode(), sha256(raw).hexdigest()


def freeze_student_state(project, target, proposal):
    limits = validate_student_state(proposal)
    if target.exists() or (project / "STOP").exists() or (target.parent / "STOP").exists():
        raise RuntimeError("student-state diagnosis needs a new target without STOP")
    upstream, accepted = admitted_parent(project)
    parent = read(project / ".runtime/ab_b_local_20261110/b02a_graph/CONTRACT_FROZEN.json")
    if parent["contract_id"] != proposal["parent_contract_id"]:
        raise ValueError("student-state parent contract differs")
    for root in proposal["root_order"]:
        original = next(r for r in parent["roots"] if r["id"] == root["root_id"])
        if root["reset_seed"] != original["reset_seed"] or root["source_shard"] != original["shard"]:
            raise ValueError("student-state root source or reset seed differs")
    for name, pin in proposal["source_proofs"].items():
        if proof(TASK / "reports/ab_b/B02a" / name)["sha256"] != pin:
            raise ValueError("student-state scientific source changed")
    budget = read(TASK / "reports/ab_b/B02a/GRAPH_ACTIVE_BUDGET_001.json")
    for row in budget["sources"]:
        if proof(project / row["source"])["sha256"] != row["source_sha256"]:
            raise ValueError("student-state cumulative cost evidence changed")
    if (budget["recorded_active_seconds"] + limits["active_seconds"] > 21600
            or budget["controls_actual_or_conservative_upper"] + limits["controls"] > 168000
            or budget["teacher_queries_conservative_upper"] + limits["teacher_queries"] > 5000):
        raise ValueError("student-state diagnosis exceeds its B02 parent allowance")
    paths = source_paths(project)
    pins = {name: sha256(path.read_text(encoding="utf8").encode()).hexdigest() for name, path in paths.items()}
    for name in set(FILES) & set(upstream["sources_sha256"]):
        if pins[name] != upstream["sources_sha256"][name]:
            raise ValueError("student-state diagnosis changed B01-qualified runtime code")
    spec = {k: parent[k] for k in (
        "teacher_manifest_sha256", "teacher_sha256", "environment_manifest_sha256", "native_environment",
        "native_packet", "mujoco_library_sha256", "heads_manifest_sha256", "so100_files", "head_files",
        "teacher_files", "encoder_tensor_sha256", "accelerator", "min_free_bytes")}
    references, reference_sha = student_state_references(project, proposal)
    spec.update(proposal)
    spec.pop("root_order")
    spec.update(schema="ab-b-student-state-frozen-v1", execution_enabled=True,
                diagnostic_type="student_state_correction", teacher_backend="cuda_graph_unet", render_vendor="Mesa",
                roots=proposal["root_order"], sources=SOURCES, sources_sha256=pins,
                reference_rows_zlib_base64=references, reference_rows_sha256=reference_sha,
                snapshot_cap_bytes=12 * 1024**2,
                B01_acceptance=proof(project / B01 / "ACCEPTANCE.json"),
                B01_archive_sha256=accepted["publication"]["uploaded"]["sha256"],
                shards=[dict(id=1, active_seconds=4000, lease_seconds=4200,
                             archive_cap_bytes=64 * 1024**2, limits=limits)],
                compiled_utc=datetime.now(timezone.utc).isoformat())
    spec["contract_id"] = sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    write(target, spec)
    return spec


def freeze(project, target):
    proposal = read(DRAFT)
    if proposal.get("schema") == "ab-b-student-state-correction-draft-v1":
        return freeze_student_state(project, target, proposal)
    if GRAPH_MODE and (target.exists() or (project / "STOP").exists() or (target.parent / "STOP").exists()):
        raise RuntimeError("Graph freeze requires a new independent target without STOP")
    validate(proposal)
    upstream, accepted = admitted_parent(project)
    parent = upstream["spec"]
    spec = {k: parent[k] for k in (
        "teacher_manifest_sha256", "teacher_sha256", "environment_manifest_sha256", "native_environment",
        "native_packet", "mujoco_library_sha256", "heads_manifest_sha256", "so100_files", "head_files",
        "teacher_files", "encoder_tensor_sha256",
    )}
    if proposal["accelerator"] != parent["accelerator"] or proposal["action_bounds_m"] != parent["action_bounds_m"]:
        raise ValueError("B02a device or action semantics differ from B01")
    paths = source_paths(project)
    pins = {k: sha256(p.read_text(encoding="utf8").encode()).hexdigest() for k, p in paths.items()}
    for name in set(FILES) & set(upstream["sources_sha256"]):
        if pins[name] != upstream["sources_sha256"][name]:
            raise ValueError("B01-qualified serving/native source drift")
    old_roots = set(parent["forbidden_reset_sha256"])
    old_roots.update(row["physical_root_sha256"] for row in accepted["matrix"]["cases"])
    opened_seeds = {r["reset_seed"] for r in parent["cases"]}
    opened = {}
    for relative in OPENED_RESET_REGISTRIES:
        path = project / relative
        data = read(path)
        rows = data["resets"]
        if len(rows) != data["count"]:
            raise ValueError("opened reset registry is incomplete")
        old_roots.update(r["initial_state_sha256"] for r in rows)
        opened_seeds.update(r["seed"] for r in rows + data["substituted"])
        opened[relative] = proof(path)
    n33 = project / "runs/recovery_learning_20261012/evaluation/units/evaluation"
    evidence = sorted(n33.glob("*.json"))
    if len(evidence) != 12:
        raise ValueError("N33 opened root registry is incomplete")
    for path in evidence:
        row = read(path)["row"]
        old_roots.add(row["initial_state_sha256"])
        opened_seeds.add(row["reset_seed"])
        opened[path.relative_to(project).as_posix()] = proof(path)
    if {r["reset_seed"] for r in proposal["roots"]} & opened_seeds:
        raise ValueError("B02a prospective keys overlap opened historical roots")
    if GRAPH_MODE:
        audit = audit_graph_draft(project)
        old_roots.update(audit["forbidden_reset_sha256"])
        opened.update(audit["evidence"])
    spec.update(proposal)
    spec.update(schema="ab-b-b02a-graph-frozen-v1" if GRAPH_MODE else "ab-b-b02a-frozen-v1", execution_enabled=True,
                forbidden_reset_sha256=sorted(old_roots), sources=SOURCES, sources_sha256=pins,
                opened_registry_files=opened,
                B01_acceptance=proof(project / B01 / "ACCEPTANCE.json"),
                B01_archive_sha256=accepted["publication"]["uploaded"]["sha256"],
                compiled_utc=datetime.now(timezone.utc).isoformat())
    spec.pop("reason")
    spec["contract_id"] = sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    write(target, spec)
    return spec


def cloud_job(spec, shard):
    import signal
    import tarfile
    import tempfile
    import time
    from a02_cloud_native import digest, exact_file
    from a02_cloud_runtime import setup

    working = Path("/kaggle/working")
    out = working / "B02A_EVIDENCE"
    started = time.monotonic()
    stage = spec["shards"][shard - 1]
    deadline = started + stage["active_seconds"]
    failure = None

    def timeout(*_):
        raise TimeoutError("B02a shard deadline")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(stage["active_seconds"])
    try:
        if datetime.now(timezone.utc) >= datetime.fromisoformat(spec["latest_compute_start_utc"]):
            raise TimeoutError("frozen Kaggle start window expired")
        with tempfile.TemporaryDirectory(prefix="ab-b-b02a-", dir=working) as tmp:
            scratch = Path(tmp)
            python, env, scene, teacher, _ = setup(spec, scratch)
            if spec.get("teacher_backend") == "cuda_graph_unet":
                icd = scratch / "selected_egl.json"
                write(icd, dict(file_format_version="1.0.0", ICD=dict(library_path="/usr/lib/x86_64-linux-gnu/libEGL_mesa.so.0")))
                env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(icd)
            heads = exact_file(Path("/kaggle/input"), "AB_A_FTE_MANIFEST.json", spec["heads_manifest_sha256"])
            for relative, pin in spec["so100_files"].items():
                member = scene / relative
                if member.stat().st_size != pin["bytes"] or digest(member) != pin["sha256"]:
                    raise ValueError("the bound SO100 wrapper/scene differs")
            spec_path = scratch / "CONTRACT.json"
            write(spec_path, {k: v for k, v in spec.items() if k != "native_lock_function"})
            code = ("import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
                    "runpy.run_module('ab_b.b02a_worker',run_name='__main__')")
            command = [str(python), "-I", "-B", "-c", code, str(source_root),
                       str(spec_path), str(shard), str(out), str(scene / "environment/src"),
                       str(scene / "environment/model/human_env.xml"), str(teacher.parent), str(heads.parent),
                       str(deadline)]
            subprocess.run(command, check=True, env=env, timeout=max(1, deadline - time.monotonic()))
    except Exception as error:
        failure = {"type": type(error).__name__}
    finally:
        signal.alarm(0)

    out.mkdir(exist_ok=True)
    compact = out / "SHARD_RESULT.json"
    if compact.exists():
        result = read(compact)
    else:
        ledger = out / "LEDGER.json"
        counts = read(ledger) if ledger.exists() else {"counts": {}, "pending": "worker_not_committed"}
        pattern = "*_DIAGNOSTIC.json" if spec.get("diagnostic_type") == "student_state_correction" else "*_RESULT.json"
        result = {"contract_id": spec["contract_id"], "shard": shard,
                  "episodes": [read(p) for p in sorted(out.glob(pattern))],
                  "samples": [read(p) for p in sorted(out.glob("*_SAMPLES.json"))],
                  "counts": counts["counts"], "pending": counts["pending"], "automatic_replay": False}
    if result["contract_id"] != spec["contract_id"] or result["shard"] != shard:
        raise ValueError("shard result belongs to another B02a contract")
    result.update(failure=failure, elapsed_seconds=time.monotonic()-started)
    if spec.get("diagnostic_type") == "student_state_correction":
        planned = [r["root_id"] for r in spec["roots"]]
        committed = {r["root_id"] for r in result["episodes"]}
        uncommitted = [root for root in planned if root not in committed and (
            (out / f"{root}_DIAGNOSTIC_TRACE.jsonl").exists() or (out / f"{root}_CUT.npz").exists()
            or str(result["pending"]).startswith(root + " "))]
        result.update(diagnostic_type="student_state_correction", planned_root_ids=planned,
                      started_uncommitted_roots=uncommitted,
                      not_run_roots=[root for root in planned if root not in committed and root not in uncommitted])
    write(out / "TERMINAL.json", result)
    files = sorted(p for p in out.iterdir() if p.is_file())
    members = [{"path": p.name, **proof(p)} for p in files]
    cap = stage["archive_cap_bytes"]
    if sum(512 + ((m["bytes"] + 511)//512)*512 for m in members)+10240 > cap:
        raise RuntimeError("bounded B02a evidence archive exceeded its cap")
    archive = working / spec["archive_name"]
    with tarfile.open(archive, "x", format=tarfile.USTAR_FORMAT) as tar:
        for path in files:
            if path.is_symlink() or len(path.name.encode()) > 100:
                raise ValueError("unexpected evidence member")
            tar.add(path, arcname=path.name, recursive=False)
    if archive.stat().st_size > cap:
        raise RuntimeError("bounded B02a evidence archive exceeded its cap")
    result["archive"] = {"name": archive.name, **proof(archive), "members": members}
    write(working / spec["result_name"], result)


def build_notebook(project, frozen, shard, target):
    from datetime import timedelta
    upstream, accepted = admitted_parent(project)
    if frozen["B01_acceptance"] != proof(project / B01 / "ACCEPTANCE.json"):
        raise ValueError("B01 acceptance changed after B02a freeze")
    raw = {k: v for k, v in frozen.items() if k != "contract_id"}
    if frozen["contract_id"] != sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest():
        raise ValueError("frozen B02a contract bytes differ")
    if GRAPH_MODE:
        book = read(project / B01 / "notebook.ipynb")
        tree = ast.parse("\n".join("".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "cloud_body"]
        if len(calls) != 1:
            raise ValueError("qualified notebook has an ambiguous runtime spec")
        native_lock = ast.literal_eval(calls[0].args[0])["native_lock_function"]
    else:
        old = read(project / ".runtime/ab_a_cloud/ab_a_a02_native_20261110_005/SAVE_ATTEMPT.json")
        native_lock = old["spec"]["native_lock_function"]
    spec = dict(frozen, native_lock_function=native_lock,
                result_name=OUTPUT, archive_name=ARCHIVE,
                latest_compute_start_utc=(datetime.now(timezone.utc)+timedelta(hours=3)).isoformat())
    if GRAPH_MODE:
        embedded = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                try:
                    value = ast.literal_eval(node)
                except (ValueError, TypeError):
                    continue
                if set(value) == set(MODULES) and all(isinstance(v, str) for v in value.values()):
                    embedded.append(value)
        if len(embedded) != 1:
            raise ValueError("qualified notebook has an ambiguous inherited runtime")
        inherited = embedded[0]
    else:
        inherited = {name: subprocess.check_output(
            ["git", "show", f"{ENV_COMMIT}:research/ab_a/{name}"], cwd=project).decode("utf8") for name in MODULES}
    sources = {name: path.read_text(encoding="utf8") for name, path in source_paths(project).items()}
    if {k: sha256(v.encode()).hexdigest() for k, v in sources.items()} != frozen["sources_sha256"]:
        raise ValueError("B02a execution source changed after freeze")
    code = (
        "from datetime import datetime, timezone\nimport hashlib, json, subprocess, sys, tempfile\nfrom pathlib import Path\n"
        + inspect.getsource(read) + "\n" + inspect.getsource(write) + "\n" + inspect.getsource(proof) + "\n"
        + inspect.getsource(cloud_job) + "\n"
        + "with tempfile.TemporaryDirectory(prefix='ab-b-b02a-code-') as tmp:\n"
        + "    source_root = Path(tmp)\n"
        + f"    for name, source in {inherited!r}.items():\n"
        + "        (source_root/name).write_text(source, encoding='utf8')\n"
        + "    (source_root/'ab_b').mkdir()\n"
        + f"    for name, source in {sources!r}.items():\n"
        + "        (source_root/'ab_b'/name).write_text(source, encoding='utf8')\n"
        + "    sys.path.insert(0, str(source_root))\n"
        + f"    cloud_job({spec!r}, {shard})\n"
    )
    compile(code, f"ab-b-b02a-{shard}", "exec")
    target.mkdir(exist_ok=False)
    notebook = target / "notebook.ipynb"
    write(notebook, dict(nbformat=4, nbformat_minor=5, metadata={"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"}},
        cells=[dict(cell_type="code", id=f"ab-b-b02a-{shard}", execution_count=None,
                    metadata={}, outputs=[], source=code.splitlines(True))]))
    intent = dict(contract_id=frozen["contract_id"], shard=shard, sources=SOURCES,
                  ref=shard_ref(frozen, shard),
                  notebook=proof(notebook), latest_compute_start_utc=spec["latest_compute_start_utc"],
                  frozen_B01_archive=accepted["publication"]["uploaded"]["sha256"], automatic_replay=False)
    write(target / "SHARD_PREPARED.json", intent)
    return intent


def refresh_unsent_shard(project, frozen, shard, target):
    """Replace an expired preparation while preserving the same science and prior bytes."""
    root = (project / B02A).resolve(strict=True)
    if target.resolve(strict=True) != root / f"shard_{shard:02d}" or target.is_symlink():
        raise ValueError("B02a refresh requires the canonical prepared shard")
    if (project / "STOP").exists() or (root / "STOP").exists():
        raise RuntimeError("STOP applies to B02a preparation")
    if {path.name for path in target.iterdir()} != {"SHARD_PREPARED.json", "notebook.ipynb"}:
        raise RuntimeError("reconcile any prior intent or extra artifact before refreshing")
    previous = read(target / "SHARD_PREPARED.json")
    ref = shard_ref(frozen, shard)
    if ((previous["contract_id"], previous["shard"], previous["ref"], previous["notebook"]) !=
            (frozen["contract_id"], shard, ref, proof(target / "notebook.ipynb"))
            or previous["automatic_replay"] is not False):
        raise ValueError("expired B02a preparation does not match the frozen shard")
    if datetime.now(timezone.utc) < datetime.fromisoformat(previous["latest_compute_start_utc"]):
        raise RuntimeError("the current unsent B02a window is still valid")
    history = root / "expired_preparations"
    history.mkdir(exist_ok=True)
    if history.resolve(strict=True) != history or history.is_symlink():
        raise ValueError("B02a preparation history must remain inside the exact runtime")
    suffix = f"shard_{shard:02d}_{previous['notebook']['sha256'][:16]}"
    archived = history / suffix
    staging = history / f"{suffix}_replacement"
    if archived.exists() or staging.exists():
        raise RuntimeError("reconcile the existing exact B02a preparation transition")
    prepared = build_notebook(project, frozen, shard, staging)
    if (prepared["contract_id"], prepared["shard"], prepared["ref"]) != (frozen["contract_id"], shard, ref):
        raise ValueError("replacement B02a preparation identity differs")
    target.rename(archived)
    try:
        staging.rename(target)
    except OSError:
        if not target.exists():
            archived.rename(target)
        raise
    return dict(prepared, expired_preparation=archived.relative_to(root).as_posix())


def relay_module(project):
    source = (project / SHARED_RELAY).resolve(strict=True)
    sys.path.insert(0, str(source))
    try:
        import drive_relay
    finally:
        sys.path.pop(0)
    if Path(drive_relay.__file__).resolve() != source / RELAY_FILES[0]:
        raise ValueError("B02a requires the scoped shared relay checkout")
    return drive_relay


def relay_identity(project, frozen):
    _, accepted = admitted_parent(project)
    parent = project / B01
    parent_proof = proof(parent / "ACCEPTANCE.json")
    if parent_proof != frozen["B01_acceptance"]:
        raise ValueError("B01 acceptance changed after B02a freeze")
    destination = read(parent / "DRIVE_BINDING.json")
    if destination["folder_id"] != accepted["publication"]["folder_id"]:
        raise ValueError("B02a must use the independently verified private B Drive folder")
    return dict(contract_id=frozen["contract_id"], status="B02A_PRIVATE_RELAY_BOUND",
                source_result=OUTPUT, source_archive=ARCHIVE, cap_bytes=64 * 1024**2,
                destination_verified_private=True, folder_id=destination["folder_id"],
                folder_name=destination["name"], B01_acceptance=parent_proof, automatic_replay=False,
                shared_sources={name: proof(project / SHARED_RELAY / name) for name in RELAY_FILES})


def bind_relay(project, frozen, folder, ancestor):
    if not re.fullmatch(r"[a-f0-9]{40}", ancestor or ""):
        raise ValueError("an exact private shared relay ancestor SHA is required")
    relay = relay_module(project)
    branch = "codex/ab-b-20261110"
    if relay.command(project, "gh", "repo", "view", relay.REPO, "--json", "isPrivate", "--jq", ".isPrivate") != "true":
        raise ValueError("B02a needs the verified private GitHub repository")
    remote = relay.github_git(project, f"ref/heads/{branch}")
    if (remote["ref"], remote["object"]["sha"]) != (f"refs/heads/{branch}", ancestor):
        raise ValueError("B02a shared relay ancestor differs from its exact private ref")
    relay.command(project, "git", "cat-file", "-e", f"{ancestor}^{{tree}}")
    binding = dict(relay_identity(project, frozen), ancestor=ancestor, ancestor_branch=branch)
    relay.write_json(folder / "PRIVATE_RELAY_BINDING.json", binding)
    return binding


def revise_student_state_relay(project, frozen, folder):
    if frozen.get("diagnostic_type") != "student_state_correction":
        raise ValueError("Relay revision is scoped to the saved student-state diagnosis")
    target = folder / "shard_01"
    ref, kernel, notebook_sha = saved_shard(frozen, 1, target)
    if (target / "drive_relay/TRANSFER_ATTEMPT.json").exists():
        raise RuntimeError("Reconcile the original transfer attempt before revising transport")
    original_path = folder / "PRIVATE_RELAY_BINDING.json"
    original = read(original_path)
    updated = relay_identity(project, frozen)
    before, after = original["shared_sources"], updated["shared_sources"]
    if (any(original.get(key) != value for key, value in updated.items() if key != "shared_sources")
            or before["drive_relay_worker.py"] != after["drive_relay_worker.py"]
            or before["drive_relay.py"] == after["drive_relay.py"]):
        raise ValueError("Only the local diagnostic archive manifest validator may change")
    revision = dict(contract_id=frozen["contract_id"], original_binding=proof(original_path),
                    ref=ref, kernel_id=kernel, version=1, notebook_sha256=notebook_sha,
                    shared_sources=after, automatic_replay=False,
                    reason="Verify student-state row, trace and cut manifest without changing the saved compute")
    write(folder / "PRIVATE_RELAY_REVISION.json", revision)
    return revision


def checked_relay(project, frozen, folder, *, allow_delivery_revision=False):
    original_path = folder / "PRIVATE_RELAY_BINDING.json"
    binding = read(original_path)
    expected = relay_identity(project, frozen)
    revision_path = folder / "PRIVATE_RELAY_REVISION.json"
    if allow_delivery_revision and frozen.get("diagnostic_type") == "student_state_correction" and revision_path.is_file():
        revision = read(revision_path)
        ref, kernel, notebook_sha = saved_shard(frozen, 1, folder / "shard_01")
        if ((revision["contract_id"], revision["original_binding"], revision["ref"], revision["kernel_id"],
             revision["version"], revision["notebook_sha256"], revision["automatic_replay"]) !=
                (frozen["contract_id"], proof(original_path), ref, kernel, 1, notebook_sha, False)
                or revision["shared_sources"]["drive_relay_worker.py"] != binding["shared_sources"]["drive_relay_worker.py"]):
            raise ValueError("Student-state relay revision differs from the original saved identity")
        binding["shared_sources"] = revision["shared_sources"]
    if any(binding.get(key) != value for key, value in expected.items()):
        raise ValueError("B02a private archive binding differs from the frozen shared relay and B01 acceptance")
    if (binding.get("ancestor_branch") != "codex/ab-b-20261110"
            or not re.fullmatch(r"[a-f0-9]{40}", binding.get("ancestor", ""))):
        raise ValueError("B02a archive ancestor binding is invalid")
    return binding


def verify_refreshable_delivery(project, binding):
    """Admit compute only after a fresh scoped token reaches the private folder."""
    relay = relay_module(project)
    try:
        drive = relay.drive_session(project)
        with drive.session:
            drive.access_token = ""
            relay.probe_folder(drive, binding["folder_id"], binding["folder_name"])
            if drive.expiry <= time.time() + 1200:
                raise ValueError("fresh Drive access expires too soon")
    except Exception as error:
        raise DeliveryUnavailable(f"B02a Drive refresh or private folder probe failed ({type(error).__name__})") from None


def saved_shard(frozen, shard, target):
    prepared = read(target / "SHARD_PREPARED.json")
    attempt = read(target / "SAVE_ATTEMPT.json")
    saved = read(target / "SAVE_RESPONSE.json")
    ref = shard_ref(frozen, shard)
    notebook = proof(target / "notebook.ipynb")
    if (any((record["contract_id"], record["shard"], record["ref"], record["notebook"]) !=
            (frozen["contract_id"], shard, ref, notebook) or record["automatic_replay"] is not False
            for record in (prepared, attempt))
            or saved["ref"].removeprefix("/code/").lstrip("/") != ref or saved["versionNumber"] != 1
            or type(saved["kernelId"]) is not int or saved["kernelId"] <= 0):
        raise ValueError("B02a must reconcile the exact submitted private shard identity")
    return ref, saved["kernelId"], notebook["sha256"]


def publish_shard(project, frozen, shard, target, hosted):
    ref, kernel, notebook_sha = saved_shard(frozen, shard, target)
    binding = checked_relay(project, frozen, target.parent, allow_delivery_revision=True)
    if any(path.exists() for path in (project / "STOP", target.parent / "STOP", target / "STOP")):
        raise RuntimeError("STOP applies to B02a shard publication")
    relay = relay_module(project)
    args = SimpleNamespace(ref=ref, kernel_id=kernel, version=1, run_folder=target,
                           run_id=f"ab-b-b02a-{frozen['contract_id'][:12]}-s{shard:02d}",
                           notebook_sha256=notebook_sha, folder_id=binding["folder_id"],
                           folder_name=binding["folder_name"], ancestor=binding["ancestor"],
                           ancestor_branch=binding["ancestor_branch"], hosted_admission=hosted,
                           contract_id=frozen["contract_id"], shard=shard)
    with relay.writer(target / "drive_relay"):
        relay.write_json(target / "DRIVE_BINDING.json", dict(folder_id=args.folder_id, name=args.folder_name))
        return relay.dispatch(project, target, args)


def observe_shard(project, frozen, shard, target):
    ref, kernel, notebook_sha = saved_shard(frozen, shard, target)
    binding = checked_relay(project, frozen, target.parent, allow_delivery_revision=True)
    relay = relay_module(project)
    output = target / "drive_relay"
    with relay.writer(output):
        intent = read(output / "TRANSFER_ATTEMPT.json")
        compute = intent["compute"]
        if (intent.get("contract_id"), intent.get("shard"), intent["notebook_sha256"], intent["folder_id"],
                compute["ref"], compute["kernel_id"], compute["version"], compute["run_id"]) != (
                frozen["contract_id"], shard, notebook_sha, binding["folder_id"], ref, kernel, 1,
                f"ab-b-b02a-{frozen['contract_id'][:12]}-s{shard:02d}"):
            raise ValueError("B02a transfer intent belongs to another saved shard")
        receipt_path = output / "TRANSFER_RECEIPT.json"
        receipt = read(receipt_path) if receipt_path.is_file() else relay.observe(project, target)
        if receipt["status"] != "FULL_BYTE_SHA256_PASS":
            return receipt
        compact = proof(output / OUTPUT)
        if (receipt["compute"] != compute or receipt["folder_id"] != binding["folder_id"]
                or receipt["compact_results"] != [dict(name=OUTPUT, **compact)]
                or receipt["uploaded"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"
                or receipt["uploaded"]["sha256"] != intent["archive"]["sha256"]
                or receipt["automatic_replay"] is not False):
            raise ValueError("B02a publication proof differs from the exact saved shard")
        accepted = dict(status="B02A_SHARD_ARCHIVED", contract_id=frozen["contract_id"], shard=shard,
                        provider_readback="FULL_BYTE_SHA256_PASS", compute=compute,
                        compact_result=compact, publication=proof(receipt_path), uploaded=receipt["uploaded"],
                        automatic_replay=False)
        relay.write_json(target / "ARCHIVE_ACCEPTANCE.json", accepted)
        return accepted


def submit_shard(project, frozen, shard, target):
    """Submit one exact Save only after its durable relay route and prior prefix."""
    sys.path.insert(0, str(project))
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.kaggle_adapter_20261024.account import authenticated_api, normalized_quota
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType

    admitted_parent(project)
    if frozen["B01_acceptance"] != proof(project / B01 / "ACCEPTANCE.json"):
        raise ValueError("B01 acceptance changed after B02a freeze")
    prep = read(target / "SHARD_PREPARED.json")
    notebook = target / "notebook.ipynb"
    ref = shard_ref(frozen, shard)
    if (prep["notebook"] != proof(notebook) or prep["ref"] != ref
            or prep["contract_id"] != frozen["contract_id"] or prep["shard"] != shard):
        raise ValueError("frozen B02a shard identity changed")
    if any(p.exists() for p in (project / "STOP", target.parent / "STOP", target / "STOP", target / "SAVE_ATTEMPT.json")):
        raise RuntimeError("STOP or a prior B02a Save intent must be reconciled")
    if datetime.now(timezone.utc) >= datetime.fromisoformat(prep["latest_compute_start_utc"]):
        raise RuntimeError("the exact B02a Save window expired")
    for i in range(1, shard):
        earlier = target.parent / f"shard_{i:02d}"
        prefix = read(earlier / "ARCHIVE_ACCEPTANCE.json")
        if (prefix["status"] != "B02A_SHARD_ARCHIVED" or prefix["contract_id"] != frozen["contract_id"]
                or prefix["shard"] != i or prefix["provider_readback"] != "FULL_BYTE_SHA256_PASS"
                or prefix["compact_result"] != proof(earlier / "drive_relay" / OUTPUT)
                or prefix["publication"] != proof(earlier / "drive_relay/TRANSFER_RECEIPT.json")):
            raise ValueError("reconcile the exact previous B02a shard before advancing")
    relay = checked_relay(project, frozen, target.parent)
    verify_refreshable_delivery(project, relay)
    api = authenticated_api()
    for reference in SOURCES:
        slug, version = reference.rsplit("/", 1)
        if metadata(api, slug) != {"private": True, "version": int(version)}:
            raise ValueError("the exact private B02a mount changed")
    lease = frozen["shards"][shard - 1]["lease_seconds"]
    with api.build_kaggle_client() as client:
        quota = normalized_quota(client.kernels.kernels_api_client.get_accelerator_quota_statistics())["gpuQuota"]
    total, used, reserved = [float(quota[k].removesuffix("s")) for k in
                             ("totalTimeAllowed", "timeUsed", "timeReserved")]
    if quota.get("isPayToScaleEnabled") is True or total-used-reserved < lease:
        raise RuntimeError("free GPU quota is below the frozen B02a shard requirement")
    absence = targeted_absence(api, ref, {"ref": "lotus30/doastra-ab-b-so100-preflight-20261110-001"})
    write(target / "SAVE_ATTEMPT.json", dict(ref=ref, shard=shard, contract_id=frozen["contract_id"],
                                             quota=quota, notebook=prep["notebook"], absence=absence,
                                             at=datetime.now(timezone.utc).isoformat(), automatic_replay=False))
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = ref, ref.split("/")[1]
    request.text = notebook.read_text(encoding="utf8")
    request.language, request.kernel_type, request.is_private = "python", "notebook", True
    request.enable_gpu, request.enable_tpu, request.enable_internet = True, False, False
    request.machine_shape, request.session_timeout_seconds = "NvidiaTeslaT4", lease
    request.dataset_data_sources = SOURCES
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    write(target / "SAVE_RESPONSE.json", saved)
    if saved["versionNumber"] != 1 or saved["ref"].removeprefix("/code/").lstrip("/") != ref:
        raise ValueError("unexpected provider Save, exact reconciliation required")
    return {key: saved[key] for key in ("ref", "kernelId", "versionNumber")}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("verify-draft", "audit-draft", "freeze", "prepare-shard", "refresh-unsent-shard",
                                          "bind-relay", "revise-student-relay", "submit-shard", "publish-shard", "observe-shard"))
    cli.add_argument("--project-root", type=Path, required=True)
    cli.add_argument("--contract", type=Path)
    cli.add_argument("--shard", type=int, choices=range(1, 7))
    cli.add_argument("--backend", choices=("eager", "graph-mesa"), default="eager")
    cli.add_argument("--purpose", choices=("screen", "student-state"), default="screen")
    cli.add_argument("--ancestor")
    cli.add_argument("--hosted-admission", action="store_true")
    args = cli.parse_args()
    if args.backend == "graph-mesa":
        configure_graph()
    if args.purpose == "student-state":
        if args.backend != "graph-mesa":
            cli.error("student-state diagnosis requires the qualified graph-mesa backend")
        configure_student_state()
    project = args.project_root.resolve(strict=True)
    sys.path.insert(0, str(project))
    if args.operation == "audit-draft":
        if not GRAPH_MODE:
            cli.error("audit-draft selects the independent graph-mesa proposal")
        result = audit_graph_draft(project)
    elif args.operation == "verify-draft":
        validator = validate_student_state if args.purpose == "student-state" else validate
        result = {"status": "B02A_DRAFT_VALID", "limits": validator(read(DRAFT)), "execution_enabled": False}
    else:
        folder = project / B02A
        folder.mkdir(exist_ok=True)
        target = folder / "CONTRACT_FROZEN.json"
        if args.operation == "freeze":
            spec = freeze(project, target)
            result = {"status": "B02A_FROZEN", "contract_id": spec["contract_id"]}
        elif args.operation == "bind-relay":
            result = bind_relay(project, read(target), folder, args.ancestor)
        elif args.operation == "revise-student-relay":
            result = revise_student_state_relay(project, read(target), folder)
        else:
            if args.shard is None or (args.contract is not None and args.contract.resolve() != target):
                cli.error("select a shard and the exact B02a frozen contract")
            operations = {"prepare-shard": build_notebook, "refresh-unsent-shard": refresh_unsent_shard,
                          "submit-shard": submit_shard,
                          "publish-shard": publish_shard, "observe-shard": observe_shard}
            shard_args = (project, read(target), args.shard, folder / f"shard_{args.shard:02d}")
            if args.operation == "publish-shard":
                shard_args += (args.hosted_admission,)
            try:
                relay = relay_module(project)
                with relay.writer(folder / f"control_shard_{args.shard:02d}"):
                    result = operations[args.operation](*shard_args)
            except DeliveryUnavailable as error:
                raise SystemExit(str(error)) from None
            except Exception as error:
                # Provider errors may include a signed URL. Report only the type.
                raise SystemExit(f"B02a {args.operation} stopped ({type(error).__name__}). Reconcile the exact shard.") from None
    print(json.dumps(result, indent=2))
