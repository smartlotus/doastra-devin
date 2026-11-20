"""Freeze and submit the approved independent bottleneck qualification or six endpoints."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import inspect
import json
from pathlib import Path
import subprocess
import sys

import b02a_contract as transport
from cloud_preflight import MODULES, SOURCES, proof, read, write


TASK = Path(__file__).resolve().parents[2]
RUNTIME = Path(".runtime/ab_b_local_20261110/bottleneck_qualification_003")
COMMON = Path(".runtime/ops_ab_b/research/ab_b")
CODE = ("bottleneck_model.py", "bottleneck_training.py", "bottleneck_cloud.py", "b02a_worker.py")
NATIVE = ("native_state.py", "native_policy.py", "qualification.py", "serving.py", "cuda_graph.py")
INPUT = "lotus30/doastra-ab-b-bottleneck-input-20261111-001/1"
SEEDS = (954111001, 954111002)
QUALIFICATION = Path(".runtime/ab_b_local_20261110/bottleneck_qualification_003")


def configure(phase, revision=2):
    global RUNTIME
    if phase == "formal":
        RUNTIME = Path(f".runtime/ab_b_local_20261110/bottleneck_formal_{revision:03d}")
    transport.configure_graph()
    transport.B02A = RUNTIME
    transport.SOURCES = [*SOURCES, INPUT]
    transport.shard_ref = lambda spec, shard: spec["shards"][shard-1].get("cloud_ref", spec["cloud_ref"])


def source_paths(project):
    return ({name: TASK / "research/ab_b" / name for name in CODE}
            | {name: project / COMMON / name for name in NATIVE})


def formal_details(project, parent, accepted):
    qualification = project / QUALIFICATION
    qualified = read(qualification / "CONTRACT_FROZEN.json")
    compact_path = qualification / "shard_01/drive_relay/AB_B_B02A_RESULT.json"
    compact = read(compact_path)
    archive_path = qualification / "shard_01/ARCHIVE_ACCEPTANCE.json"
    archive = read(archive_path)
    audit_path = TASK / "reports/ab_b/B02b/QUALIFICATION_AUDIT_003.json"
    audit = read(audit_path)
    if (compact["status"] != "BOTTLENECK_REAL_GPU_QUALIFICATION_PASS" or compact["pending"] is not None
            or compact["failure"] is not None or archive["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or archive["compact_result"] != proof(compact_path)
            or audit["compact_result"] != proof(compact_path) or audit["acceptance"] != proof(archive_path)
            or audit["contract_id"] != qualified["contract_id"] or not audit["formal_projection_fits"]
            or not audit["continuous_resume_all_state_bitwise"]):
        raise ValueError("the same-Save GPU qualification and complete archive audit are required")
    seconds = audit["formal_active_seconds_cap"]
    if (seconds + compact["elapsed_seconds"] + audit["prior_failed_lease_upper_seconds"]
            + audit["shutdown_allowance_seconds"] > 28800 or audit["formal_projection_seconds"] > seconds):
        raise ValueError("the full unchanged matrix does not fit the approved eight-hour total")
    paths = source_paths(project)
    for name in (*NATIVE, "bottleneck_model.py", "bottleneck_training.py", "b02a_worker.py"):
        if sha256(paths[name].read_text(encoding="utf8").encode()).hexdigest() != qualified["sources_sha256"][name]:
            raise ValueError("qualified model, training or native execution source differs")
    forbidden, opened_seeds, evidence = transport.opened_registry(project, parent, accepted)
    old, old_seeds, old_physical, old_evidence = transport.legacy_prefix(project)
    forbidden.update(old_physical)
    opened_seeds.update(old_seeds)
    opened_seeds.update(r["reset_seed"] for r in old["roots"])
    evidence.update(old_evidence)
    graph_path = project / ".runtime/ab_b_local_20261110/b02a_graph/CONTRACT_FROZEN.json"
    graph = read(graph_path)
    forbidden.update(graph["forbidden_reset_sha256"])
    opened_seeds.update(r["reset_seed"] for r in graph["roots"])
    evidence[graph_path.relative_to(project).as_posix()] = proof(graph_path)
    graph_physical = set()
    for i in range(1, 7):
        path = graph_path.parent / f"shard_{i:02d}/drive_relay/AB_B_B02A_RESULT.json"
        result = read(path)
        if result["contract_id"] != graph["contract_id"]:
            raise ValueError("closed Graph root registry differs")
        graph_physical.update(r["physical_root_sha256"] for r in result["episodes"])
        evidence[path.relative_to(project).as_posix()] = proof(path)
    if len(graph_physical) != 24:
        raise ValueError("all24 closed Graph physical roots are required")
    forbidden.update(graph_physical)
    historical_path = project / "runs/rbc_teacher_rollouts_20261006/TEACHER_ROLLOUT_RECEIPT.json"
    historical = read(historical_path)
    historical_seeds = {r["reset_seed"] for r in historical["rows"]}
    if len(historical_seeds) != historical["attempts"] or len(historical_seeds) != 40:
        raise ValueError("all40 attempted historical seeds must be excluded")
    opened_seeds.update(historical_seeds)
    evidence[historical_path.relative_to(project).as_posix()] = proof(historical_path)
    roots = [dict(id=f"bdiag-r{i:02d}", reset_seed=954113000 + i) for i in range(1, 21)]
    if {r["reset_seed"] for r in roots} & opened_seeds:
        raise ValueError("prospective development seeds overlap an opened source")
    endpoints = [dict(id=f"{arm.replace('-', '_').lower()}-s{i}", arm=arm, seed=seed)
                 for arm in ("FTE256", "FTE384", "FTE256-V") for i, seed in enumerate(SEEDS, 1)]
    return dict(schema="ab-b-bottleneck-formal-frozen-v1", active_seconds=seconds,
        qualification_contract=proof(qualification / "CONTRACT_FROZEN.json"),
        qualification_compact=proof(compact_path), qualification_archive_acceptance=proof(archive_path),
        qualification_audit=proof(audit_path), stage_cost=audit,
        endpoints=endpoints, evaluation_roots=roots, forbidden_reset_sha256=sorted(forbidden),
        forbidden_reset_seeds=sorted(opened_seeds), opened_registry=evidence,
        historical_physical_deduplication="Historical episode IDs are not native physical hashes. All40 source seeds are excluded; cross-seed equivalence to unrecorded historical native states remains unverified.",
        role="prospective development diagnostic, not independent confirmation or novel-method validation",
        training=dict(train_windows=945, diagnostic_only_windows=223, updates_per_endpoint=1000,
            batch_size=16, optimizer="AdamW", lr=3e-4, weight_decay=0., smooth_l1_beta=.02,
            gradient_clip_norm=10., sampler="numpy.default_rng(training_seed), shared permutation across arms",
            fixed_checkpoint=1000, presentations_total=96000,
            offline_fit="All945 train and223 diagnostic cached windows before/after fixed training, no gradient or selection"),
        evaluation=dict(episodes=120, controls_per_episode=1000, served_horizon=6,
            success="native joint dxy<=0.015m and abs(dyaw)<=5deg", initialization_replacement=False,
            selection="No root, seed or endpoint replacement, no early stop based on score",
            analysis="Within-seed same-root paired differences, equal seed weights; require both seed differences positive for directional development signal"),
        limits=dict(controls=120000, physics_steps=6000000, teacher_queries=0, teacher_nfe=0,
            fte_queries=20040, resets=120, optimizer_updates=6000))


def freeze(project, phase, revision=2):
    folder = project / RUNTIME
    if (folder / "CONTRACT_FROZEN.json").exists() or (project / "STOP").exists():
        raise RuntimeError("an independent unsent contract without STOP is required")
    input_path = project / ".runtime/ab_b_local_20261110/bottleneck_inputs_001/staging/AB_B_BOTTLENECK_INPUT.json"
    index = read(project / ".runtime/ab_b_local_20261110/bottleneck_inputs_001/INDEX_VERIFIED.json")
    if index["dataset_ref"] != INPUT or index["files"][input_path.name] != proof(input_path):
        raise ValueError("exact private historical RGB input version is required")
    upstream, accepted = transport.admitted_parent(project)
    parent = upstream["spec"]
    paths = source_paths(project)
    pins = {name: sha256(path.read_text(encoding="utf8").encode()).hexdigest() for name, path in paths.items()}
    for name in NATIVE:
        if name in upstream["sources_sha256"] and pins[name] != upstream["sources_sha256"][name]:
            raise ValueError("accepted native runtime source changed")
    spec = {key: parent[key] for key in (
        "teacher_manifest_sha256", "teacher_sha256", "environment_manifest_sha256", "native_environment",
        "native_packet", "mujoco_library_sha256", "heads_manifest_sha256", "so100_files", "head_files",
        "teacher_files", "encoder_tensor_sha256", "accelerator", "min_free_bytes", "action_bounds_m")}
    details = formal_details(project, parent, accepted) if phase == "formal" else None
    seconds = details["active_seconds"] if details else 900
    spec.update(schema="ab-b-bottleneck-qualification-frozen-v1", execution_enabled=True,
                purpose="Independent input, zero-adapter, training-resume and native throughput qualification",
                authorization_source="USER_APPROVED_INDEPENDENT_BOTTLENECK_8H_20261111",
                authorization="User selected approval of the independent eight-hour three-arm/two-seed/1000-update/full-120-episode proposal in this chat.",
                parent_stage_seconds_cap=28800, parent_stage_formal_updates=6000,
                engineering_optimizer_updates_cap=12, qualification_controls_max=36,
                minimum_native_controls_per_arm=6,
                engineering_reset_seed=parent["cases"][0]["reset_seed"], engineering_seed=954111099,
                input_manifest_sha256=proof(input_path)["sha256"],
                teacher_historical_pretraining="UNKNOWN", source_commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=TASK).decode().strip(),
                render_vendor="Mesa", sources=[*SOURCES, INPUT], sources_sha256=pins,
                B01_acceptance=proof(project / transport.B01 / "ACCEPTANCE.json"),
                B01_archive_sha256=accepted["publication"]["uploaded"]["sha256"],
                shards=[dict(id=1, active_seconds=seconds, lease_seconds=seconds + 200,
                             archive_cap_bytes=64 * 1024**2, limits=dict(
                                 controls=36, physics_steps=1800, teacher_queries=0, teacher_nfe=0,
                                 fte_queries=64, resets=3, optimizer_updates=12))],
                old_screen_status="INCONCLUSIVE", old_method_status="NOT_DISTINCT",
                compiled_utc=datetime.now(timezone.utc).isoformat())
    spec["cloud_ref"] = "lotus30/doastra-ab-b-bottleneck-qual-20261111-003"
    spec["prior_attempts"] = [dict(contract_id="0718c1f36481bf2c99f4043add12550f5030a0db20fc8cc3e054c474a35b2aed",
                                    kernel_id=144503522, version=1, status="ERROR_BEFORE_NOTEBOOK_CODE",
                                    active_seconds_upper_bound=1100, scientific_calls=0)]
    if details:
        spec.update(details)
        del spec["active_seconds"]
        spec.update(purpose="Independent fixed-dose capacity versus pre-pooling visual bottleneck development diagnosis",
                    cloud_ref="lotus30/doastra-ab-b-bottleneck-formal-20261111-001",
                    shards=[dict(id=1, active_seconds=seconds, lease_seconds=seconds+120,
                        archive_cap_bytes=64*1024**2, limits=details["limits"])])
        if revision == 2:
            previous = project / ".runtime/ab_b_local_20261110/bottleneck_formal_001"
            previous_target = previous / "shard_01"
            if ((previous_target / "SAVE_ATTEMPT.json").exists() or
                    (previous_target / "SAVE_RESPONSE.json").exists()):
                raise RuntimeError("the single-lease contract must remain unsent")
            prior = read(previous / "CONTRACT_FROZEN.json")
            if any(prior[k] != spec[k] for k in ("endpoints", "evaluation_roots", "training", "evaluation")):
                raise ValueError("quota partition cannot change the approved matrix")
            measured = compact_qualification(project)
            q = measured["qualification"]
            timed = sum(sum(r["query_seconds"]) for r in q["all_arms"].values())
            training_seconds = (q["elapsed_seconds"] - timed) * 6000 / 12
            cost = details["stage_cost"]["projection"]
            projected_per_shard = (cost["full_120000_control_evaluation_seconds"] + training_seconds
                                   + cost["offline_fit_and_host_copy_allowance_seconds"]) / 2 + measured["elapsed_seconds"]
            if projected_per_shard > seconds // 2:
                raise ValueError("two full seed groups and repeated setup do not fit the approved stage cap")
            spec.update(cloud_ref="lotus30/doastra-ab-b-bottleneck-formal-20261111-002",
                supersedes_unsent=proof(previous / "CONTRACT_FROZEN.json"),
                scheduling="Two fixed seed groups. Every group evaluates all three arms on the same twenty roots. Run serially and verify cross-seed physical roots against shard1.",
                split_timing=dict(seconds_per_shard=projected_per_shard, full_stage_cap=seconds,
                    training_projection_seconds=training_seconds, timed_nontraining_queries_removed=timed),
                shards=[dict(id=i, active_seconds=seconds//2, lease_seconds=seconds//2+60,
                    cloud_ref=f"lotus30/doastra-ab-b-bottleneck-formal-20261111-002-s{i:02d}",
                    archive_cap_bytes=64*1024**2, limits={k: v//2 for k,v in details["limits"].items()},
                    endpoint_ids=[e["id"] for e in details["endpoints"] if e["seed"] == seed])
                    for i, seed in enumerate(SEEDS, 1)])
    spec["contract_id"] = sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    folder.mkdir(exist_ok=False)
    write(folder / "CONTRACT_FROZEN.json", spec)
    if details and revision == 2:
        write(previous / "PREPARATION_SUPERSEDED.json", dict(status="UNSENT_SINGLE_LEASE_REPLACED",
            old_contract_id=prior["contract_id"], successor_contract_id=spec["contract_id"],
            saved_versions=0, scientific_calls=0, reason="free GPU admission for the full lease failed"))
    return dict(status="BOTTLENECK_FORMAL_FROZEN" if details else "BOTTLENECK_QUALIFICATION_FROZEN",
                contract_id=spec["contract_id"], active_seconds=seconds)


def compact_qualification(project):
    return read(project / QUALIFICATION / "shard_01/drive_relay/AB_B_B02A_RESULT.json")


def cloud_job(spec):
    import os
    import signal
    import tarfile
    import tempfile
    import time
    from a02_cloud_native import exact_file
    from a02_cloud_runtime import setup

    working = Path("/kaggle/working")
    formal_run = spec.get("schema") == "ab-b-bottleneck-formal-frozen-v1"
    # Keep the large per-episode inventory out of Kaggle's output index. The
    # source temporary directory lives through packaging and is scoped to this run.
    output = (source_root if formal_run else working) / "BOTTLENECK_EVIDENCE"
    started = time.monotonic()
    shard = spec.get("active_shard", 1)
    stage = spec["shards"][shard-1]
    deadline = started + stage["active_seconds"]
    failure = None

    def timeout(*_):
        raise TimeoutError("independent bottleneck active deadline")

    signal.signal(signal.SIGALRM, timeout)
    finish_grace_seconds = 15 if formal_run else 0
    signal.alarm(stage["active_seconds"] + finish_grace_seconds)
    try:
        if datetime.now(timezone.utc) >= datetime.fromisoformat(spec["latest_compute_start_utc"]):
            raise TimeoutError("independent bottleneck start window expired")
        with tempfile.TemporaryDirectory(prefix="ab-b-bottleneck-", dir=working) as temporary:
            scratch = Path(temporary)
            python, env, scene, teacher, _ = setup(spec, scratch)
            icd = scratch / "mesa_egl.json"
            write(icd, dict(file_format_version="1.0.0", ICD=dict(library_path="/usr/lib/x86_64-linux-gnu/libEGL_mesa.so.0")))
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(icd)
            heads = exact_file(Path("/kaggle/input"), "AB_A_FTE_MANIFEST.json", spec["heads_manifest_sha256"])
            for name, pin in spec["so100_files"].items():
                if proof(scene / name) != pin:
                    raise ValueError("accepted native scene changed")
            frozen = scratch / "CONTRACT.json"
            write(frozen, {k: v for k, v in spec.items() if k != "native_lock_function"})
            code = ("import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
                    "runpy.run_module('ab_b.bottleneck_cloud',run_name='__main__')")
            command = [str(python), "-I", "-B", "-c", code, str(source_root), str(frozen), str(output),
                       str(scene / "environment/src"), str(scene / "environment/model/human_env.xml"),
                       str(teacher.parent), str(heads.parent), str(deadline)]
            subprocess.run(command, check=True, env=env,
                           timeout=max(1, deadline - time.monotonic() + finish_grace_seconds))
    except Exception as error:
        failure = dict(type=type(error).__name__)
    finally:
        signal.alarm(0)
    output.mkdir(exist_ok=True)
    result_path = output / "SHARD_RESULT.json"
    if result_path.exists():
        result = read(result_path)
    else:
        ledger_path = output / "LEDGER.json"
        ledger = read(ledger_path) if ledger_path.exists() else dict(counts={}, pending="worker_not_started")
        result = dict(contract_id=spec["contract_id"], shard=shard, episodes=[], samples=[],
                      status=("BOTTLENECK_FORMAL_INCOMPLETE" if formal_run
                              else "BOTTLENECK_QUALIFICATION_INCOMPLETE"), counts=ledger["counts"],
                      pending=ledger["pending"], automatic_replay=False,
                      cost_semantics="Attempt reservations include any pending unknown operation.",
                      cost_upper_bounds=stage["limits"])
    if failure is not None:
        result["outer_failure"] = failure
        if result.get("failure") is None:
            result["failure"] = failure
        ledger_path = output / "LEDGER.json"
        if ledger_path.exists():
            ledger = read(ledger_path)
            result.update(counts=ledger["counts"], pending=ledger["pending"])
        if formal_run:
            result["status"] = "BOTTLENECK_FORMAL_INCOMPLETE"
    result.setdefault("failure", None)
    result["elapsed_seconds"] = time.monotonic() - started
    if formal_run:
        import gzip
        import shutil
        for trace in output.glob("*_TRACE.jsonl"):
            compressed = trace.with_suffix(trace.suffix + ".gz")
            if not compressed.exists():
                with trace.open("rb") as source, gzip.open(compressed, "xb") as target:
                    shutil.copyfileobj(source, target)
        if result_path.exists():
            result["matrix_detail"] = dict(path=result_path.name, **proof(result_path))
        for name in ("endpoints", "evaluations", "not_run_endpoints", "not_run_evaluations"):
            if name in result:
                result[name + "_count"] = len(result.pop(name))
    write(output / "TERMINAL.json", result)
    files = sorted(path for path in output.rglob("*") if path.is_file()
                   and not path.name.endswith("_TRACE.jsonl")
                   and not (formal_run and path.name.endswith("_fte6_RESULT.json")))
    names = [path.relative_to(output).as_posix().replace("/", "__") for path in files]
    if len(set(names)) != len(names) or any(path.is_symlink() for path in files):
        raise ValueError("ambiguous bottleneck archive members")
    members = [dict(path=name, **proof(path)) for name, path in zip(names, files)]
    cap = stage["archive_cap_bytes"]
    if sum(512 + ((m["bytes"] + 511) // 512) * 512 for m in members) + 10240 > cap:
        raise RuntimeError("bounded bottleneck archive exceeds its cap")
    archive = working / "AB_B_B02A_NATIVE.tar"
    with tarfile.open(archive, "x", format=tarfile.USTAR_FORMAT) as tar:
        for name, path in zip(names, files):
            tar.add(path, arcname=name, recursive=False)
    result["archive"] = dict(name=archive.name, **proof(archive), members=members)
    write(working / "AB_B_B02A_RESULT.json", result)


def prepare(project, folder, shard=1):
    spec = read(folder / "CONTRACT_FROZEN.json")
    transport.admitted_parent(project)
    if proof(project / transport.B01 / "ACCEPTANCE.json") != spec["B01_acceptance"]:
        raise ValueError("accepted parent qualification changed after freeze")
    identity = {k: v for k, v in spec.items() if k != "contract_id"}
    if sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != spec["contract_id"]:
        raise ValueError("frozen bottleneck contract identity differs")
    sources = {name: path.read_text(encoding="utf8") for name, path in source_paths(project).items()}
    if {name: sha256(value.encode()).hexdigest() for name, value in sources.items()} != spec["sources_sha256"]:
        raise ValueError("frozen bottleneck source changed")
    book = read(project / transport.B01 / "notebook.ipynb")
    tree = ast.parse("\n".join("".join(cell["source"]) for cell in book["cells"] if cell["cell_type"] == "code"))
    original = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == "cloud_body"]
    if len(original) != 1:
        raise ValueError("accepted runtime notebook spec is ambiguous")
    inherited = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            try:
                value = ast.literal_eval(node)
            except (ValueError, TypeError):
                continue
            if set(value) == set(MODULES) and all(isinstance(v, str) for v in value.values()):
                inherited.append(value)
    if len(inherited) != 1:
        raise ValueError("accepted runtime module source is ambiguous")
    runtime_spec = dict(spec, active_shard=shard,
                        native_lock_function=ast.literal_eval(original[0].args[0])["native_lock_function"],
                        latest_compute_start_utc=(datetime.now(timezone.utc) + timedelta(hours=3)).isoformat())
    if spec.get("partition_mode") == "endpoint":
        predecessor = spec["completed_seed_group"]
        prefix = project / predecessor["compact_path"]
        acceptance_path = project / predecessor["acceptance_path"]
        if proof(prefix) != predecessor["compact"] or proof(acceptance_path) != predecessor["acceptance"]:
            raise ValueError("accepted first seed group changed")
        result = read(prefix)
        acceptance = read(acceptance_path)
        if (result["contract_id"] != predecessor["contract_id"] or result["status"] != "COMPLETE"
                or acceptance["compact_result"] != proof(prefix)
                or acceptance["provider_readback"] != "FULL_BYTE_SHA256_PASS"
                or result["evaluations_count"] != 60 or result["counts"]["optimizer_updates"] != 3000
                or result["physical_roots"] != spec["expected_paired_roots"]):
            raise ValueError("remaining endpoints require the complete first seed group")
        runtime_spec["prefix"] = proof(prefix)
    elif shard == 2:
        prior = folder / "shard_01"
        compact_path = prior / "drive_relay/AB_B_B02A_RESULT.json"
        result = read(compact_path)
        acceptance = read(prior / "ARCHIVE_ACCEPTANCE.json")
        if (result["contract_id"] != spec["contract_id"] or result["status"] != "COMPLETE"
                or acceptance["provider_readback"] != "FULL_BYTE_SHA256_PASS"
                or acceptance["compact_result"] != proof(compact_path)
                or result["evaluations_count"] != 60 or result["counts"]["optimizer_updates"] != 3000
                or set(result["physical_roots"]) != {r["id"] for r in spec["evaluation_roots"]}):
            raise ValueError("second seed group requires the first archived complete group and physical roots")
        runtime_spec.update(expected_paired_roots=result["physical_roots"], prefix=proof(compact_path))
    code = ("from datetime import datetime, timezone\nimport hashlib,json,subprocess,sys,tempfile\nfrom pathlib import Path\n"
            + inspect.getsource(read) + "\n" + inspect.getsource(write) + "\n" + inspect.getsource(proof) + "\n"
            + inspect.getsource(cloud_job) + "\n"
            + "with tempfile.TemporaryDirectory(prefix='bottleneck-code-') as temporary:\n"
            + "    source_root=Path(temporary)\n"
            + f"    for name, source in {inherited[0]!r}.items():\n"
            + "        (source_root/name).write_text(source,encoding='utf8')\n"
            + "    (source_root/'ab_b').mkdir()\n"
            + f"    for name, source in {sources!r}.items():\n"
            + "        (source_root/'ab_b'/name).write_text(source,encoding='utf8')\n"
            + "    sys.path.insert(0,str(source_root))\n"
            + f"    cloud_job({runtime_spec!r})\n")
    compile(code, "bottleneck-private-notebook", "exec")
    target = folder / f"shard_{shard:02d}"
    target.mkdir(exist_ok=False)
    notebook = target / "notebook.ipynb"
    metadata = dict(book["metadata"])
    if metadata.get("kernelspec", {}).get("name") != "python3":
        raise ValueError("accepted notebook must identify its Python 3 kernel")
    write(notebook, dict(nbformat=4, nbformat_minor=5, metadata=metadata, cells=[dict(cell_type="code", id="bottleneck",
          execution_count=None, outputs=[], metadata={}, source=code.splitlines(True))]))
    prepared = dict(contract_id=spec["contract_id"], shard=shard, sources=spec["sources"], ref=transport.shard_ref(spec, shard),
                    notebook=proof(notebook), latest_compute_start_utc=runtime_spec["latest_compute_start_utc"],
                    automatic_replay=False)
    write(target / "SHARD_PREPARED.json", prepared)
    return prepared


def refresh_unsent(project, folder, shard=1):
    target = folder / f"shard_{shard:02d}"
    if {p.name for p in target.iterdir()} != {"notebook.ipynb", "SHARD_PREPARED.json"}:
        raise RuntimeError("reconcile any submitted intent or extra artifact before refreshing")
    old = read(target / "SHARD_PREPARED.json")
    if proof(target / "notebook.ipynb") != old["notebook"]:
        raise ValueError("unsent notebook changed after preparation")
    if datetime.now(timezone.utc) < datetime.fromisoformat(old["latest_compute_start_utc"]):
        raise RuntimeError("the existing unsent window is still valid")
    history = folder / "expired_preparations"
    history.mkdir(exist_ok=True)
    archived = history / (target.name + "_" + old["notebook"]["sha256"][:16])
    if archived.exists():
        raise RuntimeError("reconcile the existing preparation transition")
    target.rename(archived)
    try:
        return prepare(project, folder, shard)
    except Exception:
        if not target.exists():
            archived.rename(target)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "prepare", "refresh-unsent", "bind-relay", "submit", "publish", "observe"))
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--phase", choices=("qualification", "formal"), default="qualification")
    parser.add_argument("--revision", type=int, choices=(1, 2), default=2)
    parser.add_argument("--shard", type=int, choices=(1, 2), default=1)
    parser.add_argument("--ancestor")
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)
    sys.path.insert(0, str(project))
    configure(args.phase, args.revision)
    folder = project / RUNTIME
    if args.operation == "freeze":
        result = freeze(project, args.phase, args.revision)
    elif args.operation == "prepare":
        result = prepare(project, folder, args.shard)
    elif args.operation == "refresh-unsent":
        result = refresh_unsent(project, folder, args.shard)
    else:
        spec = read(folder / "CONTRACT_FROZEN.json")
        if args.operation == "bind-relay":
            result = transport.bind_relay(project, spec, folder, args.ancestor)
        else:
            relay = transport.relay_module(project)
            target = folder / f"shard_{args.shard:02d}"
            with relay.writer(folder / f"control_shard_{args.shard:02d}"):
                if args.operation == "submit":
                    if (folder / "PREPARATION_SUPERSEDED.json").exists():
                        raise RuntimeError("this unsent preparation was superseded")
                    if args.shard == 2 and (folder / "REMAINING_ENDPOINTS_SUPERSEDED.json").exists():
                        raise RuntimeError("the unsent seed group has a separate remaining-endpoints contract")
                    result = transport.submit_shard(project, spec, args.shard, target)
                elif args.operation == "publish":
                    result = transport.publish_shard(project, spec, args.shard, target, True)
                else:
                    result = transport.observe_shard(project, spec, args.shard, target)
    print(json.dumps(result, indent=2))
