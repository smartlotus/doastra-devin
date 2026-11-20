"""Four fixed endpoint shards, genuine archived prefixes, no training or replay."""
import argparse
import ast
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import native_entry as qualification

HERE = Path(__file__).resolve().parent
ROOT, TASK, base = qualification.ROOT, qualification.TASK, qualification.base
RUNTIME = ROOT / ".runtime/ab_b_local_20261110/native_calibration_formal_002"
PRIOR = ROOT / ".runtime/ab_b_local_20261110/native_calibration_formal_001"
QUAL = qualification.RUNTIME
IDS = ("parent-s1", "candidate-s1", "parent-s2", "candidate-s2")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def configure():
    qualification.configure()
    base.transport.B02A = RUNTIME.relative_to(ROOT)
    base.transport.shard_ref = lambda spec, shard: spec["shards"][shard-1]["cloud_ref"]


def admitted_qualification():
    frozen_path = QUAL / "CONTRACT_FROZEN.json"
    compact_path = QUAL / "shard_01/drive_relay/AB_B_B02A_RESULT.json"
    acceptance_path = QUAL / "shard_01/ARCHIVE_ACCEPTANCE.json"
    audit_path = HERE / "QUALIFICATION_AUDIT_001.json"
    frozen, compact, accepted, audit = [base.read(p) for p in (frozen_path, compact_path, acceptance_path, audit_path)]
    checked(sha256(canonical({k:v for k,v in frozen.items() if k != "contract_id"})).hexdigest() == frozen["contract_id"],
            "qualification contract digest differs")
    checked(frozen["contract_id"] == compact["contract_id"] == accepted["contract_id"] == audit["contract_id"]
            and compact["status"] == "NATIVE_LOADER_OBSERVER_QUALIFICATION_PASS"
            and audit["status"] == "NATIVE_REHEARSAL_ARCHIVE_PASS"
            and compact["failure"] is compact["pending"] is None
            and accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
            and accepted["compact_result"] == audit["archive"]["compact_proof"] == base.proof(compact_path)
            and audit["contract_proof"] == base.proof(frozen_path), "actual rehearsal acceptance/audit differs")
    checked(all(accepted["uploaded"][k] == audit["archive"]["archive"][k] == compact["archive"][k]
                for k in ("bytes", "sha256")), "actual rehearsal archive differs")
    texts = qualification.source_texts()
    checked({k:sha256(v.encode()).hexdigest() for k,v in texts.items()} == frozen["sources_sha256"]
            and sha256(qualification.wrapper_source().encode()).hexdigest() == frozen["wrapper_sha256"],
            "qualified scientific/native source changed")
    _, models = qualification.models_manifest()
    checked(models == frozen["models_manifest"], "accepted fixed model sources changed")
    return frozen, models, dict(frozen=base.proof(frozen_path), compact=base.proof(compact_path),
        acceptance=base.proof(acceptance_path), audit=base.proof(audit_path),
        contract_id=frozen["contract_id"], actual_active_seconds=audit["elapsed_seconds"])


def opened_registry(frozen):
    first_path = ROOT / ".runtime/ab_b_local_20261110/bottleneck_formal_002/CONTRACT_FROZEN.json"
    matrix_path = HERE.parent / "FULL_MATRIX_001.json"
    previous, matrix = base.read(first_path), base.read(matrix_path)
    checked(base.proof(matrix_path) == frozen["models_manifest"]["provenance"]["original_matrix"],
            "original completed matrix bytes changed")
    physical = dict(matrix["matrix_shards"][0]["physical_roots"])
    checked(len(physical) == len(set(physical.values())) == 20
            and all(s["physical_roots"] == physical for s in matrix["matrix_shards"]),
            "all original20 shared physical roots required")
    hashes = set(previous["forbidden_reset_sha256"]) | set(physical.values()) | {frozen["engineering_physical_root_sha256"]}
    seeds = set(previous["forbidden_reset_seeds"]) | {r["reset_seed"] for r in previous["evaluation_roots"]}
    seeds.add(frozen["engineering_reset_seed"])
    # A03 opened another24 same-namespace roots after the earlier B freeze.
    # These are read-only original acceptance records, never rewritten copies.
    aroot = ROOT / ".runtime/ab_a_native_env"
    a_contract_path = aroot / "reports/ab_a/A03/MECHANISM_CONTRACT_001.json"
    a_code_path = aroot / "research/ab_a/a03_mechanism_matrix.py"
    a_contract = base.read(a_contract_path)
    checked(sha256(a_code_path.read_text(encoding="utf8").encode()).hexdigest() ==
            a_contract["modules"]["ab_a/a03_mechanism_matrix.py"], "known A03 reset-code source changed")
    a_proofs, a_roots = [], None
    for i in range(1,5):
        path = aroot / f"reports/ab_a/A03/MECHANISM_SHARD_{i:03d}_ACCEPTANCE.json"
        accepted = base.read(path)
        actual = accepted["result"]
        checked(actual["contract_id"] == a_contract["contract_id"] and actual["shard"] == i
                and actual["status"] == "A03_MECHANISM_SHARD_COMPUTED"
                and accepted["archive"]["provider_readback"] == "FULL_BYTE_SHA256_PASS",
                "known A03 root archive identity differs")
        records = [{k:r[k] for k in ("root_id","reset_seed","physical_root_sha256")} for r in actual["roots"]]
        checked(len(records) == 24 and len({r["physical_root_sha256"] for r in records}) == 24
                and (a_roots is None or records == a_roots), "all24 known A03 physical roots required")
        a_roots = records
        a_proofs.append(dict(path=path.relative_to(ROOT).as_posix(), **base.proof(path)))
    hashes.update(r["physical_root_sha256"] for r in a_roots)
    seeds.update(r["reset_seed"] for r in a_roots)
    a04_path = aroot / "reports/ab_a/A04/FORMAL_PREPARED_002.json"
    a04 = base.read(a04_path)
    seeds.update(r["reset_seed"] for r in a04["roots"])
    roots = [dict(id=f"ncal-r{i:02d}", reset_seed=955113000+i) for i in range(1,7)]
    checked(len({r["reset_seed"] for r in roots}) == 6 and not ({r["reset_seed"] for r in roots} & seeds),
            "new development seeds overlap known opened seeds")
    return dict(evaluation_roots=roots, forbidden_reset_sha256=sorted(hashes), forbidden_reset_seeds=sorted(seeds),
                opened_registry=dict(previous_formal_contract=base.proof(first_path), original_complete_matrix=base.proof(matrix_path),
                    original20physical_roots=physical, engineering_root=frozen["engineering_physical_root_sha256"],
                    closed_A03_contract=base.proof(a_contract_path), closed_A03_reset_code=base.proof(a_code_path),
                    closed_A03_acceptances=a_proofs, closed_A03_roots=a_roots,
                    A04_declared_reset_seeds=sorted({r["reset_seed"] for r in a04["roots"]}), A04_preparation=base.proof(a04_path)),
                historical_physical_deduplication="Known comparable B/A03 native hashes and all known historical/A04 seeds excluded. A04 shifted-goal raw physical hashes are not present in its compact; unknown historical cross-seed physical equivalence and teacher pretraining remain unverified.")


def module_texts(manifest):
    # The complete manifest stays in a SHA-pinned source rather than dropping
    # any archive/member proof to satisfy the existing48KiB relay-spec bound.
    return qualification.source_texts() | {"native_models.py": "MANIFEST = "+repr(json.loads(canonical(manifest)))+"\n"}


def analysis_pins():
    names = ("analyze_native.py","analyze_native_formal.py","partial_closeout.py","../analyze_formal.py",
             "../supervision_readout/analyze_readout.py","../analyze_complete.py")
    return {name:sha256((HERE/name).read_text(encoding="utf8").encode()).hexdigest() for name in names}


def wrapper_source():
    source = qualification.wrapper_source()
    old = '''for trace in output.glob("*_TRACE.jsonl"):
            compressed = trace.with_suffix(trace.suffix + ".gz")
            if not compressed.exists():
                with trace.open("rb") as source, gzip.open(compressed, "xb") as target:
                    shutil.copyfileobj(source, target)'''
    checked(source.count(old) == 1, "qualified packaging loop changed")
    new = '''for trace in sorted({*output.glob("*_TRACE.jsonl"), *output.glob("*_PHYSICS.jsonl")}):
            compressed = trace.with_suffix(trace.suffix + ".gz")
            complete = False
            if compressed.exists():
                try:
                    with trace.open("rb") as left, gzip.open(compressed, "rb") as right:
                        while True:
                            a, b = left.read(65536), right.read(65536)
                            if a != b:
                                break
                            if not a:
                                complete = True
                                break
                except (OSError, EOFError):
                    pass
                if not complete:
                    partial = compressed.with_name(compressed.name + ".PARTIAL")
                    if partial.exists():
                        raise RuntimeError("ambiguous previous incomplete compressed evidence")
                    compressed.rename(partial)
            if not complete:
                with trace.open("rb") as source, gzip.open(compressed, "xb") as target:
                    shutil.copyfileobj(source, target)'''
    return source.replace(old,new)


def prior_unsent():
    frozen = PRIOR/"CONTRACT_FROZEN.json"
    previous = base.read(frozen)
    checked(not list(PRIOR.glob("shard_*/SAVE_ATTEMPT.json")) and not list(PRIOR.glob("shard_*/SAVE_RESPONSE.json")),
            "original formal preparation must stay unsent")
    checked(previous["contract_id"] == "99d3059e1109777406ff6aa6f638a707ea5a5e693f5c87b49ac9610f5f892e69",
            "original formal identity differs")
    paths = ("CONTRACT_FROZEN.json","MODEL_MANIFEST.json","shard_01/SHARD_PREPARED.json","shard_01/notebook.ipynb")
    return previous,dict(contract_id=previous["contract_id"],runtime=PRIOR.relative_to(ROOT).as_posix(),
        artifacts={name:base.proof(PRIOR/name) for name in paths},saved_versions=0,save_intents=0,
        withdrawal=base.proof(PRIOR/"PREPARATION_WITHDRAWN.json"),
        source_snapshot=base.proof(HERE/"FORMAL001_SOURCE_SNAPSHOT.json"),
        review=base.proof(HERE/"INDEPENDENT_FORMAL_REVIEW_001.md"),
        reason="Explicitpre-Saverepair:preservepartial24cellcloseoutandgziporphanphysicalstreams;scientificscopeunchanged")


def runtime_template():
    path = QUAL/"shard_01/notebook.ipynb"
    prepared = base.read(QUAL/"shard_01/SHARD_PREPARED.json")
    checked(base.proof(path) == prepared["notebook"], "actual qualified runtime notebook bytes changed")
    book = base.read(path)
    tree = ast.parse("\n".join("".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"))
    calls,modules = [],[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id == "cloud_job":
            calls.append(node)
        if isinstance(node,ast.Dict):
            try:
                value = ast.literal_eval(node)
            except (ValueError,TypeError):
                continue
            if set(value) == set(base.MODULES) and all(isinstance(v,str) for v in value.values()):
                modules.append(value)
    checked(len(calls) == len(modules) == 1, "actual qualified runtime template ambiguous")
    lock = ast.literal_eval(calls[0].args[0])["native_lock_function"]
    return book,modules[0],lock,dict(notebook=base.proof(path),
        modules_sha256={k:sha256(v.encode()).hexdigest() for k,v in modules[0].items()},
        native_lock_function_sha256=sha256(lock.encode()).hexdigest())


def freeze(folder=RUNTIME):
    if folder.exists() or (ROOT / "STOP").exists():
        raise RuntimeError("preserve the existing formal runtime or STOP")
    previous, manifest, admitted = admitted_qualification()
    prior, supersedes = prior_unsent()
    _,_,_,template = runtime_template()
    inherited = ("teacher_manifest_sha256", "teacher_sha256", "environment_manifest_sha256", "native_environment",
                 "native_packet", "mujoco_library_sha256", "heads_manifest_sha256", "so100_files", "head_files",
                 "teacher_files", "encoder_tensor_sha256", "accelerator", "min_free_bytes", "action_bounds_m",
                 "B01_acceptance", "input_manifest_sha256", "expected_feature_extraction", "sources", "kernel_sources", "render_vendor")
    spec = {k: previous[k] for k in inherited}
    models = {m["id"]:m for s in manifest["sources"] for m in s["models"]}
    limits = dict(controls=6000, physics_steps=300000, teacher_queries=0, teacher_nfe=0,
                  fte_queries=1003, native_policy_queries=1002, resets=6, optimizer_updates=0)
    prefix = "lotus30/doastra-ab-b-native-calibration-20261113-002"
    spec.update(schema="ab-b-native-calibration-formal-frozen-v1", mode="formal", execution_enabled=True,
                purpose="Does fixed combined extra-dose/lower-rate calibration improve autonomous H6 behavior over its original1000-update parents?",
                authorization_source="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016",
                user_steering="Prepare code first; wait for free GPU recovery before cloud execution (2026-11-12 current chat)",
                independent_budget="New9600active/9840lease seconds; closed8h/readout/dose/LR/qualification scopes unchanged",
                compiled_utc=datetime.now(timezone.utc).isoformat(), cloud_ref=prefix,
                qualification=admitted, models_manifest_ref=dict(path="MODEL_MANIFEST.json", bytes=len(canonical(manifest)),
                    sha256=sha256(canonical(manifest)).hexdigest()),
                supersedes_unsent=supersedes,
                qualified_wrapper_sha256=previous["wrapper_sha256"],
                packaging_revision="FallbackgzipTRACEandPHYSICS;verifyexistinggzipagainstraw;preservepartialgzip;model/native/observercodesunchanged",
                partial_closeout="Boundtheoriginal24cellsascommitted/unknown/notrunfromactualevidence;partialcloseoutneverauthorizessuccessors",
                qualified_runtime_template=template,
                endpoints=[{k:models[eid][k] for k in ("id", "arm", "seed", "role")} for eid in IDS],
                **opened_registry(previous),
                evaluation=dict(episodes=24, independent_physical_units=6, controls_per_episode=1000, served_horizon=6,
                    success="native joint dxy<=0.015m and abs(dyaw)<=5deg", initialization_replacement=False,
                    scope="prospective development calibration; no pureLR causal effect, independent confirmation or method novelty"),
                decision_rule=dict(each_seed_gain="strictly positive full-denominator lower bound", candidate_floor_successes=3,
                    candidate_floor_denominator=6, positive="NATIVE_CALIBRATION_DEVELOPMENT_GAIN",
                    gain_below_floor="LOCAL_GAIN_BELOW_BASELINE_FLOOR", negative="NO_TWO_SEED_NATIVE_GAIN",
                    unresolved="INCOMPLETE_OR_INELIGIBLE", physical_units=6, seed_weights=[.5,.5]),
                timing_projection=dict(slowest_prior_inclusive_seconds_per_control=.25275371451408096,
                    maximum_controls_per_shard=6000, variability_multiplier=1.25, setup_allowance_seconds=360,
                    projected_seconds=2255.652858855607,
                    limitation="Prior rates include training/setup. Rehearsal validates observer path but recorded no per-control wall timing; projection is not a guarantee."),
                limits={k:v*4 for k,v in limits.items()},
                shards=[dict(id=i, cloud_ref=prefix+f"-e{i:02d}", endpoint_ids=[eid], active_seconds=2400,
                             lease_seconds=2460, archive_cap_bytes=64*1024**2, limits=dict(limits)) for i,eid in enumerate(IDS,1)],
                sources_sha256={k:sha256(v.encode()).hexdigest() for k,v in module_texts(manifest).items()},
                analysis_sources_sha256=analysis_pins(),
                wrapper_sha256=sha256(wrapper_source().encode()).hexdigest(),
                stop_conditions=["STOP or finite wall/work cap", "Any model, input, physical pairing, observer or native mismatch",
                    "Preserve all initial successes/refusals/failures/unknowns; no replacement, automatic replay or budget extension"],
                successor_binding="Every later shard binds the genuine first accepted six-root registry plus all actual preceding archived audit proofs under this same contract.")
    for key in ("endpoints","evaluation_roots","forbidden_reset_sha256","forbidden_reset_seeds","evaluation","decision_rule",
                "limits","models_manifest_ref","sources_sha256","qualified_runtime_template","timing_projection"):
        checked(spec[key] == prior[key], "repair cannot change prior scientific field: "+key)
    checked([{k:v for k,v in s.items() if k != "cloud_ref"} for s in spec["shards"]] ==
            [{k:v for k,v in s.items() if k != "cloud_ref"} for s in prior["shards"]], "repair cannot extend prior work/time caps")
    body = canonical(spec)
    checked(len(body) < 48*1024, "formal spec exceeds the existing private relay bound")
    spec["contract_id"] = sha256(body).hexdigest()
    folder.mkdir()
    with (folder / "MODEL_MANIFEST.json").open("xb") as stream:
        stream.write(canonical(manifest))
    base.write(folder / "CONTRACT_FROZEN.json", spec)
    return dict(status="NATIVE_FORMAL_FROZEN_NOT_SUBMITTED", contract_id=spec["contract_id"], spec_bytes=len(body),
                episodes=24, physical_units=6, active_seconds=9600, lease_seconds=9840)


def load(folder=RUNTIME):
    spec = base.read(folder / "CONTRACT_FROZEN.json")
    checked(sha256(canonical({k:v for k,v in spec.items() if k != "contract_id"})).hexdigest() == spec["contract_id"],
            "formal contract digest differs")
    body = (folder / spec["models_manifest_ref"]["path"]).read_bytes()
    checked(base.proof(folder / spec["models_manifest_ref"]["path"]) ==
            {k:spec["models_manifest_ref"][k] for k in ("bytes", "sha256")}, "complete model manifest bytes differ")
    manifest = json.loads(body)
    checked(canonical(manifest) == body and {k:sha256(v.encode()).hexdigest() for k,v in module_texts(manifest).items()}
            == spec["sources_sha256"], "formal source or canonical manifest differs")
    checked(sha256(wrapper_source().encode()).hexdigest() == spec["wrapper_sha256"], "formal wrapper differs")
    checked(analysis_pins() == spec["analysis_sources_sha256"], "frozen native analysis sources differ")
    checked(runtime_template()[3] == spec["qualified_runtime_template"], "qualified runtime template differs")
    return spec, manifest


def accepted_prefix(spec, shard, folder=RUNTIME):
    rows, physical = [], None
    for previous in range(1, shard):
        target = folder / f"shard_{previous:02d}"
        paths = [target / p for p in ("drive_relay/AB_B_B02A_RESULT.json", "ARCHIVE_ACCEPTANCE.json", "NATIVE_AUDIT.json")]
        compact, accepted, audit = [base.read(p) for p in paths]
        saved = base.read(target / "SAVE_RESPONSE.json")
        compute = accepted["compute"]
        checked(compute == audit["compute"] and compute["ref"] == spec["shards"][previous-1]["cloud_ref"]
                and compute["kernel_id"] == saved["kernelId"] and compute["version"] == saved["versionNumber"] == 1
                and saved["ref"] == "/code/"+compute["ref"] and compute["provider_status"] == "COMPLETE"
                and compute["run_id"] == f"ab-b-b02a-{spec['contract_id'][:12]}-s{previous:02d}"
                and audit["contract_proof"] == base.proof(folder/"CONTRACT_FROZEN.json")
                and audit["endpoint"] == spec["endpoints"][previous-1], "actual prior Save/model/contract proof differs")
        checked(compact["contract_id"] == accepted["contract_id"] == audit["contract_id"] == spec["contract_id"]
                and compact["shard"] == accepted["shard"] == audit["shard"] == previous
                and compact["status"] == "COMPLETE" and compact["failure"] is compact["pending"] is None
                and audit["status"] == "NATIVE_FORMAL_SHARD_ARCHIVE_PASS"
                and accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
                and accepted["compact_result"] == audit["compact_proof"] == base.proof(paths[0])
                and audit["acceptance_proof"] == base.proof(paths[1]), "genuine accepted same-contract prefix required")
        checked(compact["evaluations_count"] == 6 and audit["planned_cells"] == audit["observed_cells"] == 6
                and compact["counts"] == audit["counts"] and compact["counts"]["optimizer_updates"] == 0
                and all(compact["archive"][k] == accepted["uploaded"][k] == audit["archive"][k]
                        for k in ("bytes", "sha256")), "prior complete shard/model/ledger archive differs")
        actual = compact["physical_roots"]
        checked(set(actual) == {r["id"] for r in spec["evaluation_roots"]} and len(set(actual.values())) == 6
                and actual == audit["physical_roots"] and (physical is None or actual == physical),
                "genuine prior six-root pairing differs")
        physical = actual
        rows.append(dict(shard=previous, compact=base.proof(paths[0]), acceptance=base.proof(paths[1]), audit=base.proof(paths[2])))
    return dict(expected_paired_roots=physical or {}, prior_shards=rows)


def notebook_code(spec, manifest, shard, prefix, latest):
    import inspect
    book, modules, lock, template = runtime_template()
    checked(template == spec["qualified_runtime_template"], "qualified setup/template changed")
    runtime = dict(spec, models_manifest=manifest, active_shard=shard, latest_compute_start_utc=latest,
                   native_lock_function=lock, **prefix)
    code = ("from datetime import datetime, timezone\nimport hashlib,json,subprocess,sys,tempfile\nfrom pathlib import Path\n"
        +inspect.getsource(base.read)+"\n"+inspect.getsource(base.write)+"\n"+inspect.getsource(base.proof)+"\n"
        +wrapper_source()+"\nwith tempfile.TemporaryDirectory(prefix='native-formal-code-') as temporary:\n"
        +"    source_root=Path(temporary)\n"+f"    for name, source in {modules!r}.items():\n"
        +"        (source_root/name).write_text(source,encoding='utf8')\n    (source_root/'ab_b').mkdir()\n"
        +f"    for name, source in {module_texts(manifest)!r}.items():\n"
        +"        (source_root/'ab_b'/name).write_text(source,encoding='utf8')\n    sys.path.insert(0,str(source_root))\n"
        +f"    cloud_job({runtime!r})\n")
    compile(code, "native-formal-notebook", "exec")
    return book, runtime, code


def prepare(spec, manifest, shard, *, folder=RUNTIME, latest=None):
    checked(1 <= shard <= 4, "formal shard must be1..4")
    prefix = accepted_prefix(spec, shard, folder)
    latest = latest or (datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    latest_time = datetime.fromisoformat(latest)
    checked(latest_time.tzinfo is not None and latest_time > datetime.now(timezone.utc), "future timezone-aware latest start required")
    book, runtime, code = notebook_code(spec, manifest, shard, prefix, latest)
    target = folder / f"shard_{shard:02d}"
    target.mkdir(exist_ok=False)
    base.write(target / "notebook.ipynb", dict(nbformat=4, nbformat_minor=5, metadata=book["metadata"],
        cells=[dict(cell_type="code", id="native-calibration", execution_count=None, outputs=[], metadata={}, source=code.splitlines(True))]))
    prepared = dict(contract_id=spec["contract_id"], shard=shard, ref=spec["shards"][shard-1]["cloud_ref"],
                    notebook=base.proof(target / "notebook.ipynb"), sources=spec["sources"], kernel_sources=spec["kernel_sources"],
                    latest_compute_start_utc=latest, prefix=prefix, automatic_replay=False)
    base.write(target / "SHARD_PREPARED.json", prepared)
    return prepared


def quota_admission(spec, shard, quota):
    total, used, reserved = [float(quota[k].removesuffix("s")) for k in ("totalTimeAllowed", "timeUsed", "timeReserved")]
    remaining = sum(s["lease_seconds"] for s in spec["shards"][shard-1:])
    if quota.get("isPayToScaleEnabled") is True or total-used-reserved < remaining:
        raise RuntimeError("WAITING_FREE_GPU: remaining unchanged matrix needs "+str(remaining)+" free seconds")
    return dict(available_seconds=total-used-reserved,remaining_lease_seconds=remaining)


def submit(spec, shard, folder=RUNTIME):
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.kaggle_adapter_20261024.account import authenticated_api, normalized_quota
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    target = folder / f"shard_{shard:02d}"
    stage = spec["shards"][shard-1]
    prep = base.read(target / "SHARD_PREPARED.json")
    checked(prep["prefix"] == accepted_prefix(spec, shard, folder) and prep["notebook"] == base.proof(target / "notebook.ipynb")
            and prep["ref"] == stage["cloud_ref"] and prep["contract_id"] == spec["contract_id"]
            and prep["kernel_sources"] == spec["kernel_sources"], "prepared native source/prefix identity differs")
    if any(p.exists() for p in (ROOT/"STOP", folder/"STOP", target/"STOP", target/"SAVE_ATTEMPT.json")):
        raise RuntimeError("STOP or original Save intent requires reconciliation")
    if datetime.now(timezone.utc) >= datetime.fromisoformat(prep["latest_compute_start_utc"]):
        raise RuntimeError("unsent notebook expired; preserve it and prepare an explicit append-only revision")
    relay = base.transport.checked_relay(ROOT, spec, folder)
    base.transport.verify_refreshable_delivery(ROOT, relay)
    api = authenticated_api()
    for ref in spec["sources"]:
        slug, version = ref.rsplit("/",1)
        checked(metadata(api, slug) == {"private":True, "version":int(version)}, "private input version changed")
    with api.build_kaggle_client() as client:
        quota = normalized_quota(client.kernels.kernels_api_client.get_accelerator_quota_statistics())["gpuQuota"]
    admission = quota_admission(spec,shard,quota)
    absent = targeted_absence(api, stage["cloud_ref"], {"ref":"lotus30/doastra-ab-b-so100-preflight-20261110-001"})
    base.write(target/"SAVE_ATTEMPT.json", dict(contract_id=spec["contract_id"], shard=shard, ref=stage["cloud_ref"],
        quota=quota, remaining_lease_seconds=admission["remaining_lease_seconds"], absence=absent, notebook=prep["notebook"],
        prefix=prep["prefix"], kernel_sources=spec["kernel_sources"], at=datetime.now(timezone.utc).isoformat(), automatic_replay=False))
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = stage["cloud_ref"], stage["cloud_ref"].split("/")[1]
    request.text = (target / "notebook.ipynb").read_text(encoding="utf8")
    request.language, request.kernel_type, request.is_private = "python", "notebook", True
    request.enable_gpu, request.enable_tpu, request.enable_internet = True, False, False
    request.machine_shape, request.session_timeout_seconds = "NvidiaTeslaT4", stage["lease_seconds"]
    request.dataset_data_sources, request.kernel_data_sources = spec["sources"], spec["kernel_sources"]
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    base.write(target/"SAVE_RESPONSE.json", saved)
    checked(saved["versionNumber"] == 1 and saved["ref"] == "/code/"+stage["cloud_ref"], "unexpected Save identity; reconcile original intent")
    return {k:saved[k] for k in ("ref", "kernelId", "versionNumber")}


def operation(name, shard=1, latest=None):
    configure()
    if name == "freeze":
        return freeze()
    spec, manifest = load()
    if name == "prepare":
        return prepare(spec, manifest, shard, latest=latest)
    if name == "status":
        return dict(contract_id=spec["contract_id"], planned_episodes=24, physical_units=6,
                    shards=[dict(id=s["id"], endpoint=s["endpoint_ids"][0],
                        prepared=(RUNTIME/f"shard_{s['id']:02d}/SHARD_PREPARED.json").exists(),
                        saved=(RUNTIME/f"shard_{s['id']:02d}/SAVE_RESPONSE.json").exists(),
                        accepted=(RUNTIME/f"shard_{s['id']:02d}/ARCHIVE_ACCEPTANCE.json").exists(),
                        audited=(RUNTIME/f"shard_{s['id']:02d}/NATIVE_AUDIT.json").exists()) for s in spec["shards"]])
    if name == "bind-relay":
        return base.transport.bind_relay(ROOT,spec,RUNTIME,"e74fae5602e6261253e4d8cd6471a60b20ebe5e9")
    relay = base.transport.relay_module(ROOT)
    target = RUNTIME / f"shard_{shard:02d}"
    with relay.writer(RUNTIME / f"control_shard_{shard:02d}"):
        if name == "submit":
            return submit(spec, shard)
        if name == "publish":
            return base.transport.publish_shard(ROOT,spec,shard,target,True)
        if not (target / "drive_relay/TRANSFER_ATTEMPT.json").exists():
            sys.path.insert(0,str(HERE.parent))
            import watch_formal
            return watch_formal.read_once(target)
        return base.transport.observe_shard(ROOT,spec,shard,target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("freeze","prepare","status","bind-relay","submit","publish","observe"))
    parser.add_argument("--shard",type=int,choices=range(1,5),default=1)
    parser.add_argument("--latest",help="Explicit UTC latest-start for a future-quota preparation; preserve expired preparations")
    args = parser.parse_args()
    print(json.dumps(operation(args.operation,args.shard,args.latest),indent=2))
