"""Run the preregistered reflected-block control from the same three snapshots."""
import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import inspect
import json
import sys

import operate as sibling

ROOT, HERE, base = sibling.ROOT, sibling.HERE, sibling.base
FIRST_WORK = sibling.WORK.with_name("near_goal_opposite_001")
FIRST_REF = "lotus30/doastra-ab-b-neargoal-opp-20261116-001"
SECOND_WORK = sibling.WORK.with_name("near_goal_opposite_002")
WORK, REF = FIRST_WORK, FIRST_REF
PLAN = HERE / "OPPOSITE_PLAN_001.md"
VERIFICATION = HERE / "OPPOSITE_VERIFICATION_001.json"
RECONCILIATION = HERE / "opposite002/ADMISSION_RECONCILIATION.json"
TIME_REVISION = HERE / "opposite003/RESOURCE_REVISION.json"


def select_attempt(number):
    global WORK, REF
    if number == 1:
        WORK, REF = FIRST_WORK, FIRST_REF
    elif number == 2:
        WORK = SECOND_WORK
        REF = "lotus30/doastra-ab-b-neargoal-opp-20261117-002"
    elif number == 3:
        WORK = FIRST_WORK.with_name("near_goal_opposite_003")
        REF = "lotus30/doastra-ab-b-neargoal-opp-20261117-003"
    else:
        raise ValueError("unregistered reflected-block attempt")


def reflected_block(original, alternative):
    import numpy as np

    return (2 * original.astype(np.float64) - alternative.astype(np.float64)).astype(np.float32)


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError("reflected-block transformation target differs")
    return source.replace(before, after)


def worker_source():
    code = (HERE / "worker.py").read_text(encoding="utf-8")
    code = replace_once(code, "def trial(", inspect.getsource(reflected_block) + "\n\ndef trial(")
    code = replace_once(code, "if arm=='SIBLING_BLOCK':", "if arm=='OPPOSITE_DELTA':")
    code = replace_once(code, "        load_head(reference,case['failing_endpoint'],spec,model_archive,data,historical,ledger)\n    else:",
        """        pending = reflected_block(original, pending)
        lower, upper = map(np.asarray, spec['action_bounds_m'])
        require(array_sha(pending) == case['opposite_delta_sha256']
                and np.all((pending >= lower) & (pending <= upper)),
                'reflected block differs from the admitted envelope or hash')
        load_head(reference,case['failing_endpoint'],spec,model_archive,data,historical,ledger)
    else:""")
    code = replace_once(code, "for arm in ('ORIGINAL','SIBLING_BLOCK'):", "for arm in ('OPPOSITE_DELTA',):")
    first = code.index("        require(len(result['trials'])==6")
    last = code.index("    except Exception as error:", first)
    code = code[:first] + """        require(len(result['trials']) == 3 and ledger.pending is None,
                'incomplete reflected-block control')
        valid = all(row['status'] in ('SUCCESS', 'TIMEOUT') for row in result['trials'])
        successes = sum(row['status'] == 'SUCCESS' for row in result['trials'])
        result.update(status='COMPLETE' if valid else 'INCOMPLETE',
                      opposite_successes=successes if valid else None)
""" + code[last:]
    compile(code, "near_goal_opposite_worker.py", "exec")
    return code


def sources():
    return sibling.parent.programs() | {"near_goal_intervention.py": worker_source()}


def pins():
    bundled = sources() | sibling.parent.prior.fit.sources()
    return {name: sha256(code.encode()).hexdigest() for name, code in bundled.items()}


def payload(spec):
    return sibling.parent.prior.prior.canonical({k: v for k, v in spec.items() if k != "contract_id"})


def freeze_time_revision():
    spec = load(SECOND_WORK)
    old_target = SECOND_WORK / "shard_01"
    prepared = base.read(old_target / "SHARD_PREPARED.json")
    note = base.read(TIME_REVISION)
    sibling.require(
        {p.name for p in old_target.iterdir()} == {"notebook.ipynb", "SHARD_PREPARED.json"}
        and prepared["notebook"] == base.proof(old_target / "notebook.ipynb")
        and prepared["contract_id"] == spec["contract_id"] == note["previous_contract"]
        and datetime.now(timezone.utc) >= datetime.fromisoformat(prepared["latest_compute_start_utc"]),
        "only the expired unsent control package can be superseded")
    old_stage = spec["shards"][0]
    active, lease = 1200, 1260
    available = note["free_seconds"]
    sibling.require(
        note["drive_preflight"] == "PASS"
        and spec["timing_projection"]["projected_active_seconds"] < active
        and lease <= available < old_stage["lease_seconds"]
        and lease - active == old_stage["lease_seconds"] - old_stage["active_seconds"] == 60,
        "timing projection and measured free allowance must fit the complete protocol")
    spec.update(
        cloud_ref=REF, compiled_utc=datetime.now(timezone.utc).isoformat(),
        shards=[dict(old_stage, cloud_ref=REF, active_seconds=active, lease_seconds=lease)],
        resource_revision=dict(previous_contract=base.proof(SECOND_WORK / "CONTRACT_FROZEN.json"),
                               previous_notebook=prepared["notebook"],
                               previous_preparation=base.proof(old_target / "SHARD_PREPARED.json"),
                               evidence=base.proof(TIME_REVISION)))
    spec["contract_id"] = sha256(payload(spec)).hexdigest()
    WORK.mkdir()
    base.write(WORK / "CONTRACT_FROZEN.json", spec)
    return {"contract_id": spec["contract_id"], "active_seconds": active, "lease_seconds": lease}


def freeze():
    sibling.parent.prior.fit.admitted()
    sibling.require(not WORK.exists(), "preserve the existing reflected-block attempt")
    if WORK not in (FIRST_WORK, SECOND_WORK):
        return freeze_time_revision()
    if WORK != FIRST_WORK:
        spec = load(FIRST_WORK)
        prior_response = FIRST_WORK / "shard_01/SAVE_RESPONSE.json"
        reconciliation = base.read(RECONCILIATION)
        sibling.require(
            base.read(prior_response) == {"error": "Maximum batch GPU session count of 2 reached."}
            and reconciliation["ref"] == FIRST_REF
            and reconciliation["exact_source"]["http_status"] == 403
            and reconciliation["exact_session"]["http_status"] == 404
            and reconciliation["listing_complete"] and not reconciliation["owned_match"]
            and reconciliation["account_witness"]["private"]
            and all(row["state"] == "COMPLETE" for row in reconciliation["prior_other_gpu_session_statuses"]),
            "capacity refusal and releases must be reconciled first")
        spec.update(
            cloud_ref=REF, compiled_utc=datetime.now(timezone.utc).isoformat(),
            shards=[dict(spec["shards"][0], cloud_ref=REF)],
            previous_admission=dict(
                contract=base.proof(FIRST_WORK / "CONTRACT_FROZEN.json"),
                response=base.proof(prior_response), reconciliation=base.proof(RECONCILIATION)))
        spec["contract_id"] = sha256(payload(spec)).hexdigest()
        WORK.mkdir()
        base.write(WORK / "CONTRACT_FROZEN.json", spec)
        return {"contract_id": spec["contract_id"], "limits": spec["limits"]}
    original = sibling.load()
    audit_path = HERE / "AUDIT_001.json"
    audit = base.read(audit_path)
    phase_path = HERE / "BAND_READOUT_001.json"
    phase = base.read(phase_path)
    verification = base.read(VERIFICATION)
    sibling.require(audit["status"] == "SIBLING_BLOCK_ALL_THREE_PAIRS_VERIFIED"
        and audit["decision"] == "LOCAL_SIBLING_BLOCK_EFFECT"
        and all(row["rows"][1]["status"] == "SUCCESS" for row in audit["cases"])
        and phase["status"] == "HAND_BACK_AND_BAND_CHRONOLOGY_VERIFIED"
        and audit["contract_id"] == phase["contract_id"] == original["contract_id"]
        and phase["audit"] == base.proof(audit_path)
        and phase["archive"] == audit["archive"]
        and verification["status"] == "REFLECTED_BLOCK_HAND_BACK_TEST_PASSED"
        and verification["programs_sha256"] == pins(), "qualified reflected control inputs required")
    cases = []
    for case, row in zip(original["cases"], phase["cases"], strict=True):
        sibling.require(case["id"] == row["case"] and case["cut_control"] == row["cut_control"]
            and row["opposite_delta"]["inside_native_envelope"]
            and row["opposite_delta"]["lane_norm_rounding_max_mm"] <= .0001,
            "reflected controls differ from qualified cases")
        cases.append(dict(case, opposite_delta_sha256=row["opposite_delta"]["raw_block_sha256"]))
    limits = dict(controls=2586, physics_steps=129300, restores=3, resets=0, teacher_queries=0,
                  teacher_nfe=0, optimizer_updates=0, native_policy_queries=435, fte_queries=444)
    spec = dict(original, schema="ab-b-near-goal-reflected-delta-v1", cloud_ref=REF, cases=cases,
        compiled_utc=datetime.now(timezone.utc).isoformat(), parent_intervention=base.proof(audit_path),
        reflected_feasibility=base.proof(phase_path), plan=base.proof(PLAN),
        verification=base.proof(VERIFICATION), programs_sha256=pins(), limits=limits,
        shards=[dict(id=1, cloud_ref=REF, endpoint_indexes=[1, 3], active_seconds=1260,
                     lease_seconds=1320, archive_cap_bytes=16*1024**2, limits=limits)],
        timing_projection=dict(max_controls=2586, seconds_per_control=.252754, multiplier=1.25,
            setup_allowance_seconds=360, projected_active_seconds=2586*.252754*1.25+360),
        decision_rule=dict(required_cases=3, original_successes=0, sibling_successes=3,
            primary="Number of successes with the same per-lane displacement in the opposite direction"),
        question="Can reversing the first-block displacement preserve the rescue with unchanged continuation?")
    sibling.require(len(payload(spec)) < 48*1024, "reflected control specification capacity exceeded")
    spec["contract_id"] = sha256(payload(spec)).hexdigest()
    WORK.mkdir()
    base.write(WORK / "CONTRACT_FROZEN.json", spec)
    return {"contract_id": spec["contract_id"], "limits": limits}


def load(folder=None):
    folder = WORK if folder is None else folder
    spec = base.read(folder / "CONTRACT_FROZEN.json")
    sibling.require(sha256(payload(spec)).hexdigest() == spec["contract_id"]
        and spec["programs_sha256"] == pins()
        and spec["wrapper_sha256"] == sha256(sibling.wrapper().encode()).hexdigest()
        and spec["parent_intervention"] == base.proof(HERE / "AUDIT_001.json")
        and spec["reflected_feasibility"] == base.proof(HERE / "BAND_READOUT_001.json")
        and spec["plan"] == base.proof(PLAN) and spec["verification"] == base.proof(VERIFICATION),
        "frozen reflected control changed")
    return spec


def prepare(spec, *, work=None, ref=None, programs=None):
    sibling.parent.prior.fit.admitted()
    work = WORK if work is None else work
    ref = REF if ref is None else ref
    programs = sources() if programs is None else programs
    require_pins = programs | sibling.parent.prior.fit.sources()
    sibling.require(spec["programs_sha256"] == {name: sha256(code.encode()).hexdigest()
                    for name, code in require_pins.items()}, "prepared worker sources differ from contract")
    book, setup, native_lock, _ = sibling.parent.prior.prior.runtime_template()
    latest = (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat()
    runtime = dict(spec, active_shard=1, latest_compute_start_utc=latest, native_lock_function=native_lock)
    code = (
        "from datetime import datetime, timezone\nimport hashlib,json,subprocess,sys,tempfile\nfrom pathlib import Path\n"
        + "\n".join(inspect.getsource(fn) for fn in (base.read, base.write, base.proof)) + "\n"
        + sibling.wrapper()
        + "\nwith tempfile.TemporaryDirectory(prefix='reflected-block-code-') as temporary:\n"
        + "    source_root=Path(temporary)\n    (source_root/'ab_b').mkdir()\n"
        + f"    for name,text in {(setup | sibling.parent.prior.fit.sources())!r}.items():\n"
        + "        (source_root/name).write_text(text,encoding='utf-8')\n"
        + f"    for name,text in {programs!r}.items():\n"
        + "        (source_root/'ab_b'/name).write_text(text,encoding='utf-8')\n"
        + "    sys.path.insert(0,str(source_root))\n"
        + f"    cloud_job({runtime!r})\n"
    )
    compile(code, "near-goal-reflected-notebook", "exec")
    target = work / "shard_01"
    target.mkdir()
    notebook = target / "notebook.ipynb"
    base.write(notebook, dict(nbformat=4, nbformat_minor=5, metadata=book["metadata"],
        cells=[dict(cell_type="code", id="reflected-block", execution_count=None,
                    outputs=[], metadata={}, source=code.splitlines(True))]))
    prepared = dict(contract_id=spec["contract_id"], shard=1, ref=ref, notebook=base.proof(notebook),
        sources=spec["sources"], kernel_sources=spec["kernel_sources"],
        latest_compute_start_utc=latest, automatic_replay=False)
    base.write(target / "SHARD_PREPARED.json", prepared)
    return prepared


def renew_unsent(spec, now=None, *, work=None, ref=None):
    sibling.parent.prior.fit.admitted()
    now = datetime.now(timezone.utc) if now is None else now
    work = WORK if work is None else work
    ref = REF if ref is None else ref
    target = work / "shard_01"
    notebook = target / "notebook.ipynb"
    receipt = target / "SHARD_PREPARED.json"
    previous_revision = target / "PREPARATION_REVISION_001.json"
    entries = list(target.iterdir())
    allowed = {notebook.name, receipt.name}
    if previous_revision.exists():
        allowed.add(previous_revision.name)
    sibling.require(
        work.resolve(strict=True) == work and ROOT in work.parents
        and target.resolve(strict=True) == target
        and {p.name for p in entries} == allowed
        and all(p.is_file() and not p.is_symlink() for p in entries)
        and not (work / "STOP").exists(), "only a verified unsent preparation can be renewed")
    prepared = base.read(receipt)
    if previous_revision.exists():
        sibling.require(base.read(previous_revision)["current"] == prepared, "prior renewal differs")
    previous = prepared["latest_compute_start_utc"]
    sibling.require(
        prepared["contract_id"] == spec["contract_id"] and prepared["ref"] == ref
        and prepared["shard"] == 1 and prepared["automatic_replay"] is False
        and prepared["notebook"] == base.proof(notebook)
        and prepared["sources"] == spec["sources"] and prepared["kernel_sources"] == spec["kernel_sources"]
        and now >= datetime.fromisoformat(previous), "unexpired or mismatched preparation")
    latest = (now + timedelta(hours=3)).isoformat()
    body = notebook.read_bytes()
    sibling.require(body.count(previous.encode()) == 1, "the notebook deadline must occur exactly once")
    revised = body.replace(previous.encode(), latest.encode())
    book = json.loads(revised)
    compile("".join(book["cells"][0]["source"]), "renewed-reflected-notebook", "exec")

    history = work / "preparation_history"
    history.mkdir(exist_ok=True)
    sibling.require(history.resolve(strict=True) == history, "preparation history left the run")
    original = history / f"shard_01_{prepared['notebook']['sha256'][:16]}"
    staged = work / "shard_01_RENEW_PENDING"
    sibling.require(not original.exists() and not staged.exists(), "reconcile the original renewal first")
    staged.mkdir()
    next_notebook = staged / notebook.name
    next_notebook.write_bytes(revised)
    current = dict(prepared, notebook=base.proof(next_notebook), latest_compute_start_utc=latest)
    base.write(staged / receipt.name, current)
    evidence = dict(status="EXPIRED_UNSENT_NOTEBOOK_DEADLINE_RENEWED", original=prepared, current=current,
                    archived_original=original.relative_to(work).as_posix(),
                    provider_calls=0, science_changed=False, automatic_replay=False)
    base.write(staged / "PREPARATION_REVISION_001.json", evidence)
    target.rename(original)
    try:
        staged.rename(target)
    except OSError:
        original.rename(target)
        raise
    return evidence


def operation(name):
    sibling.parent.prior.prior.configure()
    base.transport.B02A = WORK.relative_to(ROOT)
    if name == "freeze":
        return freeze()
    spec = load()
    if name == "prepare":
        return prepare(spec)
    if name == "bind-relay":
        return base.transport.bind_relay(ROOT, spec, WORK, "e74fae5602e6261253e4d8cd6471a60b20ebe5e9")
    target = WORK / "shard_01"
    with base.transport.relay_module(ROOT).writer(WORK / "control_shard_01"):
        if name == "renew-unsent":
            sibling.require(not (WORK / "PREPARATION_WITHDRAWN.json").exists(), "preparation was superseded")
            return renew_unsent(spec)
        if name == "submit":
            sibling.require(not (WORK / "PREPARATION_WITHDRAWN.json").exists(), "preparation was superseded")
            return sibling.parent.prior.submit(WORK, spec, 1)
        if name == "publish":
            return base.transport.publish_shard(ROOT, spec, 1, target, True)
        if (target / "ARCHIVE_ACCEPTANCE.json").exists():
            return base.read(target / "ARCHIVE_ACCEPTANCE.json")
        if (target / "drive_relay/TRANSFER_ATTEMPT.json").exists():
            return base.transport.observe_shard(ROOT, spec, 1, target)
        sys.path.insert(0, str(HERE.parent))
        import watch_formal
        return watch_formal.read_once(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",
                        choices=("freeze", "prepare", "renew-unsent", "bind-relay", "submit", "publish", "observe"))
    parser.add_argument("--attempt", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    select_attempt(args.attempt)
    try:
        print(json.dumps(operation(args.operation), indent=2))
    except Exception as error:
        detail = str(error)[:300] if isinstance(error, (ValueError, RuntimeError, FileExistsError)) else None
        print(json.dumps({"error_type": type(error).__name__, "safe_detail": detail}))
        raise SystemExit(1) from None
