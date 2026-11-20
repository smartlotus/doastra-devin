"""Split the full, still-unsent reflected control into two immutable cut rosters."""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil
import sys

import opposite


ROOT, HERE, base = opposite.ROOT, opposite.HERE, opposite.base
WORK = opposite.FIRST_WORK.with_name("near_goal_opposite_split_001")
PLAN = HERE / "REFLECTED_SPLIT_PLAN.md"
ANCESTOR = "e74fae5602e6261253e4d8cd6471a60b20ebe5e9"
WORKER = "near_goal_intervention.py"
THREE_TRIALS = "require(len(result['trials']) == 3 and ledger.pending is None,"
DECLARED_TRIALS = "require(len(result['trials']) == len(spec['cases']) and ledger.pending is None,"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def programs():
    result = opposite.sources()
    result[WORKER] = opposite.replace_once(result[WORKER], THREE_TRIALS, DECLARED_TRIALS)
    compile(result[WORKER], WORKER, "exec")
    return result


def pins():
    packet = programs() | opposite.sibling.parent.prior.fit.sources()
    return {name: sha256(code.encode()).hexdigest() for name, code in packet.items()}


def folder(batch):
    return WORK / f"batch_{batch:02d}"


def contract_for(spec):
    return sha256(opposite.payload(spec)).hexdigest()


def split_limits(cases):
    controls = sum(1000-row["cut_control"] for row in cases)
    native = len(cases) + sum(ceil((1000-row["cut_control"])/6) for row in cases)
    return dict(controls=controls, physics_steps=50*controls, restores=len(cases),
                resets=0, teacher_queries=0, teacher_nfe=0, optimizer_updates=0,
                native_policy_queries=native, fte_queries=native+3*len(cases))


def original_inputs():
    opposite.select_attempt(3)
    original = opposite.load()
    parent = opposite.WORK
    prep_path = parent / "shard_01/SHARD_PREPARED.json"
    prep = base.read(prep_path)
    require({p.name for p in prep_path.parent.iterdir()} == {"notebook.ipynb", "SHARD_PREPARED.json"}
            and prep["notebook"] == base.proof(prep_path.parent/"notebook.ipynb")
            and prep["contract_id"] == original["contract_id"], "original full-run preparation must remain unsent")
    return original, parent, dict(original_spec=base.proof(parent/"CONTRACT_FROZEN.json"),
                                  original_prepared=base.proof(prep_path), original_notebook=prep["notebook"])


def compile_specs(original, source, now):
    rosters = (original["cases"][:2], original["cases"][2:])
    require([[row["id"] for row in roster] for roster in rosters] == [["mr-r06","mr-r07"],["mr-r08"]],
            "fixed ordered root partition differs")
    cpu = base.read(HERE / "CPU_PREFIX_AUDIT_001.json")
    require(cpu["status"] == "CPU_PREFIX_RESULT_RECONCILED"
            and cpu["raw"] == base.proof(HERE / "CPU_PREFIX_NATIVE_RESULT_001.json"),
            "verified independent CPU prefix required")
    specs = []
    for batch, (cases, active, lease) in enumerate(zip(rosters, (940,660), (1000,720), strict=True), 1):
        limits = split_limits(cases)
        prediction = limits["controls"] * .252754 * 1.25 + 360
        require(prediction < active and lease - active == 60, "batch timing must preserve 60 seconds for archival")
        ref = f"lotus30/doastra-ab-b-neargoal-split-20261117-{batch:02d}"
        spec = dict(original, cloud_ref=ref, schema="ab-b-reflected-split-v1", compiled_utc=now,
            cases=cases, limits=limits, programs_sha256=pins(), split_batch=batch,
            split_parent=source, split_plan=base.proof(PLAN), cpu_prefix_audit=base.proof(HERE/"CPU_PREFIX_AUDIT_001.json"),
            timing_projection=dict(original["timing_projection"], max_controls=limits["controls"],
                                   projected_active_seconds=prediction),
            decision_rule=dict(original["decision_rule"], interpretation="Both split archives must be accepted",
                               current_batch_required_cases=len(cases)),
            shards=[dict(original["shards"][0], cloud_ref=ref, active_seconds=active,
                         lease_seconds=lease, limits=limits)])
        spec["contract_id"] = contract_for(spec)
        specs.append(spec)
    totals = Counter(specs[0]["limits"])
    totals.update(specs[1]["limits"])
    require(dict(totals) == original["limits"], "split must preserve every scientific operation cap")
    return specs


def admitted():
    opposite.sibling.parent.prior.fit.admitted()
    require(not (WORK / "STOP").exists(), "split experiment STOP is active")


def freeze():
    admitted()
    require(not WORK.exists(), "preserve existing split contract")
    original, parent, source = original_inputs()
    now = datetime.now(timezone.utc).isoformat()
    specs = compile_specs(original, source, now)
    WORK.mkdir()
    for batch, spec in enumerate(specs, 1):
        folder(batch).mkdir()
        base.write(folder(batch)/"CONTRACT_FROZEN.json", spec)
    binding = dict(status="TWO_REFLECTED_BATCHES_FROZEN", compiled_utc=now,
                   source=source, prior_runtime=parent.relative_to(ROOT).as_posix(),
                   full_limits=original["limits"], active_seconds=1600, lease_seconds=1720,
                   batches=[dict(number=i, ref=spec["cloud_ref"], contract=spec["contract_id"],
                                 cases=[row["id"] for row in spec["cases"]],
                                 proof=base.proof(folder(i)/"CONTRACT_FROZEN.json"))
                            for i, spec in enumerate(specs,1)], automatic_replay=False)
    base.write(WORK/"SPLIT_FROZEN.json", binding)
    return binding


def load(batch):
    path = folder(batch)/"CONTRACT_FROZEN.json"
    spec = base.read(path)
    binding = base.read(WORK/"SPLIT_FROZEN.json")
    record = binding["batches"][batch-1]
    require(record["proof"] == base.proof(path) and record["contract"] == spec["contract_id"] == contract_for(spec)
            and spec["programs_sha256"] == pins() and spec["split_plan"] == base.proof(PLAN)
            and spec["cpu_prefix_audit"] == base.proof(HERE/"CPU_PREFIX_AUDIT_001.json")
            and spec["split_batch"] == batch and record["ref"] == spec["cloud_ref"],
            "frozen split batch differs")
    return spec


def notebook_parts(work, spec):
    target = work / "shard_01"
    path = target / "notebook.ipynb"
    receipt = base.read(target / "SHARD_PREPARED.json")
    require(receipt == dict(contract_id=spec["contract_id"], shard=1, ref=spec["cloud_ref"],
                notebook=base.proof(path), sources=spec["sources"], kernel_sources=spec["kernel_sources"],
                latest_compute_start_utc=receipt["latest_compute_start_utc"], automatic_replay=False),
            "notebook preparation proof differs from the frozen contract")
    book = base.read(path)
    cell, = book["cells"]
    lines = cell.pop("source")
    tree = ast.parse("".join(lines))
    worker_dicts = []
    for loop in ast.walk(tree):
        if not isinstance(loop, ast.For) or not isinstance(loop.iter, ast.Call):
            continue
        call = loop.iter.func
        if not isinstance(call, ast.Attribute) or call.attr != "items" or not isinstance(call.value, ast.Dict):
            continue
        embedded = ast.literal_eval(call.value)
        if WORKER in embedded:
            worker_dicts.append(embedded)
            lines[loop.lineno - 1] = "embedded worker sources\n"
    worker_dict, = worker_dicts
    job, = (node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "cloud_job")
    runtime = ast.literal_eval(job.args[0])
    native_lock = runtime["native_lock_function"]
    require(runtime == dict(spec, active_shard=1, latest_compute_start_utc=receipt["latest_compute_start_utc"],
                            native_lock_function=native_lock), "notebook job differs from the frozen contract")
    lines[job.lineno - 1] = "frozen cloud job\n"
    return book, lines, worker_dict, native_lock, receipt


def verify_partition():
    old, parent, source = original_inputs()
    binding = base.read(WORK / "SPLIT_FROZEN.json")
    specs = [load(i) for i in (1, 2)]
    require(specs == compile_specs(old, source, binding["compiled_utc"])
            and binding["full_limits"] == old["limits"]
            and binding["active_seconds"] == sum(s["shards"][0]["active_seconds"] for s in specs)
            and binding["lease_seconds"] == sum(s["shards"][0]["lease_seconds"] for s in specs),
            "frozen partition differs from the full ordered roster or limits")
    old_book, old_scaffold, old_programs, old_lock, _ = notebook_parts(parent, old)
    revised_worker = opposite.replace_once(old_programs[WORKER], THREE_TRIALS, DECLARED_TRIALS)
    preparations = []
    for batch, spec in enumerate(specs, 1):
        book, scaffold, program, lock, receipt = notebook_parts(folder(batch), spec)
        require((book, scaffold, lock) == (old_book, old_scaffold, old_lock),
                "notebook environment, setup or execution wrapper differs")
        require(program == dict(old_programs, **{WORKER: revised_worker}),
                "embedded source changed outside the trial count assertion")
        preparations.append(receipt)
    return dict(status="FULL_ORDERED_REFLECTED_PARTITION_VERIFIED", source=source,
                binding=base.proof(WORK / "SPLIT_FROZEN.json"), preparations=preparations,
                case_order=[case["id"] for case in old["cases"]], operation_caps=old["limits"],
                active_seconds=binding["active_seconds"], lease_seconds=binding["lease_seconds"],
                embedded_source_change="completed trials must equal the number of declared cases",
                automatic_replay=False)


def withdraw_single_session():
    admitted()
    partition = verify_partition()
    _, parent, _ = original_inputs()
    guard = base.transport.relay_module(ROOT).writer
    with guard(parent/"control_shard_01"):
        require(not any((parent/"shard_01"/name).exists() for name in ("SAVE_ATTEMPT.json","SAVE_RESPONSE.json")),
                "original Save must be reconciled")
        path = parent/"PREPARATION_WITHDRAWN.json"
        require(not path.exists(), "original preparation already withdrawn")
        value = dict(status="SUPERSEDED_BEFORE_ANY_SAVE", original=partition["source"],
                     split=partition["binding"], automatic_replay=False)
        base.write(path, value)
    return value


def audit_batch(spec, work):
    import audit_opposite

    cpu = base.read(HERE / "CPU_PREFIX_AUDIT_001.json")
    raw = HERE / "CPU_PREFIX_NATIVE_RESULT_001.json"
    require(cpu["raw"] == base.proof(raw), "CPU prefix source changed")
    prefixes = {row["case"]: row["controls"] for row in base.read(raw)["trials"] if row["arm"] == "OPPOSITE_DELTA"}
    result = audit_opposite.verify(spec, work, cpu_prefixes=prefixes)
    base.write(work/"AUDIT.json", result)
    return result


def combine():
    audits = [base.read(folder(i)/"AUDIT.json") for i in (1,2)]
    for i, result in enumerate(audits,1):
        spec = load(i)
        require(result["contract_id"] == spec["contract_id"]
                and result["status"] in ("REFLECTED_CONTROL_VERIFIED", "REFLECTED_COMPARISON_UNAVAILABLE")
                and [row["case"] for row in result["cases"]] == [row["id"] for row in spec["cases"]],
                "the exact complete batch audit is required")
    comparable = all(audit["status"] == "REFLECTED_CONTROL_VERIFIED" for audit in audits)
    opposite_successes = sum(audit["opposite_successes"] for audit in audits) if comparable else None
    decisions = ("DIRECTION_SENSITIVITY_FOR_TESTED_PAIR", "MIXED_ACROSS_OPENED_ROOTS",
                 "MIXED_ACROSS_OPENED_ROOTS", "BOTH_TESTED_DIRECTIONS_SUCCEEDED")
    result = dict(status="ALL_THREE_REFLECTED_CASES_AUDITED" if comparable else "REFLECTED_COMPARISON_UNAVAILABLE",
        case_order=[row["case"] for audit in audits for row in audit["cases"]],
        successes=dict(original=0,sibling=3,opposite=opposite_successes),
        decision=decisions[opposite_successes] if comparable else "REFLECTED_COMPARISON_UNAVAILABLE",
        batches=audits, opened_development_only=True)
    base.write(WORK/"FINAL_COMPARISON.json", result)
    return result


def operation(name, batch):
    prior = opposite.sibling.parent.prior
    prior.prior.configure()
    work = folder(batch)
    base.transport.B02A = work.relative_to(ROOT)
    if name == "freeze":
        return freeze()
    if name == "withdraw-unsent":
        return withdraw_single_session()
    if name == "verify-partition":
        return verify_partition()
    if name == "combine":
        return combine()
    spec = load(batch)
    if name == "prepare":
        admitted()
        return opposite.prepare(spec, work=work, ref=spec["cloud_ref"], programs=programs())
    if name == "bind-relay":
        admitted()
        return base.transport.bind_relay(ROOT,spec,work,ANCESTOR)
    target = work / "shard_01"
    with base.transport.relay_module(ROOT).writer(work/"control_shard_01"):
        if name == "renew-unsent":
            admitted()
            verify_partition()
            return opposite.renew_unsent(spec, work=work, ref=spec["cloud_ref"])
        if name == "submit":
            admitted()
            partition = verify_partition()
            _, parent, _ = original_inputs()
            mark = base.read(parent/"PREPARATION_WITHDRAWN.json")
            require(mark["original"] == partition["source"] and mark["split"] == partition["binding"],
                    "original single-session package must be preserved and withdrawn")
            if batch == 2:
                accepted = base.read(folder(1)/"shard_01/ARCHIVE_ACCEPTANCE.json")
                require(accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
                        and accepted["contract_id"] == load(1)["contract_id"],
                        "first split archive must be accepted before the second admission")
            return prior.submit(work, spec, 1)
        if name == "publish":
            return base.transport.publish_shard(ROOT,spec,1,target,True)
        if name == "audit":
            return audit_batch(spec,work)
        if (target/"ARCHIVE_ACCEPTANCE.json").exists():
            return base.read(target/"ARCHIVE_ACCEPTANCE.json")
        if (target/"drive_relay/TRANSFER_ATTEMPT.json").exists():
            return base.transport.observe_shard(ROOT,spec,1,target)
        sys.path.insert(0,str(HERE.parent))
        import watch_formal
        return watch_formal.read_once(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("freeze", "prepare", "bind-relay", "verify-partition", "withdraw-unsent",
                                           "renew-unsent", "submit", "observe", "publish", "audit", "combine"))
    cli.add_argument("--batch", type=int, choices=(1,2), default=1)
    args = cli.parse_args()
    try:
        print(json.dumps(operation(args.operation, args.batch), indent=2))
    except Exception as error:
        print(json.dumps(dict(error_type=type(error).__name__,
                              detail=str(error)[:260] if isinstance(error,(ValueError,RuntimeError)) else None)))
        raise SystemExit(1) from None
