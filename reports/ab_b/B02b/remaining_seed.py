"""Run the three fixed remaining endpoints under the approved eight-hour scope."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2]
ROOT = TASK.parents[1]
RUNTIME = ROOT / ".runtime/ab_b_local_20261110/bottleneck_remaining_seed_001"
ORIGINAL = RUNTIME.parent / "bottleneck_formal_002"
sys.path[:0] = [str(ROOT), str(TASK / "research/ab_b"), str(ROOT / ".runtime/ops_ab_b/research/ab_b")]
import bottleneck_contract as contract
from advance_formal import invoke, quota, process_exists
from watch_formal import write


def read(path):
    return json.loads(path.read_bytes())


def frozen_spec():
    spec = read(RUNTIME / "CONTRACT_FROZEN.json")
    identity = {key: value for key, value in spec.items() if key != "contract_id"}
    if sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != spec["contract_id"]:
        raise ValueError("remaining contract digest differs")
    return spec


def configure():
    proxy = os.environ.get("AB_B_KAGGLE_PROXY", "http://127.0.0.1:1089")
    os.environ.setdefault("HTTP_PROXY", proxy)
    os.environ.setdefault("HTTPS_PROXY", proxy)
    os.environ.setdefault("AB_B_DRIVE_PROXY", proxy)
    contract.configure("formal")
    contract.RUNTIME = RUNTIME.relative_to(ROOT)
    contract.transport.B02A = contract.RUNTIME


def freeze():
    if RUNTIME.exists() or (ROOT / "STOP").exists():
        raise RuntimeError("new remaining contract without STOP required")
    if any((ORIGINAL / "shard_02" / name).exists() for name in ("SAVE_ATTEMPT.json", "SAVE_RESPONSE.json")):
        raise RuntimeError("the original second seed group must remain unsent")
    spec = read(ORIGINAL / "CONTRACT_FROZEN.json")
    audit_path = ORIGINAL / "continuation_002/FIRST_GROUP_AUDIT_CORRECTED.json"
    audit = read(audit_path)
    compact_path = ORIGINAL / "shard_01/drive_relay/AB_B_B02A_RESULT.json"
    acceptance_path = ORIGINAL / "shard_01/ARCHIVE_ACCEPTANCE.json"
    compact, accepted = read(compact_path), read(acceptance_path)
    first = audit["shards"][0]
    if (audit["contract_id"] != spec["contract_id"] or audit["missing_unaccepted_shards"] != [2]
            or len(audit["shards"]) != 1 or first["status"] != "COMPLETE"
            or first["counts"]["optimizer_updates"] != 3000 or len(first["evaluations"]) != 60
            or any(r["status"] in ("NOT_RUN", "TECHNICAL_UNKNOWN") for r in first["evaluations"])
            or compact["physical_roots"] != first["physical_roots"]
            or accepted["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or accepted["compact_result"] != contract.proof(compact_path)):
        raise ValueError("complete audited first seed group required")
    original_id = spec.pop("contract_id")
    spec.pop("split_timing", None)
    spec.pop("supersedes_unsent", None)
    spec.update(partition_mode="endpoint", remaining_seed=954111002,
        purpose="Complete the three fixed seed2 endpoints as individual bounded provider leases",
        cloud_ref="lotus30/doastra-ab-b-bottleneck-remain-20261111-001",
        compiled_utc=datetime.now(timezone.utc).isoformat(),
        expected_paired_roots=compact["physical_roots"],
        completed_seed_group=dict(contract_id=original_id, elapsed_seconds=compact["elapsed_seconds"],
            compact_path=compact_path.relative_to(ROOT).as_posix(), compact=contract.proof(compact_path),
            acceptance_path=acceptance_path.relative_to(ROOT).as_posix(), acceptance=contract.proof(acceptance_path),
            audit_path=audit_path.relative_to(ROOT).as_posix(), audit=contract.proof(audit_path)),
        scheduling="Each remaining endpoint is trained once for1000 updates and evaluated on all20 original paired roots in frozen order.",
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TASK).decode().strip(),
        sources_sha256={name: sha256(path.read_text(encoding="utf8").encode()).hexdigest()
                        for name, path in contract.source_paths(ROOT).items()})
    selected = [e for e in spec["endpoints"] if e["seed"] == spec["remaining_seed"]]
    if len(selected) != 3:
        raise ValueError("all three fixed remaining endpoints required")
    spec["shards"] = [dict(id=i, active_seconds=4700, lease_seconds=4760,
        cloud_ref=f"lotus30/doastra-ab-b-bottleneck-remain-20261111-001-e{i:02d}",
        archive_cap_bytes=64*1024**2, endpoint_ids=[endpoint["id"]], limits=dict(
            controls=20000, physics_steps=1000000, teacher_queries=0, teacher_nfe=0,
            fte_queries=3340, resets=20, optimizer_updates=1000))
        for i, endpoint in enumerate(selected, 1)]
    qualification = read(ROOT / contract.QUALIFICATION / "shard_01/drive_relay/AB_B_B02A_RESULT.json")
    q = qualification["qualification"]
    timed_queries = sum(sum(row["query_seconds"]) for row in q["all_arms"].values())
    projection = (20000 * spec["stage_cost"]["projection"]["full_120000_control_evaluation_seconds"] / 120000
                  + qualification["elapsed_seconds"] + (q["elapsed_seconds"]-timed_queries)*1000/12 + 30)
    upper = audit["timing"]["observed_stage_conservative_upper_seconds"] + 3*4760
    if projection > 4700 or upper > spec["parent_stage_seconds_cap"]:
        raise ValueError("unchanged remaining matrix exceeds observed time projection or authorized stage total")
    spec["remaining_timing"] = dict(per_endpoint_projection_seconds=projection,
                                    total_stage_upper_including_leases_seconds=upper)
    spec["contract_id"] = sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    RUNTIME.mkdir()
    contract.write(RUNTIME / "CONTRACT_FROZEN.json", spec)
    contract.write(ORIGINAL / "REMAINING_ENDPOINTS_SUPERSEDED.json", dict(
        unsent_shard=2, old_contract_id=original_id, successor_contract_id=spec["contract_id"],
        scientific_scope="Same three seed2 endpoints,1000 updates each and60 full paired episodes",
        reason="Provider free quota cannot reserve the original single seed-group lease", scientific_calls_replayed=0))
    return dict(status="REMAINING_ENDPOINTS_FROZEN", contract_id=spec["contract_id"],
                endpoints=selected, projection=spec["remaining_timing"])


def action(operation, shard, ancestor=None):
    spec = frozen_spec()
    if operation == "prepare":
        return contract.prepare(ROOT, RUNTIME, shard)
    if operation == "refresh-unsent":
        return contract.refresh_unsent(ROOT, RUNTIME, shard)
    if operation == "bind-relay":
        return contract.transport.bind_relay(ROOT, spec, RUNTIME, ancestor)
    relay = contract.transport.relay_module(ROOT)
    target = RUNTIME / f"shard_{shard:02d}"
    with relay.writer(RUNTIME / f"control_shard_{shard:02d}"):
        if operation == "submit":
            return contract.transport.submit_shard(ROOT, spec, shard, target)
        if operation == "publish":
            return contract.transport.publish_shard(ROOT, spec, shard, target, True)
        return contract.transport.observe_shard(ROOT, spec, shard, target)


def stopped(shard):
    return any((p / "STOP").exists() for p in (ROOT, RUNTIME, RUNTIME / f"shard_{shard:02d}"))


def analysis(control, suffix):
    result = invoke([HERE / "analyze_formal.py", RUNTIME,
        RUNTIME.parent / "bottleneck_inputs_001/staging/AB_B_BOTTLENECK_INPUT.json"],
        timeout=240, interpreter=sys._base_executable)
    write(control / f"AUDIT_{suffix}.json", result)
    return result


def next_step(control, spec):
    for stage in spec["shards"]:
        shard = stage["id"]
        folder = RUNTIME / f"shard_{shard:02d}"
        if stopped(shard):
            return dict(status="STOP_REQUESTED", terminal=True)
        if (folder / "ARCHIVE_ACCEPTANCE.json").exists():
            continue
        if (folder / "drive_relay/TRANSFER_ATTEMPT.json").exists():
            result = action("observe", shard)
            return dict(status=result["status"], shard=shard, delay=60,
                        terminal=result["status"].endswith("NEEDS_SAME_OBJECT_RECONCILIATION"))
        if (folder / "SAVE_RESPONSE.json").exists():
            observed = invoke([HERE / "watch_formal.py", "once", folder], timeout=60)
            if (observed["contract_id"], observed["shard"], observed["ref"]) != (spec["contract_id"], shard, stage["cloud_ref"]):
                raise ValueError("remaining provider identity differs")
            if observed["provider_status"] == "COMPLETE":
                if stopped(shard):
                    return dict(status="STOP_REQUESTED", terminal=True)
                return dict(status=action("publish", shard)["status"], shard=shard, delay=60)
            if observed["provider_status"] in ("RUNNING", "QUEUED", "CANCEL_REQUESTED"):
                return dict(status=observed["provider_status"], shard=shard, observation=observed, delay=300)
            return dict(status="SAME_SAVE_RECONCILIATION_REQUIRED", shard=shard, terminal=True, observation=observed)
        if (folder / "SAVE_ATTEMPT.json").exists():
            return dict(status="SAME_SAVE_RECONCILIATION_REQUIRED", shard=shard, terminal=True)
        audited = analysis(control, f"BEFORE_{shard}")
        if any(row["status"] != "COMPLETE" for row in audited["shards"]):
            return dict(status="PRIOR_ENDPOINT_INCOMPLETE", shard=shard, terminal=True)
        if audited["timing"]["observed_stage_remaining_under_upper_seconds"] < stage["lease_seconds"]:
            return dict(status="STAGE_TIME_EXHAUSTED", shard=shard, terminal=True)
        account = quota()
        gpu = account["gpuQuota"]
        available = float(gpu["totalTimeAllowed"][:-1])-float(gpu["timeUsed"][:-1])-float(gpu["timeReserved"][:-1])
        if gpu.get("isPayToScaleEnabled") is True:
            return dict(status="FREE_GPU_REQUIRED", terminal=True)
        if available < stage["lease_seconds"]:
            return dict(status="WAITING_FOR_FREE_GPU_QUOTA", shard=shard, delay=1800,
                        available_seconds=available, required_seconds=stage["lease_seconds"],
                        refresh_utc=account.get("quotaRefreshTime"))
        if stopped(shard):
            return dict(status="STOP_REQUESTED", terminal=True)
        prepared = folder / "SHARD_PREPARED.json"
        if not prepared.exists():
            action("prepare", shard)
        elif datetime.now(timezone.utc) >= datetime.fromisoformat(read(prepared)["latest_compute_start_utc"]):
            action("refresh-unsent", shard)
        if stopped(shard):
            return dict(status="STOP_REQUESTED", terminal=True)
        return dict(status="SUBMITTED", shard=shard, save=action("submit", shard), delay=300)
    final = analysis(control, "FINAL")
    complete = (not final["missing_unaccepted_shards"] and
                final["cumulative_attempts"]["optimizer_updates"] == 6000 and
                sum(len(row["evaluations"]) for row in final["matrix_shards"]) == 120)
    return dict(status="FORMAL_AUDIT_COMPLETE" if complete else "FORMAL_AUDIT_INCOMPLETE",
                terminal=True, decision=final["analysis"]["decision"], audit=str(control / "AUDIT_FINAL.json"))


def watch(until, attempt):
    spec = frozen_spec()
    if attempt > 1:
        previous = RUNTIME / f"continuation_{attempt-1:03d}"
        if not read(previous / "REPORT.json").get("terminal") or process_exists(read(previous / "OWNER.json")["pid"]):
            raise RuntimeError("previous remaining controller must have closed")
    control = RUNTIME / f"continuation_{attempt:03d}"
    control.mkdir(exist_ok=True)
    with (control / "OWNER.json").open("x", encoding="utf8") as stream:
        json.dump(dict(pid=os.getpid(), contract_id=spec["contract_id"], started_utc=datetime.now(timezone.utc).isoformat()), stream)
    failures = 0
    while datetime.now(timezone.utc) < until:
        try:
            state = next_step(control, spec)
            failures = 0
        except Exception as error:
            failures += 1
            state = dict(status="OPERATION_NEEDS_RECONCILIATION" if failures >= 3 else "READ_OR_CALL_RETRY",
                         error_type=type(error).__name__, consecutive_errors=failures, terminal=failures >= 3, delay=120)
        state.update(contract_id=spec["contract_id"], at=datetime.now(timezone.utc).isoformat(), automatic_replay=False)
        write(control / "STATUS.json", state)
        if state.get("terminal"):
            write(control / "REPORT.json", state)
            return
        wake = min(until.timestamp(), time.time()+state.get("delay", 300))
        while time.time() < wake and not stopped(state.get("shard", 1)):
            time.sleep(min(30, max(0, wake-time.time())))
    write(control / "REPORT.json", dict(status="OBSERVATION_WINDOW_ENDED", terminal=True,
                                       contract_id=spec["contract_id"], automatic_replay=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "prepare", "refresh-unsent", "bind-relay", "submit", "publish", "observe", "watch"))
    parser.add_argument("--shard", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--ancestor")
    parser.add_argument("--until", type=datetime.fromisoformat)
    parser.add_argument("--attempt", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    configure()
    if args.operation == "freeze":
        result = freeze()
    elif args.operation == "watch":
        if args.until is None or args.until.tzinfo is None or not 0 < (args.until-datetime.now(timezone.utc)).total_seconds() <= 72*3600:
            parser.error("bounded future --until with UTC offset required")
        watch(args.until, args.attempt)
        raise SystemExit(0)
    else:
        result = action(args.operation, args.shard, args.ancestor)
    print(json.dumps(result, indent=2))
