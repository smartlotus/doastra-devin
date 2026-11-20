"""Bind three serial timing replicas of the opened Colab causal workload."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import sys
import time

import operate_native_prefix as operator


RUN_ID = "near_goal_colab_render_profile_001"
ACTIVE_SECONDS = 1240
LEASE_SECONDS = 2400
CLOSEOUT_SECONDS = 240
THREAD_VARIANTS = (("default", None), ("two", 2), ("four", 4))


def build():
    source = operator.RUNTIME / "near_goal_colab_causal_prefix_001"
    active = operator.read(source / "COLAB_CONTRACT_001.json")
    prior = (source / "CAUSAL_PACKET_001.json").read_bytes()
    assert sha256(prior).hexdigest() == active["worker_config"]["packet_sha256"]
    audit = operator.read(source / "INDEPENDENT_AUDIT.json")
    assert audit["status"] == "CAUSAL_PREFIX_INDEPENDENTLY_VERIFIED"
    assert audit["release"]["status"] == "RELEASE_CONFIRMED"
    assert operator.read(source / "GUARD_CLOSEOUT.json")["release"]["status"] == "RELEASE_CONFIRMED"
    packet = json.loads(prior)
    runtime = packet["runtime"]
    assert runtime["contract_id"] == active["worker_config"]["contract_id"]
    assert [case["id"] for case in runtime["cases"]] == ["mr-r06", "mr-r07", "mr-r08"]
    assert runtime["limits"]["controls"] == 414 and runtime["limits"]["optimizer_updates"] == 0
    runtime["cloud_ref"] = f"colab:{RUN_ID}"
    runtime["shards"][0].update(cloud_ref=runtime["cloud_ref"], active_seconds=ACTIVE_SECONDS,
                                lease_seconds=LEASE_SECONDS)
    runtime.pop("contract_id")
    packet["status"] = "COLAB_RENDER_PROFILE_PACKET"
    packet["thread_variants"] = THREAD_VARIANTS
    packet["total_limits"] = {key: value*len(THREAD_VARIANTS) for key, value in runtime["limits"].items()}
    packet["prior_causal_audit"] = operator.relay.proof((source / "INDEPENDENT_AUDIT.json").read_bytes())
    runtime["contract_id"] = sha256(json.dumps(packet, sort_keys=True, separators=(",", ":"),
                                               allow_nan=False).encode()).hexdigest()
    return packet


def start():
    from scripts.colab_maintenance_20261021.runtime.windows_guard_v1 import launch

    operator.select_profile()
    if operator.RUN.exists() or any((path / "STOP").exists() for path in (operator.ROOT, operator.RUNTIME)):
        raise RuntimeError("Prior attempt or STOP requires reconciliation")
    prior = operator.RUNTIME / "near_goal_colab_causal_prefix_001"
    scope = operator.read(prior / "COLAB_CONTRACT_001.json")
    job = build()
    worker = scope["worker_config"]
    drive = operator.relay.drive_session(operator.ROOT)
    operator.relay.probe_folder(drive, worker["storage"]["folder_id"], "doastra-ab-b-20261110")
    with drive.request("GET", f"{operator.relay.DRIVE}/generateIds", params=dict(count=1, space="drive", type="files")) as response:
        archive_id, = response.json()["ids"]
    operator.RUN.mkdir()
    operator.record(operator.PACKET, job)
    worker = dict(worker, contract_id=job["runtime"]["contract_id"], native_active_seconds=ACTIVE_SECONDS,
                  operation_caps=job["total_limits"],
                  packet_sha256=sha256(operator.PACKET.read_bytes()).hexdigest(),
                  storage=dict(worker["storage"], id=archive_id, name="AB_B_OPENED_RENDER_PROFILE_001.tar"))
    sources = {key: value for key, value in scope["sources"].items() if not key.endswith("CAUSAL_PACKET_001.json")}
    files = [operator.HERE / name for name in ("build_render_profile.py", "operate_native_prefix.py",
                                                "qualify_native.py", "native_prefix_entry.py")]
    files += [prior / "INDEPENDENT_AUDIT.json", prior / "GUARD_CLOSEOUT.json", operator.PACKET]
    for file in files:
        sources[file.relative_to(operator.ROOT).as_posix()] = operator.relay.proof(file.read_bytes())
    binding = dict(status="COLAB_RENDER_PROFILE_FROZEN", run_id=RUN_ID,
                   alias="doastra-ab-b-colab-render-profile-20261120-001", owner_thread=scope["owner_thread"],
                   authorization=scope["authorization"], frozen_utc=datetime.now(timezone.utc).isoformat(),
                   latest_start_epoch=time.time()+900, lease_seconds=LEASE_SECONDS,
                   closeout_seconds=CLOSEOUT_SECONDS, maximum_account_rate_cu_hour=4, cu_reserve=3,
                   ticket_sha256=scope["ticket_sha256"], worker_config=worker,
                   shared_transaction=scope["shared_transaction"], maximum_assignments=1,
                   automatic_replay=False, limits=job["total_limits"], sources=sources)
    operator.record(operator.SCOPE, binding)
    operator.verify_scope()
    argv = [sys.executable, "-B", str(operator.HERE / "operate_native_prefix.py"), "--render-profile"]
    guard = operator.RUN / "LAUNCH_SPEC.json"
    operator.record(guard, dict(run=str(operator.RUN), controller_command=argv,
                       closeout_command=argv+["--closeout"], cwd=str(operator.ROOT),
                       stop_path=str(operator.RUNTIME/"STOP"), stop_grace_seconds=15, closeout_timeout_seconds=150))
    identity = launch(guard)
    print(json.dumps(dict(status="PROFILE_GUARD_STARTED", owner=identity, contract_id=worker["contract_id"],
                          caps=binding["limits"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", action="store_true")
    if parser.parse_args().start:
        start()
    else:
        packet = build()
        print(json.dumps(dict(contract_id=packet["runtime"]["contract_id"], caps=packet["total_limits"])))
