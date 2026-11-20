"""One fixed lower-rate child control, using immutable accepted dose controls."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "supervision_readout"))
import contract_entry as launcher

ROOT, TASK, base = launcher.ROOT, launcher.TASK, launcher.base
RUNTIME = ROOT / ".runtime/ab_b_local_20261110/learning_rate_probe_001"
CONTROL = ROOT / ".runtime/ab_b_local_20261110/dose_probe_001"
CONTROL_AUDIT = HERE.parent / "dose_probe/DOSE_INDEPENDENT_001.json"
CONTROL_ID = "d362a393daa38a04bb5d1bba0a1e491215512a856c6de2e34e93f02c5886b791"


def configure():
    launcher.configure()
    base.transport.B02A = RUNTIME.relative_to(ROOT)


def wrapper_source():
    code = launcher.wrapper_source()
    old = "run_module('ab_b.supervision_cloud'"
    if code.count(old) != 1:
        raise ValueError("accepted wrapper dispatch changed")
    return code.replace(old, "run_module('ab_b.lr_cloud'").replace(
        "SUPERVISION_READOUT_INCOMPLETE", "LEARNING_RATE_PROBE_INCOMPLETE")


def source_texts():
    return launcher.source_texts() | {
        "lr_training.py": (HERE / "lr_training.py").read_text(encoding="utf8"),
        "lr_cloud.py": (HERE / "lr_worker.py").read_text(encoding="utf8")}


def control_binding():
    spec_path = CONTROL / "CONTRACT_FROZEN.json"
    acceptance_path = CONTROL / "shard_01/ARCHIVE_ACCEPTANCE.json"
    compact_path = CONTROL / "shard_01/drive_relay/AB_B_B02A_RESULT.json"
    previous, accepted, compact, audited = (base.read(p) for p in
                                           (spec_path, acceptance_path, compact_path, CONTROL_AUDIT))
    if (any(doc["contract_id"] != CONTROL_ID for doc in (previous, accepted, compact, audited))
            or audited["status"] != "DESCENDANT_DOSE_INDEPENDENT_PASS"
            or audited["contract_proof"] != base.proof(spec_path)
            or accepted["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or not (accepted["compact_result"] == audited["compact_proof"] == base.proof(compact_path))):
        raise ValueError("accepted constant-rate control identity differs")
    if (compact["status"] != "COMPLETE" or compact["counts"]["optimizer_updates"] != 1000
            or compact["committed_optimizer_updates"] != 1000
            or any(audited["archive"][key] != accepted["uploaded"][key] for key in ("bytes", "sha256"))):
        raise ValueError("constant-rate archive or complete dose differs")
    planned = {e["id"]: (source, e) for source in previous["readout_sources"] for e in source["endpoints"]}
    endpoints = []
    if len(audited["endpoint_doses"]) != 2 or len(planned) != 2:
        raise ValueError("two constant-rate endpoint controls required")
    raw_rows = {row["id"]: row for row in compact["endpoint_doses"]}
    if len(raw_rows) != 2 or set(raw_rows) != set(planned):
        raise ValueError("constant-rate compact endpoint roster differs")
    for row in audited["endpoint_doses"]:
        source, original = planned[row["id"]]
        raw = raw_rows[row["id"]]
        parent = dict(path=original["training"]["checkpoint_path"], **original["checkpoint"],
                      schema="ab-b-bottleneck-training-v1", source_contract_id=source["source_contract_id"])
        if (row["status"] != "COMPLETE" or row["arm"] != "FTE256" or row["seed"] != original["seed"]
                or row["parent_checkpoint"] != parent
                or [point["cumulative_updates"] for point in row["dose_points"]] != [1000, 1250, 1500]):
            raise ValueError("matched constant-rate parent or fixed endpoint differs")
        final = row["dose_points"][-1]
        child = row["child_checkpoints"][-1]["checkpoint"]
        if (child["child_step"] != 500 or child["cumulative_step"] != 1500
                or child != raw["dose_points"][-1]["checkpoint"]
                or any(raw[key] != row[key] for key in ("id", "arm", "seed", "status"))
                or [point["cumulative_updates"] for point in raw["dose_points"]] != [1000, 1250, 1500]
                or any(point["fit"] != other["fit"] for point, other in zip(row["dose_points"], raw["dose_points"]))):
            raise ValueError("matched constant control is not the fixed1500 endpoint")
        endpoints.append(dict(id=row["id"], arm=row["arm"], seed=row["seed"],
                              parent_checkpoint=parent, final_fit=final["fit"], checkpoint=child))
    binding = dict(contract_id=CONTROL_ID, contract=base.proof(spec_path), audit=base.proof(CONTROL_AUDIT),
                   acceptance=base.proof(acceptance_path), compact=base.proof(compact_path),
                   endpoints=endpoints, selection="Accepted fixed1500 endpoint, never a best intermediate")
    return previous, audited, binding


def freeze():
    if RUNTIME.exists():
        raise RuntimeError("learning-rate runtime exists; preserve and reconcile it")
    previous, audited, controls = control_binding()
    common = launcher.source_texts()
    if any(sha256(common[name].encode()).hexdigest() != previous["sources_sha256"][name] for name in common):
        raise ValueError("accepted production/readonly sources changed")
    projection = audited["elapsed_seconds"] * 1.5 + 30
    if projection > 400:
        raise ValueError("observed-rate learning-rate control exceeds400active projection")
    spec = dict(previous)
    spec.pop("contract_id")
    spec.update(schema="ab-b-learning-rate-probe-frozen-v1", execution_enabled=True,
                purpose="One smaller-update-size control at matched500extra updates and original parent state",
                independent_budget="Separate400active/460lease seconds; closedconstant-rate/B02b budgets unchanged",
                compiled_utc=datetime.now(timezone.utc).isoformat(),
                cloud_ref="lotus30/doastra-ab-b-lr-probe-20261112-001",
                continuation_learning_rate=3e-5, matched_constant_control=controls,
                shards=[dict(id=1, active_seconds=400, lease_seconds=460,
                             archive_cap_bytes=16*1024**2, limits=dict(previous["limits"]))],
                sources_sha256={name: sha256(body.encode()).hexdigest() for name, body in source_texts().items()},
                wrapper_sha256=sha256(wrapper_source().encode()).hexdigest(),
                dose=dict(previous["dose"], parent_learning_rate=3e-4, child_learning_rate=3e-5),
                timing_projection=dict(matched_dose_actual_seconds=audited["elapsed_seconds"], multiplier=1.5,
                                       packaging_allowance_seconds=30, projected_total_seconds=projection,
                                       limitation="Observed comparable workload projection, not a runtime guarantee"),
                decision_rule=dict(primary_cumulative_updates=1500, each_seed_validation_control_ratio_max=.95,
                                   each_seed_validation_parent_ratio_max=1., each_seed_train_parent_ratio_max=1.,
                                   positive="LOWER_RATE_FIT_DEVELOPMENT_SIGNAL_ONLY",
                                   otherwise="STOP_SAME_DATA_OPTIMIZER_CALIBRATION",
                                   unknown="INCOMPLETE_OR_INELIGIBLE",
                                   selection="1250 descriptive only; one smaller rate; no best checkpoint or rate search"),
                stop_conditions=["Any parent/control/source/feature/prediction mismatch", "STOP or absolute deadline",
                                 "One rate only. Preserve incomplete/negative outcomes and never automatically replay"],
                selection="Two exact original1000 parents, matched500newupdates, sole childlr3e-5 intervention")
    body = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    if len(body) >= 48*1024:
        raise ValueError("learning-rate contract exceeds existing private relay bound")
    spec["contract_id"] = sha256(body).hexdigest()
    RUNTIME.mkdir()
    base.write(RUNTIME / "CONTRACT_FROZEN.json", spec)
    return dict(status="LEARNING_RATE_CONTROL_FROZEN", contract_id=spec["contract_id"],
                compact_spec_bytes=len(body), projected_active_seconds=projection)


def operation(name):
    configure()
    if name == "freeze":
        return freeze()
    spec = base.read(RUNTIME / "CONTRACT_FROZEN.json")
    body = json.dumps({key:value for key,value in spec.items() if key != "contract_id"},
                      sort_keys=True, separators=(",", ":")).encode()
    if sha256(body).hexdigest() != spec["contract_id"]:
        raise ValueError("learning-rate frozen contract digest differs")
    if name == "prepare":
        return launcher.prepare(spec, folder=RUNTIME, module_texts=source_texts(), wrapper_text=wrapper_source())
    if name == "bind-relay":
        return base.transport.bind_relay(ROOT, spec, RUNTIME, "e74fae5602e6261253e4d8cd6471a60b20ebe5e9")
    relay = base.transport.relay_module(ROOT)
    with relay.writer(RUNTIME / "control_shard_01"):
        if name == "submit":
            return launcher.submit(spec, folder=RUNTIME)
        if name == "publish":
            return base.transport.publish_shard(ROOT, spec, 1, RUNTIME / "shard_01", True)
        return base.transport.observe_shard(ROOT, spec, 1, RUNTIME / "shard_01")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "prepare", "bind-relay", "submit", "publish", "observe"))
    print(json.dumps(operation(parser.parse_args().operation), indent=2))
