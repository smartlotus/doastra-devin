"""Bounded descendant optimization diagnosis, preserving original parent doses."""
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
RUNTIME = ROOT / ".runtime/ab_b_local_20261110/dose_probe_001"
PREVIOUS = ROOT / ".runtime/ab_b_local_20261110/supervision_readout_001"


def configure():
    launcher.configure()
    base.transport.B02A = RUNTIME.relative_to(ROOT)


def wrapper_source():
    code = launcher.wrapper_source()
    old = "run_module('ab_b.supervision_cloud'"
    if code.count(old) != 1:
        raise ValueError("qualified readout wrapper dispatch changed")
    return code.replace(old, "run_module('ab_b.dose_cloud'").replace(
        "SUPERVISION_READOUT_INCOMPLETE", "DOSE_PROBE_INCOMPLETE")


def source_texts():
    return launcher.source_texts() | {
        "dose_training.py": (HERE / "dose_training.py").read_text(encoding="utf8"),
        "dose_cloud.py": (HERE / "dose_worker.py").read_text(encoding="utf8")}


def freeze():
    if RUNTIME.exists():
        raise RuntimeError("dose runtime exists; preserve and reconcile it")
    previous = base.read(PREVIOUS / "CONTRACT_FROZEN.json")
    audit_path = HERE.parent / "supervision_readout/READOUT_INDEPENDENT_001.json"
    accepted = base.read(audit_path)
    binding_path = HERE.parent / "supervision_readout/READOUT_PARENT_BINDING_001.json"
    binding = base.read(binding_path)
    if (accepted["status"] != "HISTORICAL_SUPERVISION_READOUT_INDEPENDENT_PASS"
            or accepted["contract_id"] != previous["contract_id"]
            or binding["status"] != "PARENT_BINDING_PASS"
            or binding["spec_proof"] != base.proof(PREVIOUS / "CONTRACT_FROZEN.json")
            or binding["prior_drive_audit_proof"] != base.proof(audit_path)):
        raise ValueError("accepted readout and exact parent binding required")
    spec = dict(previous)
    spec.pop("contract_id")
    parents = []
    for source in previous["readout_sources"]:
        selected = [e for e in source["endpoints"] if e["arm"] == "FTE256"]
        if selected:
            parents.append(dict(source, endpoints=selected))
    if len(parents) != 2 or sorted(e["id"] for p in parents for e in p["endpoints"]) != ["fte256-s1", "fte256-s2"]:
        raise ValueError("two original reference parents required")
    texts = source_texts()
    if {name: sha256(texts[name].encode()).hexdigest() for name in previous["sources_sha256"]} != previous["sources_sha256"]:
        raise ValueError("accepted feature/model/training/readonly helper source changed")
    qual = base.read(ROOT / ".runtime/ab_b_local_20261110/bottleneck_qualification_003/shard_01"
                     / "drive_relay/AB_B_B02A_RESULT.json")
    qualification_seconds = qual["qualification"]["elapsed_seconds"]
    projected_updates = qualification_seconds / 12 * 1000
    projection = accepted["elapsed_seconds"] + projected_updates + 80
    if projection > 600:
        raise ValueError("observed-rate dose projection does not fit600active seconds")
    limits = dict(previous["limits"], optimizer_updates=1000)
    spec.update(schema="ab-b-descendant-dose-probe-frozen-v1", purpose="Test unfinished same-data optimization of the two reference heads",
                independent_budget="Separate600active/660lease seconds; original1000-update parents and closed8h stage unchanged",
                compiled_utc=datetime.now(timezone.utc).isoformat(),
                cloud_ref="lotus30/doastra-ab-b-dose-probe-20261112-001", readout_sources=parents,
                kernel_sources=[p["kernel_source"] for p in parents], expected_endpoint_count=2,
                sources_sha256={name: sha256(text.encode()).hexdigest() for name, text in texts.items()},
                wrapper_sha256=sha256(wrapper_source().encode()).hexdigest(), limits=limits,
                shards=[dict(id=1, active_seconds=600, lease_seconds=660, archive_cap_bytes=16*1024**2, limits=limits)],
                parent_readout=dict(contract_id=previous["contract_id"],
                                    contract=base.proof(PREVIOUS / "CONTRACT_FROZEN.json"),
                                    audit=base.proof(audit_path), binding=base.proof(binding_path)),
                dose=dict(parent_updates=1000, additional_updates_per_seed=500, batch_size=16,
                          fixed_cumulative_readouts=[1000, 1250, 1500], additional_presentations_total=16000,
                          optimizer_state="Exact immutable parent AdamW/sampler/RNG state loaded into a new explicit descendant binding"),
                timing_projection=dict(parent_readout_actual_seconds=accepted["elapsed_seconds"],
                                       qualification12_updates_including_policy_work_seconds=qualification_seconds,
                                       projected1000_extra_updates_seconds=projected_updates,
                                       checkpoint_and_shutdown_allowance_seconds=80,
                                       projected_total_seconds=projection,
                                       limitation="Conservative observed-rate projection, not guaranteed runtime"),
                decision_rule=dict(primary_cumulative_updates=1500,
                                   each_seed_diagnostic_mae_ratio_max=0.95, each_seed_train_mae_ratio_max=1.0,
                                   positive="DOSE_FIT_DEVELOPMENT_SIGNAL_ONLY",
                                   otherwise="STOP_THIS_SAME_DATA_DOSE_RECIPE",
                                   unknown="INCOMPLETE_OR_INELIGIBLE",
                                   selection="1250 is descriptive; never choose a best checkpoint or replace an endpoint"),
                selection="Only FTE256-s1/s2, original parents1000 plus500fixednewupdates; all945/223windows",
                stop_conditions=["Any immutable parent/source/feature/prediction mismatch", "STOP or absolute deadline",
                                 "Preserve incomplete endpoint and committed child dose; no automatic replay"])
    body = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    if len(body) >= 48*1024:
        raise ValueError("dose spec exceeds existing bounded relay")
    spec["contract_id"] = sha256(body).hexdigest()
    RUNTIME.mkdir()
    base.write(RUNTIME / "CONTRACT_FROZEN.json", spec)
    return dict(status="DESCENDANT_DOSE_FROZEN", contract_id=spec["contract_id"],
                compact_spec_bytes=len(body), projected_active_seconds=projection)


def operation(name):
    configure()
    if name == "freeze":
        return freeze()
    spec = base.read(RUNTIME / "CONTRACT_FROZEN.json")
    body = json.dumps({key:value for key,value in spec.items() if key != "contract_id"},
                      sort_keys=True, separators=(",", ":")).encode()
    if sha256(body).hexdigest() != spec["contract_id"]:
        raise ValueError("dose frozen contract digest differs")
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
