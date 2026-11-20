"""Read the private root archive and regenerate trace-level feasibility evidence."""
import argparse
from hashlib import sha256
import json
import math
import sys

import audit_native_prefix as archive_reader
import operate_native_prefix as operator
from audit_formal import verify_inputs


def verified_rows(raw, packet, acceptance, context):
    sys.path.insert(0, str(operator.HERE.parent/"prospective"))
    from audit_pilot_matrix import root_dossier

    spec = packet["runtime"]
    value = dict(status="CONDITIONAL_ROOT_NO_AUDITED_EPISODES", rows=[], counts=None)
    if "output/PILOT_ROOT_RESULT.json" not in raw:
        return value
    dossier = json.loads(raw["output/PILOT_ROOT_RESULT.json"])
    ledger = json.loads(raw["output/LEDGER.json"])
    loaded = json.loads(raw["output/PILOT_LOAD_EVIDENCE.json"])
    assert ledger["contract_id"] == spec["contract_id"]
    assert 0 < loaded["elapsed_seconds"] <= context["active_seconds"]
    assert loaded["setup_inference_calls"] == 0 and loaded["render_threads"] == context["render_threads"]
    assert loaded["available_cpus"] >= context["observed_cpu_count"]
    assert loaded["checkpoints"] == [
        dict(seed=endpoint["seed"], checkpoint=endpoint["checkpoint"], inference_calls=0)
        for endpoint in (spec["endpoints"][index] for index in spec["shards"][0]["endpoint_indexes"])]
    assert ledger["counts"] == dossier["counts"] and ledger["pending"] == dossier["pending"]
    traces = {name.removeprefix("output/"): payload for name, payload in raw.items()
              if name.startswith("output/") and name.endswith("_TRACE.jsonl")}
    audited = root_dossier(dossier, traces, spec["root"], spec["contract_id"], spec["limits"], spec["action_bounds_m"])
    if dossier["status"] == "COMPLETE":
        assert acceptance["status"] == "COLAB_CONDITIONAL_ROOT_COMPLETE"
        assert acceptance["counts"] == dossier["counts"]
        status = "CONDITIONAL_ROOT_INDEPENDENTLY_AUDITED"
    else:
        status = "CONDITIONAL_ROOT_PARTIAL_AUDITED"
    return dict(status=status, rows=audited, missing=dossier["missing"], counts=ledger["counts"],
                pending=ledger["pending"], full_run_completeness=dossier["status"])


def run(root_index):
    from prepare_conditional_pilot import root_result_path

    chosen = root_result_path(root_index)
    operator.select_pilot(root_index, chosen.name.endswith("_transport_02"))
    assert operator.RUN == chosen
    selection = operator.read(operator.SCOPE)
    config = selection["worker_config"]
    binder = operator.read(operator.RUN/"BINDING.json")
    initial = operator.read(operator.RUN/"INTENT.json")
    release = operator.read(operator.RUN/"CONTROLLER_FINAL.json")["release"]
    assert release["status"] == "RELEASE_CONFIRMED"
    assert (binder["endpoint"], binder["notebook_uuid"]) == (release["endpoint"], release["notebook_uuid"])
    accepted = operator.read(operator.RUN/"ARCHIVE_ACCEPTANCE.json")
    archive = accepted["archive"]
    assert archive["file_id"] == config["storage"]["id"] and accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
    body = operator.PACKET.read_bytes()
    assert sha256(body).hexdigest() == config["packet_sha256"]
    packet = json.loads(body)
    assert packet["root_index"] == root_index and packet["runtime"]["contract_id"] == config["contract_id"]
    drive = operator.relay.drive_session(operator.ROOT)
    raw = archive_reader.members(drive, archive, config["output_cap_bytes"])
    terminal = json.loads(raw["TERMINAL.json"])
    assert terminal == accepted["terminal"] and terminal["contract_id"] == config["contract_id"]
    if "INPUT_WITNESS.json" in raw:
        verify_inputs(raw, config)
    time_plan = selection["timing"]
    result = verified_rows(raw, packet, terminal, time_plan)
    elapsed_lease = release["absence_observed_epoch"] - initial["requested_epoch"]
    predecessor_cost = selection.get("predecessor_transport_seconds", 0)
    lease = elapsed_lease + predecessor_cost
    active = terminal["elapsed_seconds"]
    assert math.isfinite(active) and 0 < active <= elapsed_lease
    assert sum(row["seconds"] for row in result["rows"]) <= active
    result.update(root=packet["runtime"]["root"], status_at_provider=terminal["status"], archive=archive, release=release,
                  paid_lease_seconds=lease, active_worker_seconds=active,
                  predecessor_transport_seconds=predecessor_cost,
                  time_caps_pass=lease <= time_plan["lease_seconds"] and active <= time_plan["active_seconds"],
                  unknown_original_g03_g04=50)
    operator.record(operator.RUN/"INDEPENDENT_AUDIT.json", result)
    print(json.dumps({key: result[key] for key in ("status", "paid_lease_seconds", "active_worker_seconds", "time_caps_pass")}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_index", type=int, choices=range(1, 9))
    run(parser.parse_args().root_index)
