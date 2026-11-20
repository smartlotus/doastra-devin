"""Independently audit the Colab opened-case render thread comparison."""
from collections import Counter
from hashlib import sha256
import json

import audit_causal
import audit_native_prefix as archive_reader
import operate_native_prefix as operator
from audit_formal import verify_inputs
from qualify_native import PROFILE_COMPLETE


def verify_profile(raw, packet, terminal):
    summary = json.loads(raw["RESULT.json"])
    assert summary["status"] == terminal["status"] == PROFILE_COMPLETE
    assert summary["counts"] == terminal["counts"] == packet["total_limits"]
    assert summary["cases"] == terminal["cases"]
    detail = {}
    all_counts = Counter()
    prior = None
    for (label, threads), timing in zip(packet["thread_variants"], summary["cases"], strict=True):
        assert (timing["configuration"], timing["threads"]) == (label, threads)
        prefix = f"output/{label}__"
        members = {"output/" + name.removeprefix(prefix): content for name, content in raw.items()
                   if name.startswith(prefix)}
        members["RESULT.json"] = members.pop("output/RESULT.json")
        wrapper = json.loads(members["RESULT.json"])
        assert wrapper["isolated_subprocess_seconds"] == timing["seconds"]
        assert wrapper["counts"] == timing["counts"]
        run = audit_causal.verify(members, packet, dict(counts=wrapper["counts"], cases=wrapper["cases"]))
        pins = [[pair["full_sha256"] for pair in case["prefix_comparisons"]] for case in run["cases"]]
        if prior is None:
            prior = pins
        assert pins == prior
        all_counts.update(run["counts"])
        detail[label] = {k: run[k] for k in ("maximum_difference_m", "setup_including_native_seconds",
                      "replay_seconds_per_control", "query_seconds", "projected_root_seconds", "fit_under_projection")}
    assert all_counts == packet["total_limits"]
    chosen = min(detail, key=lambda label: detail[label]["projected_root_seconds"])
    host = json.loads(raw["output/HOST_CPU.json"])
    assert host["logical_cpu_count"] >= host["available_cpu_count"] > 0
    return dict(status="COLAB_RENDER_PROFILE_INDEPENDENTLY_AUDITED", host=host, profiles=detail,
                best_observed_configuration=chosen, min_projected_root_seconds=detail[chosen]["projected_root_seconds"],
                meets_original_projection_gate=detail[chosen]["fit_under_projection"],
                counts=dict(all_counts), native_replays_used_opened_inputs_only=True, optimizer_updates=0,
                prospective_outcomes_opened=0)


def main():
    operator.select_profile()
    scope = operator.read(operator.SCOPE)
    conf = scope["worker_config"]
    accepted = operator.read(operator.RUN / "ARCHIVE_ACCEPTANCE.json")
    release = operator.read(operator.RUN / "CONTROLLER_FINAL.json")["release"]
    binding = operator.read(operator.RUN / "BINDING.json")
    assert release["status"] == "RELEASE_CONFIRMED"
    assert (release["endpoint"], release["notebook_uuid"]) == (binding["endpoint"], binding["notebook_uuid"])
    packet_body = operator.PACKET.read_bytes()
    assert sha256(packet_body).hexdigest() == conf["packet_sha256"]
    packet = json.loads(packet_body)
    assert conf["operation_caps"] == scope["limits"] == packet["total_limits"]
    archive = accepted["archive"]
    assert archive["file_id"] == conf["storage"]["id"] and accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
    drive = operator.relay.drive_session(operator.ROOT)
    raw = archive_reader.members(drive, archive, conf["output_cap_bytes"])
    terminal = json.loads(raw["TERMINAL.json"])
    assert terminal == accepted["terminal"] and terminal["contract_id"] == conf["contract_id"]
    if terminal["status"] == PROFILE_COMPLETE:
        verify_inputs(raw, conf)
        result = verify_profile(raw, packet, terminal)
    else:
        result = dict(status="COLAB_RENDER_PROFILE_INCOMPLETE_ARCHIVE_AUDITED",
                      partial_members=sorted(raw),
                      completed_variants=[name.removeprefix("output/").removesuffix("__RESULT.json") for name in sorted(raw)
                                          if name.startswith("output/") and name.endswith("__RESULT.json")])
    result.update(archive=archive, release=release, terminal=terminal)
    operator.record(operator.RUN / "INDEPENDENT_AUDIT.json", result)
    print(json.dumps({key: result.get(key) for key in ("status", "host", "archive", "best_observed_configuration",
                                                      "min_projected_root_seconds", "meets_original_projection_gate")}))


if __name__ == "__main__":
    main()
