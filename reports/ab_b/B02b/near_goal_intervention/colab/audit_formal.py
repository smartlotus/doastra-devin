"""Recompute the three reflected outcomes from the private Colab archive."""
from datetime import datetime, timezone
from hashlib import sha256
import json

import audit_native_prefix as archive_reader
import operate_native_prefix as operator
from qualify_native import FORMAL_COMPLETE, FORMAL_PACKET


def verify_inputs(raw, config):
    inputs = json.loads(raw["INPUT_WITNESS.json"])
    groups = config["datasets"]
    archives = config["archives"]
    assert len(inputs) == len(groups) + len(archives)
    for group, actual in zip(groups, inputs[:len(groups)], strict=True):
        assert (actual["label"], actual["version"], actual["unpacked_members"]) == (
            group["label"], group["ref"], group["member_count"])
        assert 0 < actual["zip"]["bytes"] <= group["zip_cap"]
        assert len(bytes.fromhex(actual["zip"]["sha256"])) == 32
    for archive, actual in zip(archives, inputs[len(groups):], strict=True):
        assert actual == {key: archive[key] for key in ("role", "bytes", "sha256")}


def verify_complete(raw, packet, terminal, baseline):
    from audit import trace_summary
    from audit_opposite import prefix_parity
    from readout import band_runs, control_summary

    spec = packet["runtime"]
    detail = json.loads(raw["output/SHARD_RESULT.json"])
    ledger = json.loads(raw["output/LEDGER.json"])
    wrapper = json.loads(raw["RESULT.json"])
    counts = ledger["counts"]
    assert counts == detail["counts"] == terminal["counts"] == wrapper["counts"]
    assert detail == wrapper["native_result"] and terminal["cases"] == wrapper["cases"]
    assert detail["contract_id"] == ledger["contract_id"] == spec["contract_id"]
    assert ledger["pending"] is detail["pending"] is detail["failure"] is None
    assert detail["status"] == "COMPLETE"
    assert set(counts) == set(spec["limits"])
    assert all(type(n) is int and 0 <= n <= spec["limits"][key] for key, n in counts.items())
    assert counts["resets"] == counts["teacher_queries"] == counts["teacher_nfe"] == counts["optimizer_updates"] == 0
    assert baseline["status"] == "SIBLING_BLOCK_ALL_THREE_PAIRS_VERIFIED"
    summaries = []
    for case, trial, cloud, comparator in zip(spec["cases"], detail["trials"], terminal["cases"], baseline["cases"], strict=True):
        identity = case["id"]
        cut = case["cut_control"]
        tag = identity + "_OPPOSITE_DELTA"
        assert identity == trial["case"] == cloud["case"] == comparator["case"]
        assert cut == comparator["cut_control"]
        assert trial["id"] == tag and trial["arm"] == "OPPOSITE_DELTA"
        assert json.loads(raw[f"output/{tag}_RESULT.json"]) == trial
        assert not raw[f"output/{tag}_ORIGINAL_COMPARISONS.jsonl"]
        data = raw[f"output/{tag}_TRACE.jsonl"]
        assert cloud["trace"] == dict(bytes=len(data), sha256=sha256(data).hexdigest())
        comparison_case = dict(case, queries=[case["queries"][0], {"block_sha256": case["opposite_delta_sha256"]}])
        result, rows = trace_summary(data, comparison_case, "OPPOSITE_DELTA", trial, spec["action_bounds_m"])
        assert all(rows[0][key] == value for key, value in packet["original_cuts"][identity].items())
        executed = [row for row in rows if row["kind"] == "control"]
        prefix = prefix_parity(packet["cpu_prefixes"][identity], executed)
        assert prefix["passed"] and prefix["compared_controls"] == cloud["exact_controls"] == 6
        assert result["controls"] == cloud["controls"]
        assert result["status"] == cloud["outcome"] and result["status"] in ("SUCCESS", "TIMEOUT")
        assert result["absolute_terminal_control"] == cloud["absolute_terminal_control"]
        assert result["status"] != "TIMEOUT" or result["absolute_terminal_control"] == 1000
        assert all(next_row["kind"] == "terminal" or not (row.get("success") or row.get("truncated"))
                   for row, next_row in zip(rows, rows[1:]))
        original, sibling = comparator["rows"]
        assert (original["arm"], original["status"], original["absolute_terminal_control"]) == ("ORIGINAL", "TIMEOUT", 1000)
        assert (sibling["arm"], sibling["status"]) == ("SIBLING_BLOCK", "SUCCESS")
        summaries.append(dict(result, case=identity, cut_control=cut, handback=control_summary(executed[5]),
                              original=original, sibling=sibling, cpu_prefix=prefix,
                              position_runs=band_runs(executed, lambda row: row["dxy_m"] <= .015),
                              yaw_runs=band_runs(executed, lambda row: abs(row["yaw_deg"]) <= 5.)))
    successes = sum(row["status"] == "SUCCESS" for row in summaries)
    assert len(summaries) == counts["restores"] == 3
    assert sum(row["controls"] for row in summaries) == counts["controls"]
    assert counts["physics_steps"] == 50 * counts["controls"]
    assert counts["native_policy_queries"] == sum(row["queries"] for row in summaries) + len(summaries)
    assert counts["fte_queries"] == counts["native_policy_queries"] + 3 * len(summaries)
    assert successes == detail["opposite_successes"] == terminal["opposite_successes"] == wrapper["opposite_successes"]
    return dict(status="ALL_THREE_REFLECTED_CASES_AUDITED", opposite_successes=successes,
                original_successes=0, sibling_successes=3, planned_cases=3, opened_development_only=True,
                cases=summaries, counts=counts)


def main():
    operator.select_formal()
    scope = operator.read(operator.SCOPE)
    config = scope["worker_config"]
    accepted = operator.read(operator.RUN / "ARCHIVE_ACCEPTANCE.json")
    binding = operator.read(operator.RUN / "BINDING.json")
    release = operator.read(operator.RUN / "CONTROLLER_FINAL.json")["release"]
    assert release["status"] == "RELEASE_CONFIRMED"
    for key in ("endpoint", "notebook_uuid"):
        assert release[key] == binding[key]
    archive = accepted["archive"]
    assert archive["file_id"] == config["storage"]["id"] and accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
    body = operator.PACKET.read_bytes()
    assert sha256(body).hexdigest() == config["packet_sha256"]
    packet = json.loads(body)
    assert packet["status"] == FORMAL_PACKET
    drive = operator.relay.drive_session(operator.ROOT)
    raw = archive_reader.members(drive, archive, config["output_cap_bytes"])
    terminal = json.loads(raw["TERMINAL.json"])
    assert terminal == accepted["terminal"] and terminal["contract_id"] == config["contract_id"]
    assert terminal["optimizer_updates"] == terminal["teacher_queries"] == 0
    if terminal["status"] == FORMAL_COMPLETE:
        verify_inputs(raw, config)
        baseline_path = operator.HERE.parent / "AUDIT_001.json"
        baseline_bytes = baseline_path.read_bytes()
        assert operator.relay.proof(baseline_bytes) == packet["runtime"]["parent_intervention"]
        baseline = json.loads(baseline_bytes)
        result = verify_complete(raw, packet, terminal, baseline)
    else:
        result = dict(status="REFLECTED_COMPARISON_UNAVAILABLE", planned_cases=3,
                      opposite_successes=None, partial_members=sorted(raw))
    result.update(contract_id=config["contract_id"], archive=archive, terminal=terminal, release=release,
                  observed_utc=datetime.now(timezone.utc).isoformat())
    operator.record(operator.RUN / "INDEPENDENT_AUDIT.json", result)
    print(json.dumps({key: result[key] for key in ("status", "archive", "planned_cases", "opposite_successes")}))


if __name__ == "__main__":
    main()
