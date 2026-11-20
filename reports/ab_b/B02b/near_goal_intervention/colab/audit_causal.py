"""Independently verify causal inference and timing evidence from the existing Colab run."""
from hashlib import sha256
import json
import math
import struct

import audit_native_prefix as archive_reader
from audit_formal import verify_inputs
import operate_native_prefix as operator
from qualify_native import CAUSAL_COMPLETE


def proposal_digest(block):
    assert len(block) == 6 and all(len(lane) == 2 for lane in block)
    assert all(math.isfinite(axis) for lane in block for axis in lane)
    return sha256(b"".join(struct.pack("<ff", *lane) for lane in block)).hexdigest()


def verify(raw, packet, terminal):
    spec = packet["runtime"]
    wrapper = json.loads(raw["RESULT.json"])
    detail = json.loads(raw["output/SHARD_RESULT.json"])
    ledger = json.loads(raw["output/LEDGER.json"])
    assert detail == wrapper["native_result"] and detail["status"] == CAUSAL_COMPLETE
    assert detail["contract_id"] == ledger["contract_id"] == spec["contract_id"]
    assert detail["failure"] is detail["pending"] is ledger["pending"] is None
    assert detail["counts"] == ledger["counts"] == terminal["counts"] == spec["limits"]
    assert detail["cases"] == wrapper["cases"] == terminal["cases"]
    model_indexes = spec["shards"][0]["endpoint_indexes"]
    for index, head in zip(model_indexes, detail["head_witnesses"], strict=True):
        endpoint = spec["endpoints"][index]
        assert endpoint["arm"] == "RECOVERY" and head["checkpoint"] == endpoint["checkpoint"]
        assert head["max_abs_action_error_m"] <= spec["cross_backend_max_abs_m"]
        assert head["seconds"] > 0
    query_seconds = []
    replay_rates = []
    maximum_difference = 0.0
    for case, item in zip(spec["cases"], detail["cases"], strict=True):
        identifier = case["id"]
        assert item["case"] == identifier and item["cut"] == case["cut_control"]
        fixed = spec["original_cuts"][identifier]
        assert item["state"] == fixed
        replay = raw[f"output/{identifier}_REPLAY.jsonl"]
        assert item["cut_replay"] == dict(bytes=len(replay), sha256=sha256(replay).hexdigest())
        replay_rows = [json.loads(row) for row in replay.splitlines()]
        assert [row["step"] for row in replay_rows] == list(range(item["cut"]+1))
        for row in replay_rows:
            observed, expected = row["observed"], row["expected"]
            assert observed.keys() <= expected.keys()
            for field in observed:
                if field in ("dxy_m", "yaw_deg"):
                    assert abs(observed[field]-expected[field]) <= (1e-12 if field == "dxy_m" else 1e-10)
                else:
                    assert observed[field] == expected[field]
        assert replay_rows[0]["observed"]["physical_root_sha256"] == case["physical_root_sha256"]
        assert replay_rows[-1]["observed"]["observation_sha256"] == fixed["history_sha256"]
        assert replay_rows[-1]["observed"]["integration_sha256"] == fixed["integration_sha256"]
        assert {pair["role"] for pair in item["prefix_comparisons"]} == {"original", "sibling"}
        for index, pair in zip(model_indexes, item["prefix_comparisons"], strict=True):
            role = "original" if index == case["failing_endpoint"] else "sibling"
            assert pair["role"] == role and pair["checkpoint"] == spec["endpoints"][index]["checkpoint"]
            expected_sha = case["queries"][0 if role == "original" else 1]["block_sha256"]
            assert proposal_digest(pair["full_m"]) == pair["full_sha256"] == pair["archive_sha256"] == expected_sha
            assert proposal_digest(pair["truncated_m"]) == pair["truncated_sha256"]
            lower, upper = spec["action_bounds_m"]
            for block in (pair["full_m"], pair["truncated_m"]):
                assert all(lo <= value <= hi for lane in block for lo, value, hi in zip(lower, lane, upper, strict=True))
            difference = max(abs(a-b) for first, second in zip(pair["full_m"], pair["truncated_m"], strict=True)
                             for a, b in zip(first, second, strict=True))
            assert difference == pair["max_proposal_error_m"] == pair["max_delivered_error_m"] <= 1e-7
            maximum_difference = max(maximum_difference, difference)
            query_seconds.extend([pair["full_seconds"], pair["truncated_seconds"]])
        replay_rates.append(item["replay_seconds"] / item["cut"])
    assert len(query_seconds) == 12 and min(query_seconds + replay_rates) > 0
    assert 0 < wrapper["source_restore_seconds"] < wrapper["staged_seconds"] < wrapper["elapsed_seconds"]
    assert 0 < detail["native_setup_seconds"] < wrapper["isolated_subprocess_seconds"]
    setup_seconds = wrapper["staged_seconds"] + detail["native_setup_seconds"]
    planned_controls, planned_queries = 8000, 1342
    projected = setup_seconds + 1.2*(planned_controls*max(replay_rates) + planned_queries*max(query_seconds))
    return dict(status="CAUSAL_PREFIX_INDEPENDENTLY_VERIFIED",
                maximum_difference_m=maximum_difference, cases=detail["cases"], counts=detail["counts"],
                two_head_load_seconds=[head["seconds"] for head in detail["head_witnesses"]],
                input_restore_seconds=wrapper["source_restore_seconds"],
                setup_including_native_seconds=setup_seconds,
                elapsed_seconds=wrapper["elapsed_seconds"], replay_seconds_per_control=replay_rates,
                query_seconds=query_seconds, projected_root_seconds=projected, original_root_cap_seconds=2918,
                fit_under_projection=projected <= 2918, prospective_outcomes_opened=0)


def main():
    operator.select_causal()
    scope = operator.read(operator.SCOPE)
    config = scope["worker_config"]
    accepted = operator.read(operator.RUN / "ARCHIVE_ACCEPTANCE.json")
    release = operator.read(operator.RUN / "CONTROLLER_FINAL.json")["release"]
    assert release["status"] == "RELEASE_CONFIRMED"
    binding = operator.read(operator.RUN / "BINDING.json")
    assert (release["endpoint"], release["notebook_uuid"]) == (binding["endpoint"], binding["notebook_uuid"])
    archive = accepted["archive"]
    assert archive["file_id"] == config["storage"]["id"] and accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
    packet_bytes = operator.PACKET.read_bytes()
    assert sha256(packet_bytes).hexdigest() == config["packet_sha256"]
    packet = json.loads(packet_bytes)
    drive = operator.relay.drive_session(operator.ROOT)
    raw = archive_reader.members(drive, archive, config["output_cap_bytes"])
    terminal = json.loads(raw["TERMINAL.json"])
    assert terminal == accepted["terminal"] and terminal["contract_id"] == config["contract_id"]
    if terminal["status"] == CAUSAL_COMPLETE:
        verify_inputs(raw, config)
        result = verify(raw, packet, terminal)
    else:
        result = dict(status="CAUSAL_PREFIX_UNQUALIFIED", partial_members=sorted(raw),
                      worker=json.loads(raw["output/SHARD_RESULT.json"]) if "output/SHARD_RESULT.json" in raw else None,
                      prospective_outcomes_opened=0)
    result.update(archive=archive, terminal=terminal, release=release)
    operator.record(operator.RUN / "INDEPENDENT_AUDIT.json", result)
    print(json.dumps({key: result.get(key) for key in ("status", "archive", "maximum_difference_m",
                                                      "projected_root_seconds", "fit_under_projection")}))


if __name__ == "__main__":
    main()
