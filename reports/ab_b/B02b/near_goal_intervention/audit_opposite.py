"""Verify all reflected controls against the accepted same-state comparison."""
from datetime import datetime, timezone
import argparse
import gzip
import io
import json
import sys

import audit
import opposite
from readout import band_runs, control_summary


def prefix_parity(expected, executed):
    assert len(expected) == 6
    observed = executed[:6]
    mismatches = []
    for cpu, gpu in zip(expected[:len(observed)], observed, strict=True):
        fields = [key for key in cpu if key not in ("dxy_m", "yaw_deg") and gpu[key] != cpu[key]]
        for key, tolerance in (("dxy_m", 1e-12), ("yaw_deg", 1e-10)):
            if abs(cpu[key] - gpu[key]) > tolerance:
                fields.append(key)
        if fields:
            mismatches.append(dict(step=gpu["step"], fields=fields))
    return dict(passed=len(observed) == 6 and not mismatches,
                compared_controls=len(observed), mismatches=mismatches)


def verify(spec, work, *, cpu_prefixes=None):
    base = opposite.base
    target = work / "shard_01"
    accepted = base.read(target / "ARCHIVE_ACCEPTANCE.json")
    compact_path = target / "drive_relay/AB_B_B02A_RESULT.json"
    compact = base.read(compact_path)
    saved = base.read(target / "SAVE_RESPONSE.json")
    compute = accepted["compute"]
    assert accepted["contract_id"] == compact["contract_id"] == spec["contract_id"]
    assert accepted["compact_result"] == base.proof(compact_path)
    assert accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
    assert (compute["ref"], compute["kernel_id"], compute["version"], compute["provider_status"]) == (
        spec["cloud_ref"], saved["kernelId"], saved["versionNumber"], "COMPLETE")
    assert compact["pending"] is None and compact["failure"] is None
    sys.path.append(str(opposite.ROOT / ".runtime/kaggle_adapter_20261024/venv/Lib/site-packages"))
    source = {"compute": compute, "archive": accepted["uploaded"]}
    members = audit.pinned_members(audit.fetch(source, spec["shards"][0]["archive_cap_bytes"]),
                                   compact["archive"]["members"])
    assert json.loads(members["TERMINAL.json"]) == {k: v for k, v in compact.items() if k != "archive"}
    ledger = json.loads(members["LEDGER.json"])
    detail = json.loads(members["SHARD_RESULT.json"])
    counts = compact["counts"]
    assert counts == detail["counts"] == ledger["counts"]
    assert ledger["pending"] is None and ledger["contract_id"] == spec["contract_id"]
    planned = len(spec["cases"])
    assert planned in (1,2,3) and detail["trials"] == compact["trials"] and len(compact["trials"]) == planned
    assert set(counts) == set(spec["limits"])
    assert all(type(value) is int and 0 <= value <= spec["limits"][key]
               for key, value in counts.items())
    terminal_statuses = {"SUCCESS", "TIMEOUT", "ACTION_OUT_OF_ENVELOPE"}
    qualification = base.read(opposite.sibling.parent.HERE / "QUALIFICATION_AUDIT_001.json")
    adjacent = {row["id"]: row for row in qualification["cases"]}
    summaries = []
    for case in spec["cases"]:
        tag = f"{case['id']}_OPPOSITE_DELTA"
        trial, = [row for row in compact["trials"] if row["id"] == tag]
        assert trial["arm"] == "OPPOSITE_DELTA" and trial["case"] == case["id"]
        assert trial["status"] in terminal_statuses
        assert json.loads(members[f"{tag}_RESULT.json"]) == trial
        assert not members[f"{tag}_ORIGINAL_COMPARISONS.jsonl"]
        with gzip.GzipFile(fileobj=io.BytesIO(members[f"{tag}_TRACE.jsonl.gz"])) as stream:
            trace = stream.read(2 * 1024**2 + 1)
        assert len(trace) <= 2 * 1024**2
        raw_pin = {"block_sha256": case["opposite_delta_sha256"]}
        comparison_case = dict(case, queries=[case["queries"][0], raw_pin])
        summary, rows = audit.trace_summary(trace, comparison_case, "OPPOSITE_DELTA", trial,
                                            spec["action_bounds_m"])
        cut = adjacent[case["id"]]
        assert (rows[0]["history_sha256"], rows[0]["integration_sha256"]) == (
            cut["history_sha256"], cut["integration_sha256"])
        assert all(row["kind"] == "terminal" or not (previous.get("success") or previous.get("truncated"))
                   for previous, row in zip(rows, rows[1:]))
        executed = [row for row in rows if row["kind"] == "control"]
        prefix = prefix_parity(cpu_prefixes[case["id"]], executed) if cpu_prefixes is not None else None
        handback = control_summary(executed[5]) if len(executed) >= 6 else None
        position_runs = band_runs(executed, lambda row: row["dxy_m"] <= .015)
        yaw_runs = band_runs(executed, lambda row: abs(row["yaw_deg"]) <= 5.)
        summaries.append(dict(summary, case=case["id"], cut_control=case["cut_control"],
                              handback=handback, position_runs=position_runs, yaw_runs=yaw_runs,
                              cpu_prefix=prefix))
    assert counts["restores"] == planned
    assert counts["controls"] == sum(row["controls"] for row in summaries)
    assert counts["physics_steps"] == 50 * counts["controls"]
    assert counts["native_policy_queries"] == planned + sum(row["queries"] for row in summaries)
    assert counts["fte_queries"] == counts["native_policy_queries"] + 3*planned
    valid = all(row["status"] in {"SUCCESS", "TIMEOUT"} for row in summaries)
    successes = sum(row["status"] == "SUCCESS" for row in summaries) if valid else None
    assert compact["opposite_successes"] == successes
    assert compact["status"] == ("COMPLETE" if valid else "INCOMPLETE")
    assert 0 < compact["elapsed_seconds"] <= spec["shards"][0]["active_seconds"]
    comparable = valid and all(row["cpu_prefix"] is None or row["cpu_prefix"]["passed"] for row in summaries)
    return dict(status="REFLECTED_CONTROL_VERIFIED" if comparable else "REFLECTED_COMPARISON_UNAVAILABLE",
                  observed_utc=datetime.now(timezone.utc).isoformat(), contract_id=spec["contract_id"],
                  archive=source["archive"], compute=compute, counts=counts, cases=summaries,
                  active_seconds=compact["elapsed_seconds"], opposite_successes=successes,
                  original_successes=0, sibling_successes=planned, opened_development_only=True,
                  cpu_prefix_parity_required=cpu_prefixes is not None)


def main():
    result = verify(opposite.load(), opposite.WORK)
    opposite.base.write(opposite.HERE / "OPPOSITE_AUDIT_001.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, choices=(1, 2, 3), default=1)
    opposite.select_attempt(parser.parse_args().attempt)
    main()
