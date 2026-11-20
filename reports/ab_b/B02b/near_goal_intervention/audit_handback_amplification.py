"""Measure aligned command differences after the accepted same-state intervention."""
from datetime import datetime, timezone
import gzip
import io
import json
from math import dist, isclose
import sys

import audit
import operate


def trace(block):
    limit = 2 * 1024**2
    with gzip.GzipFile(fileobj=io.BytesIO(block)) as stream:
        content = stream.read(limit + 1)
    assert len(content) <= limit
    return [json.loads(line) for line in content.splitlines()]


def errors(row):
    return dict(position_error_mm=1000 * row["dxy_m"], yaw_error_deg=abs(row["yaw_deg"]))


def main():
    base = operate.base
    spec = operate.load()
    target = operate.WORK / "shard_01"
    accepted = base.read(target / "ARCHIVE_ACCEPTANCE.json")
    compact_path = target / "drive_relay/AB_B_B02A_RESULT.json"
    compact = base.read(compact_path)
    audit_path = operate.HERE / "AUDIT_001.json"
    verified = base.read(audit_path)
    band_path = operate.HERE / "BAND_READOUT_001.json"
    band = base.read(band_path)
    assert accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
    assert accepted["compact_result"] == base.proof(compact_path)
    assert verified["status"] == "SIBLING_BLOCK_ALL_THREE_PAIRS_VERIFIED"
    assert spec["contract_id"] == accepted["contract_id"] == verified["contract_id"] == band["contract_id"]
    assert verified["compute"] == accepted["compute"]
    assert accepted["uploaded"] == verified["archive"] == band["archive"] and band["audit"] == base.proof(audit_path)
    sys.path.append(str(operate.ROOT / ".runtime/kaggle_adapter_20261024/venv/Lib/site-packages"))
    source = dict(compute=accepted["compute"], archive=accepted["uploaded"])
    members = audit.pinned_members(audit.fetch(source, accepted["uploaded"]["bytes"]), compact["archive"]["members"])
    cases = []
    for case, phase in zip(spec["cases"], band["cases"], strict=True):
        case_id, cut = case["id"], case["cut_control"]
        assert (case_id, cut) == (phase["case"], phase["cut_control"])
        queries = []
        controls = []
        end = []
        for arm in ("ORIGINAL", "SIBLING_BLOCK"):
            rows = trace(members[f"{case_id}_{arm}_TRACE.jsonl.gz"])
            assert rows[0]["kind"] == "cut" and rows[0]["step"] == cut
            assert rows[-1]["kind"] == "terminal"
            end.append(rows[-1]["status"])
            q = {row["step"]: row for row in rows if row["kind"] == "query"}
            c = {row["step"]: row for row in rows if row["kind"] == "control"}
            assert list(q) == list(range(cut, max(q)+1, 6))
            assert list(c) == list(range(cut+1, max(c)+1))
            assert q[cut+6]["raw_sha256"] == phase["arms"][arm]["handback_query_sha256"]
            queries.append(q)
            controls.append(c)
        assert end == ["TIMEOUT", "SUCCESS"]
        common = sorted(queries[0].keys() & queries[1].keys())
        rows = []
        for step in common:
            a, b = queries[0][step]["raw"], queries[1][step]["raw"]
            assert len(a) == len(b) == 6 and all(len(p) == 2 for p in a+b)
            lane = [1000 * dist(x, y) for x, y in zip(a, b, strict=True)]
            if step == cut:
                initial = sum(lane) / 6
                assert initial > 0 and isclose(initial, phase["mean_lane_difference_mm"], abs_tol=1e-10)
            rows.append(dict(step=step, lane_delta_mm=lane, mean_lane_delta_mm=sum(lane)/6,
                             ratio_to_initial=(sum(lane)/6)/initial))
        amplified = next((row for row in rows[1:] if row["ratio_to_initial"] >= 2), None)
        by_step = {row["step"]: row for row in rows}
        checkpoints = {}
        for offset in (6, 30, 120):
            step = cut + offset
            checkpoints[str(offset)] = dict(command_delta=by_step.get(step),
                original=errors(controls[0][step]) if step in controls[0] else None,
                sibling=errors(controls[1][step]) if step in controls[1] else None)
        cases.append(dict(case=case_id, cut=cut, original_and_sibling_terminal=end,
                          initial_delta_mm=initial, handback=by_step[cut+6], first_twofold=amplified,
                          checkpoints=checkpoints, common_queries=rows))
    output = operate.HERE / "HANDBACK_AMPLIFICATION_001.json"
    assert not output.exists()
    base.write(output, dict(status="HAND_BACK_AMPLITUDE_RECOMPUTED", observed_utc=datetime.now(timezone.utc).isoformat(),
        source=source, audit=base.proof(audit_path), protocol=base.proof(operate.HERE / "HANDBACK_AMPLIFICATION_PLAN.md"),
        cases=cases, opened_physical_roots=3, new_controls=0, new_queries=0, new_updates=0))
    print(json.dumps([{k: row[k] for k in ("case", "cut", "initial_delta_mm", "handback", "first_twofold", "checkpoints")}
                      for row in cases], indent=2))


if __name__ == "__main__":
    main()
