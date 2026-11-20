"""Measure a causal command-only feature on already opened native traces."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import io
import json
from math import dist, isfinite
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "matched_recovery_fit_cpu"))
import audit_pose_phases as source


def executed_targets(records):
    controls = [row for row in records if row["kind"] == "control"]
    assert [row["step"] for row in controls] == list(range(1, len(controls) + 1))
    targets = [row["action"] for row in controls]
    assert all(len(target) == 2 and all(isfinite(x) for x in target) for target in targets)
    return targets


def travel_mm(targets, step):
    assert step >= 6 and step % 6 == 0
    if len(targets) <= step:
        return None
    window = targets[step-6:step]
    return 1000 * sum(dist(a, b) for a, b in zip(window[:-1], window[1:], strict=True))


def ranking(rows):
    blocked = [row["travel_mm"] for row in rows if row["outcome"] == "TIMEOUT" and row["travel_mm"] is not None]
    successful = [row["travel_mm"] for row in rows if row["outcome"] == "SUCCESS" and row["travel_mm"] is not None]
    pairs = [(a, b) for a in blocked for b in successful]
    return dict(still_active=len(blocked)+len(successful), timeout_count=len(blocked),
                success_count=len(successful), ended_by_cut=dict(Counter(
                    row["outcome"] for row in rows if row["travel_mm"] is None)),
                ranked_pairs=len(pairs),
                lower_travel_timeout_auc=(sum((a < b) + .5*(a == b) for a, b in pairs)/len(pairs))
                if pairs else None)


def main():
    operator = source.operator
    base = operator.base
    spec = operator.load(operator.FORMAL)
    matrix_path = operator.HERE / "NATIVE_MATRIX_001.json"
    matrix = base.read(matrix_path)
    assert matrix["contract_id"] == spec["contract_id"] and matrix["valid_cells"] == 32
    sys.path.append(str(operator.ROOT / ".runtime/kaggle_adapter_20261024/venv/Lib/site-packages"))
    cases, receipts = {}, []
    for shard in spec["shards"]:
        folder = operator.FORMAL / f"shard_{shard['id']:02d}"
        acceptance = base.read(folder / "ARCHIVE_ACCEPTANCE.json")
        compact_path = folder / "drive_relay/AB_B_B02A_RESULT.json"
        compact = base.read(compact_path)
        audit_path = folder / "NATIVE_AUDIT.json"
        audit = base.read(audit_path)
        assert audit["status"] == "MATCHED_NATIVE_SHARD_VERIFIED" and audit["contract_id"] == spec["contract_id"]
        assert audit["compact"] == acceptance["compact_result"] == base.proof(compact_path)
        assert audit["compute"] == acceptance["compute"] and audit["archive"] == acceptance["uploaded"]
        assert acceptance["provider_readback"] == "FULL_BYTE_SHA256_PASS"
        pin = {k: acceptance["uploaded"][k] for k in ("bytes", "sha256")}
        raw = source.fetch(dict(compute=acceptance["compute"], archive=pin), pin["bytes"])
        members = source.pinned_members(raw, compact["archive"]["members"])
        detail = json.loads(members["SHARD_RESULT.json"])
        for item, trial in zip(detail["evaluations"], audit["rows"], strict=True):
            name = item["evaluation_root_id"]
            assert name == trial["evaluation_root_id"]
            with gzip.GzipFile(fileobj=io.BytesIO(members[item["trace_file"]])) as stream:
                trace = stream.read(2*1024**2 + 1)
            assert len(trace) <= 2*1024**2
            records = list(map(json.loads, trace.splitlines()))
            phase = source.episode(records, trial)
            key = trial["endpoint_id"], name
            assert key not in cases and phase["status"] in {"TIMEOUT", "SUCCESS"}
            cases[key] = (phase["status"], executed_targets(records))
        receipts.append(dict(compute=acceptance["compute"], archive=pin, audit=base.proof(audit_path)))

    assert len(cases) == 32 and len({root for _, root in cases}) == 8

    def rows_at(step, endpoint=None):
        return [{"endpoint": end, "root": root, "outcome": outcome, "controls": len(targets),
                 "travel_mm": travel_mm(targets, step)}
                for (end, root), (outcome, targets) in sorted(cases.items())
                if endpoint is None or end == endpoint]

    fixed = rows_at(120)
    qualification = base.read(HERE.parent / "near_goal_state_qualification/QUALIFICATION_AUDIT_001.json")
    phase_path = operator.HERE / "POSE_PHASE_AUDIT_001.json"
    phases = base.read(phase_path)
    assert phases["contract_id"] == spec["contract_id"]
    cuts = []
    for cut in qualification["cases"]:
        candidates = [row for row in phases["cases"] if row["root_id"] == cut["id"]
                      and row["phase"] == "both_separate"]
        selected, = candidates
        endpoint = selected["endpoint_id"]
        step = cut["cut_control"]
        rows = rows_at(step, endpoint)
        record, = [row for row in rows if row["root"] == cut["id"]]
        assert record["travel_mm"] is not None
        eligible = [row["travel_mm"] for row in rows if row["travel_mm"] is not None]
        score = record["travel_mm"]
        cuts.append(dict(root=cut["id"], endpoint=endpoint, step=step, travel_mm=score,
                         lower_travel=sum(value < score for value in eligible),
                         equal_travel=sum(value == score for value in eligible),
                         still_active=len(eligible), risk_set=rows))
    result = dict(status="OPENED_CASE_ACTION_TRIGGER_AUDIT_COMPLETE", observed_utc=datetime.now(timezone.utc).isoformat(),
                  scope=dict(physical_roots=8, cells=32, opened_development=True),
                  protocol=base.proof(HERE / "ACTION_TRIGGER_READOUT_PLAN.md"),
                  inputs=receipts, fixed_step=120, pooled=ranking(fixed),
                  per_endpoint={endpoint: ranking(rows_at(120, endpoint)) for endpoint in sorted({key[0] for key in cases})},
                  fixed_rows=fixed, selected_cut_ranks=cuts, physics_controls=0, optimizer_updates=0, policy_queries=0)
    output = HERE / "ACTION_TRIGGER_READOUT_001.json"
    assert not output.exists()
    base.write(output, result)
    print(json.dumps({k: result[k] for k in ("status", "pooled", "per_endpoint", "selected_cut_ranks")}, indent=2))


if __name__ == "__main__":
    main()
