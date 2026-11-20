"""Read first position-band visits at the next H6 decision from accepted phase records."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PHASES = HERE.parent / "matched_recovery_fit_cpu/POSE_PHASE_AUDIT_001.json"
MATRIX = PHASES.with_name("NATIVE_MATRIX_001.json")
SAME_STATE = HERE / "AUDIT_001.json"


def boundary_case(row, terminal, rescue_cut):
    spans = row["position_spans_inclusive"]
    first_visit = spans[0] if spans else None
    case = dict(endpoint=row["endpoint_id"], root=row["root_id"], terminal=row["status"],
                terminal_control=terminal, first_visit=first_visit, next_decision=None,
                rescue_cut=rescue_cut, delay_from_rescue_cut=None)
    if first_visit is None:
        return dict(case, decision_status="NO_POSITION_VISIT")
    start, end = first_visit
    assert 0 <= start <= end <= terminal
    decision = max(6, ((start + 5) // 6) * 6)
    case["next_decision"] = decision
    if rescue_cut is not None:
        assert rescue_cut < start <= decision < terminal
        case["delay_from_rescue_cut"] = decision - rescue_cut
    if terminal <= decision:
        status = "TERMINAL_AT_OR_BEFORE_DECISION"
    elif decision > end:
        status = "FIRST_VISIT_ENDED"
    else:
        status = "FIRST_VISIT_STILL_ACTIVE"
    return dict(case, decision_status=status)


def read_pinned(path):
    body = path.read_bytes()
    return json.loads(body), dict(path=path.relative_to(HERE.parent).as_posix(), bytes=len(body),
                                  sha256=sha256(body).hexdigest())


def main():
    phase, phase_pin = read_pinned(PHASES)
    matrix, matrix_pin = read_pinned(MATRIX)
    intervention, intervention_pin = read_pinned(SAME_STATE)
    assert phase["contract_id"] == matrix["contract_id"] and matrix["valid_cells"] == 32
    assert intervention["status"] == "SIBLING_BLOCK_ALL_THREE_PAIRS_VERIFIED"
    cuts = {row["case"]: row["cut_control"] for row in intervention["cases"]}
    terminals = {
        (f"{arm.upper()}_{pair['seed']}", row["evaluation_root_id"]): row[arm]
        for pair in matrix["comparisons"]
        for row in pair["paired_trajectory_readout"]
        for arm in ("historical", "recovery")
    }
    assert len(terminals) == 32
    samples = []
    for row in phase["cases"]:
        source = terminals.pop((row["endpoint_id"], row["root_id"]))
        assert row["status"] == source["status"]
        rescue_cut = cuts[row["root_id"]] if row["phase"] == "both_separate" else None
        samples.append(boundary_case(row, source["controls"], rescue_cut))
    assert not terminals and len({row["root"] for row in samples}) == 8
    assert sorted(row["root"] for row in samples if row["rescue_cut"] is not None) == sorted(cuts)
    counts = {outcome: dict(Counter(row["decision_status"] for row in samples if row["terminal"] == outcome))
              for outcome in ("SUCCESS", "TIMEOUT")}
    result = dict(status="OPENED_MATRIX_ENTRY_TIMING_AUDITED", observed_utc=datetime.now(timezone.utc).isoformat(),
                  sources=[phase_pin, matrix_pin, intervention_pin], counts=counts, cases=samples,
                  physical_roots=8, cells=32, post_hoc=True, new_controls=0, new_policy_queries=0)
    with (HERE / "ENTRY_BOUNDARY_AUDIT_001.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
