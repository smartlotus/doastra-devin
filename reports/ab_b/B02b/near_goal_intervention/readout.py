"""Read the validated near-goal traces at handback and subsequent band entries."""
from hashlib import sha256
import gzip
import json
import sys

import numpy as np

import audit
import operate


def band_runs(rows, predicate):
    spans = []
    for row in rows:
        if predicate(row):
            step = row["step"]
            if spans and spans[-1][1] == step - 1:
                spans[-1][1] = step
            else:
                spans.append([step, step])
    return spans


def control_summary(row):
    return {
        "step": row["step"],
        "position_error_mm": 1000 * row["dxy_m"],
        "absolute_yaw_error_deg": abs(row["yaw_deg"]),
    }


def readout():
    base = operate.base
    spec = operate.load()
    archive_dir = operate.WORK / "shard_01"
    accepted = base.read(archive_dir / "ARCHIVE_ACCEPTANCE.json")
    compact = base.read(archive_dir / "drive_relay/AB_B_B02A_RESULT.json")
    audit_path = operate.HERE / "AUDIT_001.json"
    verified = base.read(audit_path)
    assert verified["status"] == "SIBLING_BLOCK_ALL_THREE_PAIRS_VERIFIED"
    assert verified["contract_id"] == spec["contract_id"] == accepted["contract_id"]
    assert verified["archive"] == accepted["uploaded"]
    sys.path.append(str(operate.ROOT / ".runtime/kaggle_adapter_20261024/venv/Lib/site-packages"))
    source = {"compute": accepted["compute"], "archive": accepted["uploaded"]}
    members = audit.pinned_members(audit.fetch(source, spec["shards"][0]["archive_cap_bytes"]),
                                  compact["archive"]["members"])
    lower, upper = map(np.asarray, spec["action_bounds_m"])
    cases = []
    for case in spec["cases"]:
        arm_results = {}
        blocks = {}
        for arm in ("ORIGINAL", "SIBLING_BLOCK"):
            tag = f"{case['id']}_{arm}"
            records = list(map(json.loads, gzip.decompress(members[f"{tag}_TRACE.jsonl.gz"]).splitlines()))
            controls = [row for row in records if row["kind"] == "control"]
            queries = [row for row in records if row["kind"] == "query"]
            handback_query = queries[1]
            assert handback_query["step"] == case["cut_control"] + 6
            blocks[arm] = np.asarray(queries[0]["raw"], dtype=np.float32)
            arm_results[arm] = {
                "after_first_block": control_summary(controls[5]),
                "position_runs": band_runs(controls, lambda row: row["dxy_m"] <= .015),
                "yaw_runs": band_runs(controls, lambda row: abs(row["yaw_deg"]) <= 5),
                "handback_observation_sha256": controls[5]["observation_sha256"],
                "handback_integration_sha256": controls[5]["integration_sha256"],
                "handback_query_sha256": handback_query["raw_sha256"],
            }
        original, sibling = blocks["ORIGINAL"], blocks["SIBLING_BLOCK"]
        mirrored = (2 * original.astype(np.float64) - sibling).astype(np.float32)
        cases.append({
            "case": case["id"],
            "cut_control": case["cut_control"],
            "arms": arm_results,
            "mean_lane_difference_mm": float(np.linalg.norm(sibling.astype(np.float64) - original, axis=1).mean() * 1000),
            "opposite_delta": {
                "raw_block_sha256": sha256(mirrored.tobytes()).hexdigest(),
                "inside_native_envelope": bool(np.all((mirrored >= lower) & (mirrored <= upper))),
                "lane_norm_rounding_max_mm": float(np.max(np.abs(
                    np.linalg.norm(sibling.astype(np.float64)-original, axis=1)
                    - np.linalg.norm(mirrored.astype(np.float64)-original, axis=1))) * 1000),
            },
        })
    result = {
        "status": "HAND_BACK_AND_BAND_CHRONOLOGY_VERIFIED",
        "contract_id": spec["contract_id"],
        "audit": base.proof(audit_path),
        "archive": accepted["uploaded"],
        "cases": cases,
        "new_scientific_calls": 0,
    }
    base.write(operate.HERE / "BAND_READOUT_001.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    readout()
