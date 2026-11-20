"""Describe all closed Graph B02a trajectories from byte-verified Drive archives."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import statistics
import struct
import subprocess
import tarfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def float32_bytes(values):
    return b"".join(struct.pack("<2f", *row) for row in values)


def summarize_trace(compact, trace, bounds):
    rows = [json.loads(line) for line in trace.splitlines()]
    require(rows[0]["kind"] == "reset" and rows[-1]["kind"] == "terminal", "incomplete trace")
    require(rows[0]["physical_root_sha256"] == compact["physical_root_sha256"], "root mismatch")
    require(rows[-1]["status"] == compact["status"], "terminal mismatch")
    controls, queries, refusals = [], [], []
    pending = []
    observation = rows[0]["observation_sha256"]
    lo, hi = bounds
    for row in rows[1:-1]:
        kind = row["kind"]
        if kind == "query":
            require(row["step"] == len(controls) and not pending, "query boundary mismatch")
            require(row["observation_sha256"] == observation, "query observation mismatch")
            raw = row["raw"]
            require(len(raw) == (16 if compact["arm"] == "ddim25" else 6), "raw shape mismatch")
            require(all(len(lane) == 2 and all(math.isfinite(x) for x in lane) for lane in raw),
                    "nonfinite raw output")
            raw_bytes = float32_bytes(raw)
            served_bytes = raw_bytes[8:56] if compact["arm"] == "ddim25" else raw_bytes
            require(sha256(raw_bytes).hexdigest() == row["raw_sha256"], "raw digest mismatch")
            require(sha256(served_bytes).hexdigest() == row["served_sha256"], "served digest mismatch")
            require(row["eligible_lanes"] == min(6, 1000 - len(controls)), "eligible lane mismatch")
            pending = list(struct.iter_unpack("<2f", served_bytes))[:row["eligible_lanes"]]
            queries.append(row)
        elif kind in ("control", "envelope_refusal"):
            require(bool(pending), "action without pending lane")
            action = pending.pop(0)
            recorded = row["action"] if kind == "control" else row["physical_xy_m"]
            require(tuple(recorded) == action and row["step"] == len(controls) + 1,
                    "executed action or step differs from served queue")
            legal = all(lower <= x <= upper for x, lower, upper in zip(action, lo, hi))
            if kind == "envelope_refusal":
                require(not legal, "refusal inside envelope")
                refusals.append(row)
            else:
                require(legal, "executed action outside envelope")
                success = row["dxy_m"] <= 0.015 and abs(row["yaw_deg"]) <= 5.0
                require(success == row["success"], "native success predicate mismatch")
                require(row["truncated"] == (row["step"] == 1000 and not success),
                        "horizon predicate mismatch")
                controls.append(row)
                observation = row["observation_sha256"]
        else:
            raise ValueError("unexpected trace event " + kind)
    require(len(controls) == compact["controls"] and len(queries) == compact["queries"],
            "trace counter mismatch")
    require(bool(refusals) == (compact["status"] == "ACTION_OUT_OF_ENVELOPE"), "refusal status mismatch")
    require(sum(row["success"] for row in controls) == int(compact["status"] == "SUCCESS"),
            "success status mismatch")

    poses = [rows[0], *controls]
    position = [row for row in poses if row["dxy_m"] <= 0.015]
    orientation = [row for row in poses if abs(row["yaw_deg"]) <= 5.0]
    if compact["status"] == "SUCCESS":
        attainment = "joint_success"
    elif position and orientation:
        attainment = "both_thresholds_at_different_times"
    elif position:
        attainment = "position_only"
    elif orientation:
        attainment = "orientation_only"
    else:
        attainment = "neither_threshold"
    final = poses[-1]
    stationary_tail = 0
    for row in reversed(controls):
        if abs(row["dxy_m"] - final["dxy_m"]) > 1e-9 or abs(row["yaw_deg"] - final["yaw_deg"]) > 1e-6:
            break
        stationary_tail += 1
    tail = controls[-120:]
    target_changes = [math.dist(a["action"], b["action"]) for a, b in zip(tail, tail[1:])]
    first_pose_change = next((row["step"] for row in controls
                             if abs(row["dxy_m"] - poses[0]["dxy_m"]) > 1e-9
                             or abs(row["yaw_deg"] - poses[0]["yaw_deg"]) > 1e-6), None)
    return {
        "root_id": compact["root_id"], "arm": compact["arm"], "status": compact["status"],
        "physical_root_sha256": compact["physical_root_sha256"],
        "trace_sha256": compact["trace_sha256"], "controls": len(controls), "queries": len(queries),
        "attainment": attainment, "first_pose_change_step": first_pose_change,
        "first_position_threshold_step": position[0]["step"] if position else None,
        "first_orientation_threshold_step": orientation[0]["step"] if orientation else None,
        "initial_dxy_m": poses[0]["dxy_m"], "initial_yaw_deg": poses[0]["yaw_deg"],
        "minimum_dxy_m": min(row["dxy_m"] for row in poses),
        "minimum_abs_yaw_deg": min(abs(row["yaw_deg"]) for row in poses),
        "final_dxy_m": final["dxy_m"], "final_yaw_deg": final["yaw_deg"],
        "terminal_error_plateau_controls": stationary_tail,
        "last_120_controls_target_change_mean_m": statistics.mean(target_changes) if target_changes else None,
        "trace_query_seconds": math.fsum(row["elapsed_seconds"] for row in queries),
        "trace_refusals": len(refusals),
    }


def analyze(project):
    runtime = project / ".runtime/ab_b_local_20261110/b02a_graph"
    contract = json.loads((runtime / "CONTRACT_FROZEN.json").read_bytes())
    episodes, sources, compact_results = [], [], []
    for shard in range(1, 7):
        compact_path = runtime / f"shard_{shard:02d}/drive_relay/AB_B_B02A_RESULT.json"
        compact = json.loads(compact_path.read_bytes())
        acceptance = json.loads((runtime / f"shard_{shard:02d}/ARCHIVE_ACCEPTANCE.json").read_bytes())
        require(compact["contract_id"] == contract["contract_id"] and compact["shard"] == shard,
                "compact contract mismatch")
        require(acceptance["status"] == "B02A_SHARD_ARCHIVED", "archive was not accepted")
        archive = compact["archive"]
        name = f"doastra_ab_b_ab-b-b02a-{contract['contract_id'][:12]}-s{shard:02d}_{archive['sha256'][:16]}.tar"
        remote = "gdrive:doastra-ab-b-20261110/" + name
        result = subprocess.run(["rclone", "cat", remote], capture_output=True, timeout=120)
        require(result.returncode == 0, f"Drive stream failed for shard {shard}, code {result.returncode}")
        body = result.stdout
        require(len(body) == archive["bytes"] and sha256(body).hexdigest() == archive["sha256"],
                "archive byte proof mismatch")
        with tarfile.open(fileobj=io.BytesIO(body), mode="r:") as tar:
            expected = {row["path"]: row for row in archive["members"]}
            require(set(expected) == {member.name for member in tar.getmembers()}, "archive inventory mismatch")
            members = {}
            for member in tar.getmembers():
                require(member.isfile(), "non-file archive member")
                member_body = tar.extractfile(member).read()
                proof = expected[member.name]
                require(len(member_body) == proof["bytes"] and sha256(member_body).hexdigest() == proof["sha256"],
                        "archive member byte proof mismatch")
                members[member.name] = member_body
            archived = json.loads(members["SHARD_RESULT.json"])
            require(all(archived[k] == compact[k] for k in archived), "archived shard differs from compact")
            for row in compact["episodes"]:
                trace_name = f"{row['root_id']}_{row['arm']}_TRACE.jsonl"
                require(sha256(members[trace_name]).hexdigest() == row["trace_sha256"], "episode trace mismatch")
                episodes.append(summarize_trace(row, members[trace_name], contract["action_bounds_m"]))
        compact_results.append(compact)
        sources.append({"shard": shard, "remote": remote, "bytes": len(body),
                        "sha256": archive["sha256"], "members_verified": len(members),
                        "active_seconds_recorded": compact["elapsed_seconds"],
                        "compact_path": compact_path.relative_to(project).as_posix()})
        print(f"Verified shard {shard}, {len(compact['episodes'])} episode traces", flush=True)
    require(len(episodes) == 48, "expected all 48 planned episodes")
    by_root = {}
    for row in episodes:
        by_root.setdefault(row["root_id"], {})[row["arm"]] = row
    for root, arms in by_root.items():
        require(len(arms) == 2 and arms["ddim25"]["physical_root_sha256"] == arms["fte6"]["physical_root_sha256"],
                "paired physical root mismatch " + root)
    summary = {}
    for arm in ("ddim25", "fte6"):
        rows = [row for row in episodes if row["arm"] == arm]
        failures = [row for row in rows if row["status"] != "SUCCESS"]
        summary[arm] = {
            "statuses": dict(Counter(row["status"] for row in rows)),
            "failure_attainment": dict(Counter(row["attainment"] for row in failures)),
            "failure_error_plateau_at_least_120_controls": sum(
                row["terminal_error_plateau_controls"] >= 120 for row in failures),
            "failure_error_plateau_median_controls": statistics.median(
                row["terminal_error_plateau_controls"] for row in failures),
            "failure_roots": [row["root_id"] for row in failures],
            "controls": sum(row["controls"] for row in rows),
            "trace_queries": sum(row["queries"] for row in rows),
            "trace_query_seconds": math.fsum(row["trace_query_seconds"] for row in rows),
        }
    teacher_only = [arms["fte6"] for arms in by_root.values()
                    if arms["ddim25"]["status"] == "SUCCESS" and arms["fte6"]["status"] != "SUCCESS"]
    return {
        "schema": "ab-b-b02a-all-traces-posthoc-v1", "contract_id": contract["contract_id"],
        "scope": "Post-hoc descriptive analysis of all 48 closed episodes",
        "new_provider_runs": 0, "new_model_calls": 0, "new_controls": 0, "new_training_updates": 0,
        "measurement_rules": {"native_position_tolerance_m": 0.015, "native_abs_yaw_tolerance_deg": 5,
                              "terminal_error_plateau_dxy_m": 1e-9,
                              "terminal_error_plateau_yaw_deg": 1e-6,
                              "target_change_window_controls": 120,
                              "note": "Error plateaus and the 120-control window are post-hoc descriptors. They do not establish object immobility."},
        "sources": sources, "all_archive_members_verified": True,
        "episodes_verified": len(episodes), "raw_served_and_executed_actions_verified": True,
        "summary": summary,
        "teacher_only_student_failure_attainment": dict(Counter(row["attainment"] for row in teacher_only)),
        "teacher_only_roots": [row["root_id"] for row in teacher_only],
        "graph_screen_recorded_active_seconds": math.fsum(row["elapsed_seconds"] for row in compact_results),
        "episodes": episodes,
        "limits": ["Distance and yaw do not identify contact or prove a representation, coverage or optimization cause.",
                   "The same-root policies visit different states after reset.",
                   "No newly trained student or method efficacy result is measured.",
                   "The registered B02a gate remains INCONCLUSIVE."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "output already exists")
    result = analyze(args.project.resolve())
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
