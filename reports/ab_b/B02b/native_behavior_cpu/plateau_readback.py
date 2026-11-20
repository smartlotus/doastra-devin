"""Reconcile observed physical motion with the already-audited scalar tails."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path

import analyze as behavior_audit


def path_mm(points):
    return 1000 * math.fsum(math.dist(a, b) for a, b in zip(points, points[1:]))


def run(remote_dir):
    native = behavior_audit.entry.FORMAL
    matrix = behavior_audit.read(native / "NATIVE_MATRIX.json")
    rows = {(r["endpoint_id"], r["evaluation_root_id"]): r for r in matrix["rows"]}
    _, _, sources = behavior_audit.entry.source_bindings()
    checks = []
    for source in sources:
        members = behavior_audit.transport.stream_archive(source["archive"], source["uploaded"], remote_dir, 64 * 1024**2)
        detail = json.loads(members["SHARD_RESULT.json"])
        mapping = json.loads(members["PHYSICS_MODEL_MAP.json"])
        names = mapping["body_names"]
        block = names.index("T_block")
        jaws = [names.index(name) for name in ("Fixed_Jaw", "Moving_Jaw")]
        robot = {names.index(name) for name in ("Base", "Rotation_Pitch", "Upper_Arm", "Lower_Arm",
                 "Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw")}
        geom_to_body = mapping["geom_bodyid"]
        for row in detail["evaluations"]:
            audited = rows[row["endpoint_id"], row["evaluation_root_id"]]
            if audited["status"] != "TIMEOUT":
                continue
            raw = gzip.decompress(members[row["trace_file"]])
            trace = [json.loads(line) for line in raw.splitlines()]
            controls = [event for event in trace if event["kind"] == "control"]
            last = controls[-1]
            flat = []
            for control in reversed(controls):
                if abs(control["dxy_m"] - last["dxy_m"]) > 1e-9 or abs(control["yaw_deg"] - last["yaw_deg"]) > 1e-6:
                    break
                flat.append(control)
            behavior_audit.require(len(flat) == audited["terminal_scalar_error_plateau_controls"], "Scalar tail differs")
            pin = row["observer"]
            samples = [json.loads(line) for line in gzip.decompress(members[pin["file"]]).splitlines()]
            tail = samples[flat[-1]["step"] : last["step"] + 1]
            behavior_audit.require(len(tail) == len(flat) and all(
                sample["step"] == control["step"] and sample["after_state_sha256"] == control["integration_sha256"]
                for sample, control in zip(tail, reversed(flat), strict=True)), "Physical tail identity differs")
            sampled_contacts = 0
            for sample in tail:
                pairs = [(geom_to_body[c["geom1"]], geom_to_body[c["geom2"]]) for c in sample["contacts"]]
                sampled_contacts += any((a == block and b in robot) or (b == block and a in robot) for a, b in pairs)
            checks.append(dict(endpoint_id=row["endpoint_id"],root_id=row["evaluation_root_id"],
                first_flat_control=flat[-1]["step"],last_control=last["step"],scalar_tail_controls=len(flat),
                sampled_robot_block_contact_states=sampled_contacts,
                block_sampled_xy_path_mm=path_mm([sample["body_xpos"][block][:2] for sample in tail]),
                jaw_sampled_xyz_paths_mm=[path_mm([sample["body_xpos"][jaw] for sample in tail]) for jaw in jaws]))
        del members
    behavior_audit.require(len(checks) == 20, "All 20 original timeouts are required")
    return dict(status="ALL_TIMEOUT_SCALAR_AND_PHYSICAL_TAILS_AUDITED",contract_id=matrix["contract_id"],
                original_episodes=24,timeout_rows=checks,
                limitation="Observed path consists of displacements within a sampled tail. It excludes motion into the initial tail state and between samples.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remote-dir", default="gdrive:doastra-ab-b-20261110")
    args = parser.parse_args()
    proxy = os.environ.get("AB_B_KAGGLE_PROXY", "http://127.0.0.1:1089")
    for name in ("HTTPS_PROXY", "HTTP_PROXY"):
        os.environ.setdefault(name, proxy)
    result = run(args.remote_dir)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(result["status"])
