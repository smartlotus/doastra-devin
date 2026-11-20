"""Audit the saved student-state diagnostic and report same-cut continuation outcomes."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import subprocess
import tarfile
import zlib

import numpy as np

from analyze_graph_behavior import float32_bytes, require


def archive_members(receipt, compact):
    uploaded = receipt["uploaded"]
    require(receipt["status"] == "B02A_SHARD_ARCHIVED" and receipt["provider_readback"] == "FULL_BYTE_SHA256_PASS",
            "diagnostic archive lacks independent Drive readback")
    source = compact["archive"]
    remote = "gdrive:doastra-ab-b-20261110/" + uploaded["name"]
    download = subprocess.run(["rclone", "cat", remote], capture_output=True, timeout=120)
    body = download.stdout
    require(download.returncode == 0 and len(body) == uploaded["bytes"] == source["bytes"]
            and sha256(body).hexdigest() == uploaded["sha256"] == source["sha256"], "diagnostic archive byte proof differs")
    expected = {item["path"]: item for item in source["members"]}
    output = {}
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:") as archive:
        for member in archive:
            name = member.name
            require(member.isfile() and name in expected and name not in output, "unexpected archive member")
            data = archive.extractfile(member).read()
            require(len(data) == expected[name]["bytes"] and sha256(data).hexdigest() == expected[name]["sha256"],
                    "archive member differs: " + name)
            output[name] = data
    require(output.keys() == expected.keys(), "diagnostic archive inventory differs")
    require(json.loads(output["TERMINAL.json"]) == {k: v for k, v in compact.items() if k != "archive"},
            "archived terminal record differs")
    return output


def verify_teacher(rows, cut, bounds, status, query_seed=None):
    pending = []
    step = cut["step"]
    previous = cut
    counts = Counter()
    refusal = None
    if query_seed is not None:
        import torch
    require(rows and rows[-1]["kind"] == "terminal" and rows[-1]["status"] == status, "teacher terminal status differs")
    for row in rows[:-1]:
        kind = row["kind"]
        counts[kind] += 1
        if kind == "query":
            if query_seed is not None:
                generator = torch.Generator(device="cpu").manual_seed(query_seed)
                query_seed = int(torch.randint(0, 2**31 - 1, (), generator=generator).item())
                require(row["seed"] == query_seed, "teacher fixed query RNG differs")
            require(row["step"] == step and not pending and row["observation_sha256"] == previous["observation_sha256"],
                    "teacher query boundary differs")
            raw = float32_bytes(row["raw"])
            served = raw[8:56]
            require(len(raw) == 128 and sha256(raw).hexdigest() == row["raw_sha256"]
                    and sha256(served).hexdigest() == row["served_sha256"], "teacher H6 proof differs")
            lanes = min(6, 1000 - step)
            require(row["eligible_lanes"] == lanes, "teacher terminal lane count differs")
            pending = list(struct.iter_unpack("<2f", served))[:lanes]
        elif kind in {"control", "envelope_refusal"}:
            require(pending and row["step"] == step + 1, "teacher action lacks a valid H6 queue")
            action = pending.pop(0)
            legal = all(lo <= value <= hi for value, lo, hi in zip(action, *bounds))
            if kind == "envelope_refusal":
                require(not legal and tuple(row["physical_xy_m"]) == action and row is rows[-2], "teacher refusal differs")
                refusal = row
            else:
                require(legal and tuple(row["action"]) == action, "teacher action differs from served lane")
                require(row["success"] == (row["dxy_m"] <= .015 and abs(row["yaw_deg"]) <= 5), "teacher task predicate differs")
                step += 1
                previous = row
        else:
            raise ValueError("unexpected teacher trace event " + kind)
    require(rows[-1]["step"] == step, "teacher terminal clock differs")
    if status == "SUCCESS":
        require(previous["success"] is True, "teacher success lacks a successful native control")
    elif status == "TIMEOUT":
        require(step == 1000 and previous["truncated"] is True and previous["success"] is False, "teacher timeout differs")
    else:
        require(status == "ACTION_OUT_OF_ENVELOPE" and refusal is not None, "teacher refusal is missing")
    return dict(teacher_controls=counts["control"], teacher_queries=counts["query"], teacher_last_control=step,
                teacher_final_dxy_m=previous["dxy_m"], teacher_final_abs_yaw_deg=abs(previous["yaw_deg"]),
                teacher_refusal=refusal)


def verify_cut(body, root, contract, cut):
    with np.load(io.BytesIO(body), allow_pickle=False) as packet:
        meta = json.loads(packet["metadata"].item())
        require((meta["schema"], meta["binding"], meta["step"], meta["horizon"], meta["query_rng"]) ==
                ("ab-b-so100-native-cut-v1", contract, cut["step"], 1000, root["teacher_query_seed"]),
                "native cut binding, clock or RNG differs")
        require(packet["pending"].shape == (0, 2) and meta["input_sha256"] == cut["observation_sha256"],
                "native cut observation or action queue differs")
        require(sha256(packet["mjdata"].tobytes()).hexdigest() == meta["native_sha256"]
                and sha256(np.ascontiguousarray(packet["integration"]).tobytes()).hexdigest() == cut["integration_sha256"],
                "native cut state bytes differ")


def analyze(spec, receipt, compact, members):
    contract = spec["contract_id"]
    require(receipt["contract_id"] == compact["contract_id"] == contract
            and compact["diagnostic_type"] == "student_state_correction", "diagnostic identity differs")
    raw = zlib.decompress(base64.b64decode(spec["reference_rows_zlib_base64"]))
    require(sha256(raw).hexdigest() == spec["reference_rows_sha256"], "frozen FTE reference differs")
    references = json.loads(raw)
    observed = {row["root_id"]: row for row in compact["episodes"]}
    roots = []
    for root in spec["roots"]:
        name = root["root_id"]
        reference = references[name]
        cut = reference["controls"][root["cut_after_executed_control"] - 1]
        row = observed.get(name)
        out = dict(root_id=name, cut_after_executed_control=cut["step"], cut_dxy_m=cut["dxy_m"],
                   cut_abs_yaw_deg=abs(cut["yaw_deg"]))
        if row is None:
            state = "TECHNICAL_UNKNOWN" if name in compact["started_uncommitted_roots"] else "NOT_RUN"
            roots.append(out | dict(fte_replay_status=state, teacher_status=state))
            continue
        require(json.loads(members[f"{name}_DIAGNOSTIC.json"]) == row, "diagnostic root record differs")
        out.update(fte_replay_status=row["fte_replay_status"], teacher_status=row["teacher_status"], failure=row["failure"])
        if row["fte_replay_status"] == "EXACT_ARCHIVED_REPLAY":
            trace = members[f"{name}_DIAGNOSTIC_TRACE.jsonl"]
            if row.get("trace_sha256") is not None:
                require(sha256(trace).hexdigest() == row["trace_sha256"], "diagnostic trace proof differs")
            rows = [json.loads(line) for line in trace.splitlines()]
            prefix = next(i for i, event in enumerate(rows) if event["kind"] == "terminal" and event["arm"] == "fte6")
            fte = rows[:prefix + 1]
            branches = [event for event in fte if event["kind"] == "branch"]
            require(rows[0] == reference["reset"] and fte[-1]["status"] == "TIMEOUT" and len(branches) == 1,
                    "FTE reset, restored branch or terminal differs")
            require([event for event in fte if event["kind"] == "control"] == reference["controls"], "FTE control replay differs")
            require({str(event["step"]): {field: event[field] for field in reference["queries"][str(event["step"])]}
                     for event in fte if event["kind"] == "query"} == reference["queries"], "FTE query replay differs")
            require(branches[0]["cut_sha256"] == row["cut_sha256"] == sha256(members[f"{name}_CUT.npz"]).hexdigest()
                    and branches[0]["input_sha256"] == cut["observation_sha256"], "FTE restored cut differs")
            verify_cut(members[f"{name}_CUT.npz"], root, contract, cut)
            out["native_cut_verified"] = True
            if row["teacher_status"] in {"SUCCESS", "TIMEOUT", "ACTION_OUT_OF_ENVELOPE"}:
                require(rows[prefix + 1] == (branches[0] | {"arm": "ddim25"}), "teacher and FTE did not share a cut")
                out.update(verify_teacher(rows[prefix + 2:], cut, spec["action_bounds_m"], row["teacher_status"],
                                          root["teacher_query_seed"]))
                out["teacher_query_rng_verified"] = True
                require(out["teacher_last_control"] == row["teacher_last_control"], "teacher last control differs")
        roots.append(out)

    counts = compact["counts"]
    require(all(name in spec["limits"] and 0 <= value <= spec["limits"][name] for name, value in counts.items()),
            "diagnostic attempted counters exceed frozen limits")
    known = {"SUCCESS", "TIMEOUT", "ACTION_OUT_OF_ENVELOPE"}
    if compact["pending"] is None and all(row["teacher_status"] in known for row in roots):
        require(counts["controls"] == 4000 + sum(row["teacher_controls"] for row in roots)
                and counts["teacher_queries"] == sum(row["teacher_queries"] for row in roots)
                and counts["physics_steps"] == 50 * counts["controls"]
                and counts["teacher_nfe"] == 25 * counts["teacher_queries"] + counts["teacher_preparation_nfe"]
                and counts["fte_queries"] == 668 and counts["teacher_preparation_nfe"] == 4
                and counts["captures"] == counts["resets"] == 4 and counts["restores"] == 8,
                "diagnostic complete-run accounting differs")
    return dict(contract_id=contract, compute=receipt["compute"], archive=receipt["uploaded"],
                status_counts=dict(Counter(row["teacher_status"] for row in roots)), roots=roots,
                attempted_counts=counts, pending=compact["pending"], failure=compact["failure"],
                elapsed_seconds=compact["elapsed_seconds"], scope="Post-hoc mechanism diagnosis on four opened training roots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = json.loads((args.runtime / "CONTRACT_FROZEN.json").read_bytes())
    shard = args.runtime / "shard_01"
    receipt = json.loads((shard / "ARCHIVE_ACCEPTANCE.json").read_bytes())
    body = (shard / "drive_relay/AB_B_B02A_RESULT.json").read_bytes()
    require(receipt["compact_result"] == {"sha256": sha256(body).hexdigest(), "bytes": len(body)}, "compact result proof differs")
    compact = json.loads(body)
    report = analyze(spec, receipt, compact, archive_members(receipt, compact))
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, allow_nan=False)
        destination.write("\n")
    print(json.dumps(report, indent=2))
