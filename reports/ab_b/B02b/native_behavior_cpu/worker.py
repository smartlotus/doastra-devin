"""Read-only, post-hoc CPU summaries of all frozen native calibration cells.

Derived body/site poses are archived observations, potentially at a different
integration phase from qpos. No native code or model is loaded or executed.
"""
from datetime import datetime, timezone
from hashlib import sha256
import gzip
import json
from pathlib import Path, PurePosixPath
import signal
import tarfile
import time

import numpy as np

ROBOT_NAMES = ("Base", "Rotation_Pitch", "Upper_Arm", "Lower_Arm", "Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw")
MAX_ARCHIVE_BYTES = 8 * 1024 * 1024


def require(value, message):
    if not value:
        raise ValueError(message)


def proof(body):
    return dict(bytes=len(body), sha256=sha256(body).hexdigest())


def is_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def pinned(body, pin):
    return proof(body) == {k: pin[k] for k in ("bytes", "sha256")}


def write(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def model_ids(mapping):
    for kind, count in (("body", "nbody"), ("geom", "ngeom"), ("site", "nsite")):
        require(type(mapping[count]) is int and mapping[count] > 0 and len(mapping[kind+"_names"]) == mapping[count], "model map size differs")
    for kind, count in (("geom", "ngeom"), ("site", "nsite")):
        ids = mapping[kind+"_bodyid"]
        require(len(ids) == mapping[count] and all(type(i) is int and 0 <= i < mapping["nbody"] for i in ids), "body address map differs")
    def unique(kind, name):
        names = mapping[kind+"_names"]
        require(names.count(name) == 1, "required actual name missing or ambiguous: "+name)
        return names.index(name)
    block, goal = unique("body", "T_block"), unique("body", "T_sign")
    bs, gs = unique("site", "T_block_anchor"), unique("site", "T_sign_anchor")
    require(mapping["site_bodyid"][bs] == block and mapping["site_bodyid"][gs] == goal, "actual block/goal anchor mapping differs")
    return dict(block=block, goal=goal, block_site=bs, goal_site=gs,
                robot=[unique("body", name) for name in ROBOT_NAMES],
                jaws=[unique("body", name) for name in ("Fixed_Jaw", "Moving_Jaw")])


def motion_series(points):
    displacement = np.linalg.norm(points-points[0], axis=1)*1000.
    increments = np.linalg.norm(np.diff(points, axis=0), axis=1)*1000.
    return dict(final_displacement_mm=float(displacement[-1]), max_displacement_mm=float(displacement.max()),
                sampled_path_mm=float(increments.sum())), displacement


def distance_summary(values):
    return dict(baseline_mm=float(values[0]), final_mm=float(values[-1]), best_mm=float(values.min()),
                first_best_step=int(np.argmin(values)), final_minus_baseline_mm=float(values[-1]-values[0]))


def contact_runs(mask):
    """Inclusive executed-control sample indices; reset is intentionally excluded."""
    runs = []
    for step, value in enumerate(mask, 1):
        if value:
            if runs and runs[-1][1] == step-1:
                runs[-1][1] = step
            else:
                runs.append([step, step])
    return runs


def episode_summary(row, records, mapping, trace):
    """Pure numeric core. Reject missing evidence; preserve every original status."""
    controls = row["controls"]
    require(type(controls) is int and 0 <= controls <= 1000, "invalid exposed control count")
    require(row["status"] in {"SUCCESS", "TIMEOUT", "ACTION_OUT_OF_ENVELOPE", "INELIGIBLE_INITIAL"}, "technical/unknown outcome is not an accepted policy cell")
    require(len(records) == controls+1 and [r["step"] for r in records] == list(range(controls+1)), "states must equal controls+1")
    ids = model_ids(mapping)
    states = [r for r in trace if r["kind"] in ("reset", "control")]
    require(len(states) == controls+1 and [r["step"] for r in states] == list(range(controls+1)), "trace reset/control inventory differs")
    terminal = [r for r in trace if r["kind"] == "terminal"]
    require(len(terminal) == 1 and trace[-1] == terminal[0] and terminal[0]["status"] == row["status"], "trace terminal differs")
    require(states[0]["physical_root_sha256"] == row["physical_root_sha256"] and is_hash(row["physical_root_sha256"]), "physical root link differs")
    contacts, positions, sites, times = [], [], [], []
    for i, (record, state) in enumerate(zip(records, states)):
        require(record["kind"] == state["kind"] == ("reset" if i == 0 else "control") and is_hash(record["before_state_sha256"])
                and record["before_state_sha256"] == record["after_state_sha256"] == state["integration_sha256"], "observer mutation or integration link differs")
        current = float(record["time"])
        require(np.isfinite(current) and (i == 0 or abs(current-times[-1]-.1) <= 1e-9), "archived native sample time differs")
        times.append(current)
        for key, shape in (("body_xpos", (mapping["nbody"], 3)), ("body_xquat", (mapping["nbody"], 4)),
                           ("site_xpos", (mapping["nsite"], 3)), ("qpos", (mapping["nq"],)), ("qvel", (mapping["nv"],))):
            array = np.asarray(record[key], dtype=np.float64)
            require(array.shape == shape and np.isfinite(array).all(), "missing/nonfinite physical array: "+key)
        require(np.allclose(np.linalg.norm(np.asarray(record["body_xquat"]), axis=1), 1., rtol=0., atol=1e-8), "invalid archived quaternion")
        positions.append(record["body_xpos"])
        sites.append(record["site_xpos"])
        count = 0
        for contact in record["contacts"]:
            a, b = contact["geom1"], contact["geom2"]
            require(type(a) is int and type(b) is int and 0 <= a < mapping["ngeom"] and 0 <= b < mapping["ngeom"], "contact geom id differs")
            require(np.isfinite(contact["dist"]) and np.asarray(contact["pos"]).shape == (3,)
                    and np.asarray(contact["frame"]).shape == (9,) and np.isfinite(contact["pos"]).all()
                    and np.isfinite(contact["frame"]).all(), "invalid contact sample")
            ba, bb = mapping["geom_bodyid"][a], mapping["geom_bodyid"][b]
            count += int((ba == ids["block"] and bb in ids["robot"]) or (bb == ids["block"] and ba in ids["robot"]))
        contacts.append(count)
    positions, sites = np.asarray(positions), np.asarray(sites)
    block = positions[:, ids["block"], :2]
    block_motion, block_displacement = motion_series(block)
    goal_distance = np.linalg.norm(sites[:, ids["block_site"], :2]-sites[:, ids["goal_site"], :2], axis=1)*1000.
    jaws, jaw_columns = {}, []
    for body in ids["jaws"]:
        name = mapping["body_names"][body]
        motion, displacement = motion_series(positions[:, body])
        planar, _ = motion_series(positions[:, body, :2])
        distance = np.linalg.norm(positions[:, body, :2]-block, axis=1)*1000.
        jaws[name] = dict(xyz_motion=motion, planar_motion=planar, body_origin_to_block_origin_xy=distance_summary(distance))
        jaw_columns.extend([displacement, distance])
    sampled = np.asarray(contacts[1:]) > 0
    runs = contact_runs(sampled)
    deltas = np.diff(goal_distance)
    associated = {}
    for name, mask in (("sampled_contact", sampled), ("no_sampled_contact", ~sampled)):
        selected = deltas[mask]
        associated[name] = dict(interval_count=len(selected), sum_goal_error_delta_mm=float(selected.sum()),
                                mean_goal_error_delta_mm=float(selected.mean()) if len(selected) else None)
    associated["alignment"] = "Interval(t-1,t) goal distance delta grouped by contact snapshot at executed control t; descriptive association only"
    associated["reconciled_final_minus_baseline_mm"] = float(deltas.sum())
    require(np.isclose(sum(associated[k]["sum_goal_error_delta_mm"] for k in ("sampled_contact", "no_sampled_contact")),
                       goal_distance[-1]-goal_distance[0], rtol=0., atol=1e-8), "descriptive interval sums do not reconcile")
    # Quantization is for compact descriptive timelines only; summaries above retain float64 precision.
    columns = [np.asarray(times), (block[:, 0]-block[0, 0])*1000., (block[:, 1]-block[0, 1])*1000.,
               block_displacement, goal_distance, *jaw_columns, np.asarray(contacts)]
    timeline = np.column_stack(columns)
    return dict(endpoint_id=row["endpoint_id"], evaluation_root_id=row["evaluation_root_id"], reset_seed=row["reset_seed"],
                physical_root_sha256=row["physical_root_sha256"], original_status=row["status"], controls=controls, states=len(records),
                original_queries=row["queries"], original_root_id=row.get("root_id"), block_planar_motion=block_motion,
                descriptive_goal_delta_by_postcontrol_contact=associated, goal_anchor_xy=distance_summary(goal_distance), jaws=jaws,
                sampled_robot_block_contact=dict(reset_pair_count=contacts[0], postcontrol_states=controls,
                    first_postcontrol_step=runs[0][0] if runs else None, postcontrol_count=int(sampled.sum()),
                    postcontrol_fraction=float(sampled.mean()) if controls else None, runs_inclusive=runs),
                timeline_columns=["time_seconds", "block_dx_mm", "block_dy_mm", "block_displacement_mm", "goal_anchor_xy_mm",
                                  "fixed_jaw_xyz_displacement_mm", "fixed_jaw_block_origin_xy_mm", "moving_jaw_xyz_displacement_mm",
                                  "moving_jaw_block_origin_xy_mm", "robot_block_contact_pair_count"],
                timeline_step_index="row index = reset0 / executed control1..N", timeline_round_decimal_places=6,
                timeline=np.round(timeline, 6).tolist(), read_only_integration_links=len(records),
                limitations="Archived derived body/site poses only; integration hash linkage does not establish same-phase alignment with raw qpos. Jaw/body origins are not surface clearance. Contacts are sampled post-control, not continuous collisions or force. No causal claim; timepoints are not independent physical roots.")


def load_archive(path, archive, guard):
    require(path.stat().st_size == archive["bytes"], "source archive size differs")
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            guard(); digest.update(chunk)
    require(digest.hexdigest() == archive["sha256"], "full source archive digest differs")
    expected = {m["path"]: m for m in archive["members"]}
    require(len(expected) == len(archive["members"]) and bool(expected), "source member inventory duplicates/empty")
    members = {}
    with tarfile.open(path, "r:") as tar:
        for member in tar:
            guard()
            name = PurePosixPath(member.name)
            require(member.isfile() and not name.is_absolute() and ".." not in name.parts
                    and member.name in expected and member.name not in members, "source inventory unsafe or differs")
            require(member.size == expected[member.name]["bytes"], "source member size differs")
            body = tar.extractfile(member).read()
            require(pinned(body, expected[member.name]), "source member full digest differs")
            members[member.name] = body
    require(set(members) == set(expected), "full source inventory required")
    return members


def checked_stream(members, name, compressed, raw_pin):
    body = members[name]
    require(pinned(body, compressed), "compressed evidence proof differs")
    raw = gzip.decompress(body)
    require(pinned(raw, raw_pin), "raw evidence proof differs")
    return [json.loads(line) for line in raw.splitlines()]


def run(spec, output, deadline, input_root="/kaggle/input"):
    def guard():
        if time.monotonic() >= deadline or (output/"STOP.json").exists():
            raise TimeoutError("native behavior CPU bounded boundary")
    sources = spec["archive_sources"]
    require(len(sources) == 4 and {s["shard"] for s in sources} == {1, 2, 3, 4}, "four genuine formal archives required")
    endpoints = {e["id"] for e in spec["endpoints"]}
    roots = {r["id"] for r in spec["evaluation_roots"]}
    paired = spec["expected_physical_roots"]
    require(len(endpoints) == 4 and len(roots) == len(paired) == len(set(paired.values())) == 6
            and set(paired) == roots and all(is_hash(v) for v in paired.values()), "six shared physical roots required")
    require({s["endpoint_id"] for s in sources} == endpoints and is_hash(spec["formal_contract_id"]), "four fixed endpoints required")
    rows, maps, source_proofs = [], {}, []
    for source in sorted(sources, key=lambda x: x["shard"]):
        guard()
        require(source["contract_id"] == spec["formal_contract_id"], "source formal contract differs")
        archive = source["archive"]
        require(Path(archive["name"]).name == archive["name"] and is_hash(archive["sha256"]), "source archive name/hash invalid")
        matches = [p for p in Path(input_root).rglob(archive["name"]) if p.is_file() and p.stat().st_size == archive["bytes"]]
        # Private kernel mounts may contain other contracts with the same conventional basename.
        exact = []
        for path in matches:
            guard()
            digest = sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024*1024), b""):
                    guard(); digest.update(chunk)
            if digest.hexdigest() == archive["sha256"]:
                exact.append(path)
        require(len(exact) == 1, "exact genuine source archive missing or ambiguous")
        members = load_archive(exact[0], archive, guard)
        detail = json.loads(members["SHARD_RESULT.json"])
        require(detail["contract_id"] == source["contract_id"] and detail["shard"] == source["shard"]
                and detail["mode"] == "formal" and detail["status"] == "COMPLETE"
                and detail["failure"] is detail["pending"] is None and detail["physical_roots"] == paired,
                "formal complete source identity differs")
        evaluations = detail["evaluations"]
        require(len(evaluations) == 6 and {r["evaluation_root_id"] for r in evaluations} == roots
                and all(r["endpoint_id"] == source["endpoint_id"] for r in evaluations), "all six original cells required")
        mapping = json.loads(members["PHYSICS_MODEL_MAP.json"])
        model_ids(mapping)
        maps[str(source["shard"])] = mapping
        for row in evaluations:
            guard()
            require(row["physical_root_sha256"] == paired[row["evaluation_root_id"]], "cell paired physical root differs")
            pin = row["observer"]
            records = checked_stream(members, pin["file"], pin["compressed"], dict(bytes=pin["raw_bytes"], sha256=pin["raw_sha256"]))
            trace = checked_stream(members, row["trace_file"], row["compressed_trace"], dict(bytes=row["trace_bytes"], sha256=row["trace_sha256"]))
            summary = episode_summary(row, records, mapping, trace)
            summary["source"] = dict(shard=source["shard"], archive_sha256=archive["sha256"],
                                     observer=pin, trace_file=row["trace_file"], compressed_trace=row["compressed_trace"],
                                     trace_raw=dict(bytes=row["trace_bytes"], sha256=row["trace_sha256"]))
            filename = f"EPISODE_{source['shard']:02d}_{len(rows)%6+1:02d}.json"
            write(output/filename, summary)
            rows.append({k: summary[k] for k in ("endpoint_id", "evaluation_root_id", "physical_root_sha256", "original_status", "controls", "states") } | dict(file=filename))
        source_proofs.append(dict(shard=source["shard"], endpoint_id=source["endpoint_id"], archive=archive))
        del members
    require(len(rows) == len({(r["endpoint_id"], r["evaluation_root_id"]) for r in rows}) == 24, "full24-cell coverage required")
    write(output/"SOURCE_MODEL_MAPS.json", maps)
    return dict(status="COMPLETE", rows=rows, source_archives=source_proofs, physical_units=6,
                original_cells=24, recorded_physical_states=sum(r["states"] for r in rows),
                original_primary_gate_unchanged=True, interpretation="Post-hoc descriptive all24-cell readout; initial parent-s1 already observed1/6 successes. No new roots, policy gain, causal effect or independent confirmation.")


def cloud_job(spec):
    started = time.monotonic()
    output = Path("/kaggle/working/NATIVE_BEHAVIOR_EVIDENCE")
    output.mkdir(exist_ok=False)
    def timeout(*_):
        raise TimeoutError("native behavior CPU active/finalization limit")
    stage, = spec["shards"]
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(stage["active_seconds"])
    failure = None
    try:
        require(datetime.now(timezone.utc) < datetime.fromisoformat(spec["latest_compute_start_utc"]), "CPU start window expired")
        require(all(spec[k] is False for k in ("enable_gpu", "enable_tpu", "enable_internet")), "offline CPU contract required")
        result = run(spec, output, started+stage["active_seconds"])
    except Exception as error:
        failure = dict(type=type(error).__name__, message=str(error))
        result = dict(status="INCOMPLETE", rows=[], partial_episode_files=sorted(p.name for p in output.glob("EPISODE_*.json")))
    finally:
        signal.alarm(60)
    result.update(contract_id=spec["contract_id"], shard=1, episodes=[], samples=[], pending=None, failure=failure,
                  automatic_replay=False, elapsed_seconds=time.monotonic()-started, gpu_enabled=False, model_forward_calls=0,
                  counts=dict(controls=0, physics_steps=0, teacher_queries=0, teacher_nfe=0, fte_queries=0, resets=0, optimizer_updates=0))
    write(output/"TERMINAL.json", result)
    files = sorted(p for p in output.iterdir() if p.is_file())
    members = [dict(path=p.name, **proof(p.read_bytes())) for p in files]
    cap = min(stage["archive_cap_bytes"], MAX_ARCHIVE_BYTES)
    estimated = sum(512+((m["bytes"]+511)//512)*512 for m in members)+10240
    if estimated > cap:
        # Preserve all generated evidence in the cloud working directory; never
        # silently omit timepoints and call the compact archive complete.
        result.update(status="INCOMPLETE", failure=dict(type="OutputCapExceeded", message="full all-step output exceeds frozen cap",
                      estimated_tar_bytes=estimated, cap_bytes=cap), unarchived_evidence=members)
        with (output/"TERMINAL.json").open("w", encoding="utf8") as stream:
            json.dump(result, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        files = [output/"TERMINAL.json"]
        members = [dict(path=p.name, **proof(p.read_bytes())) for p in files]
        require(sum(512+((m["bytes"]+511)//512)*512 for m in members)+10240 <= cap, "even explicit incomplete receipt exceeds frozen cap")
    archive = Path("/kaggle/working/AB_B_B02A_NATIVE.tar")
    with tarfile.open(archive, "x", format=tarfile.USTAR_FORMAT) as tar:
        for path in files:
            tar.add(path, arcname=path.name, recursive=False)
    require(archive.stat().st_size <= cap, "actual native behavior output cap")
    result["archive"] = dict(name=archive.name, **proof(archive.read_bytes()), members=members)
    write(Path("/kaggle/working/AB_B_B02A_RESULT.json"), result)
    signal.alarm(0)
