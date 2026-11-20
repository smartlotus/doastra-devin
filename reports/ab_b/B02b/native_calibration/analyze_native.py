"""Independent native calibration evidence primitives; no execution/provider writes.

The matrix CLI works on a frozen roster and committed outcomes. Cloud adapters
must bind the actual frozen producer schema before an archive can be accepted.
"""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import analyze_formal as audit
sys.path.insert(0,str(HERE.parent / "supervision_readout"))
import analyze_readout as readout

require = audit.require
read = readout.read
VALID_FAILURES = {"TIMEOUT","ACTION_OUT_OF_ENVELOPE"}
UNKNOWN = {"TECHNICAL_UNKNOWN","NOT_RUN","INELIGIBLE_INITIAL"}
SEEDS = (954111001,954111002)
COUNT_KEYS = {"controls","physics_steps","teacher_queries","teacher_nfe","fte_queries",
              "native_policy_queries","resets","optimizer_updates"}


def frozen_digest(spec):
    raw = json.dumps({k:v for k,v in spec.items() if k != "contract_id"},sort_keys=True,separators=(",",":")).encode()
    require(sha256(raw).hexdigest() == spec["contract_id"],"frozen native contract digest differs")


def outcomes(status):
    if status == "SUCCESS":
        return 1,1
    if status in VALID_FAILURES:
        return 0,0
    require(status in UNKNOWN,"unrecognized native outcome "+str(status))
    return 0,1


def paired_gate(models, roots, rows):
    """Worst-case bounds on 24 fixed cells; six shared roots, not12 replicates.

    Core model ABI: id/seed/variant, variant is parent or lower_rate.
    Core outcome ABI: endpoint_id/evaluation_root_id/status.
    Missing cells are NOT_RUN, never filled as failures or replaced.
    """
    require(len(models) == 4 and len({m["id"] for m in models}) == 4
            and {(m["seed"],m["variant"]) for m in models} == {(s,v) for s in SEEDS for v in ("parent","lower_rate")},
            "four exact original-seed parent/lower-rate models required")
    root_ids = [r["id"] for r in roots]
    require(len(root_ids) == len(set(root_ids)) == 6,"six shared planned root units required")
    planned = {(m["id"],r) for m in models for r in root_ids}
    observed = {}
    for row in rows:
        cell = row["endpoint_id"],row["evaluation_root_id"]
        require(cell in planned and cell not in observed,"unplanned or duplicate native cell")
        outcomes(row["status"])
        observed[cell] = row["status"]
    model_for = {(m["seed"],m["variant"]):m["id"] for m in models}
    per_seed = {}
    root_effect_bounds = {rid:[] for rid in root_ids}
    unresolved = False
    all_gain = True
    all_floor = True
    for seed in SEEDS:
        parent,candidate = (model_for[seed,v] for v in ("parent","lower_rate"))
        low,high,success_low,success_high,wins,losses,ties,unknown_pairs = 0,0,0,0,0,0,0,0
        cells = []
        for rid in root_ids:
            parent_status = observed.get((parent,rid),"NOT_RUN")
            candidate_status = observed.get((candidate,rid),"NOT_RUN")
            p0,p1 = outcomes(parent_status)
            c0,c1 = outcomes(candidate_status)
            lower,upper = c0-p1,c1-p0
            low += lower
            high += upper
            success_low += c0
            success_high += c1
            if p0 == p1 and c0 == c1:
                wins += int(c0 > p0)
                losses += int(c0 < p0)
                ties += int(c0 == p0)
            else:
                unknown_pairs += 1
            cells.append(dict(root_id=rid,parent=parent_status,lower_rate=candidate_status,
                              paired_effect_lower=lower,paired_effect_upper=upper))
            root_effect_bounds[rid].append((lower,upper))
        gain = "YES" if low > 0 else "NO" if high <= 0 else "UNRESOLVED"
        floor = "YES" if success_low >= 3 else "NO" if success_high < 3 else "UNRESOLVED"
        unresolved |= gain == "UNRESOLVED" or floor == "UNRESOLVED"
        all_gain &= gain == "YES"
        all_floor &= floor == "YES"
        per_seed[str(seed)] = dict(planned_pairs=6,wins=wins,losses=losses,ties=ties,unknown_pairs=unknown_pairs,
            paired_success_difference_lower=low/6,paired_success_difference_upper=high/6,
            candidate_successes_lower=success_low,candidate_successes_upper=success_high,candidate_denominator=6,
            positive_gain=gain,candidate_floor_3_of_6=floor,cells=cells)
    if unresolved:
        decision = "INCOMPLETE_OR_INELIGIBLE"
    elif all_gain and all_floor:
        decision = "NATIVE_CALIBRATION_DEVELOPMENT_GAIN"
    elif all_gain:
        decision = "LOCAL_GAIN_BELOW_BASELINE_FLOOR"
    else:
        decision = "NO_TWO_SEED_NATIVE_GAIN"
    return dict(decision=decision,per_seed=per_seed,planned_episodes=24,observed_cells=len(observed),
        missing_cells=[dict(endpoint_id=e,evaluation_root_id=r,status="NOT_RUN") for e,r in sorted(planned-observed.keys())],
        physical_root_units=6,repeated_training_seeds=2,
        equal_seed_weight_effect_lower=sum(r["paired_success_difference_lower"] for r in per_seed.values())/2,
        equal_seed_weight_effect_upper=sum(r["paired_success_difference_upper"] for r in per_seed.values())/2,
        per_shared_root_effect_bounds={rid:dict(lower=sum(p[0] for p in pairs)/2,upper=sum(p[1] for p in pairs)/2)
                                       for rid,pairs in root_effect_bounds.items()},
        limitation="Combined additional-dose/lower-rate baseline calibration on six shared development roots. No pure learning-rate causal effect,12-root replication, precise5pp estimate or method novelty claim.")


def verify_physical_roots(registry, roots, forbidden, episode_rows, expected=None):
    wanted = {r["id"]:r["reset_seed"] for r in roots}
    require(len(wanted) == len(roots) == 6 and set(registry) <= set(wanted)
            and len(set(registry.values())) == len(registry)
            and all(audit.is_hash(v) for v in registry.values())
            and not (set(registry.values()) & set(forbidden)),"fresh physical root registry differs")
    if expected is not None:
        require(registry == expected,"successor differs from accepted first-shard physical roots")
    for row in episode_rows:
        rid = row["evaluation_root_id"]
        require(rid in wanted and row["reset_seed"] == wanted[rid],"reset-seed binding differs")
        physical = row.get("physical_root_sha256")
        if physical is not None:
            require(physical == registry.get(rid) and physical not in forbidden,"shared physical pairing differs")
        elif row["status"] not in ("TECHNICAL_UNKNOWN","NOT_RUN"):
            raise ValueError("valid/initial-success native outcome lacks actual physical root")
    return dict(registered_physical_roots=len(registry),forbidden_physical_roots=len(set(forbidden)),
                shared_across_seed_arms=True,historical_unknown_deduplication_limit_retained=True)


def bounded_ledger(counts, limits, ledger, contract_id, attempted_rows):
    require(set(counts) == set(limits) == COUNT_KEYS
            and all(type(v) is int and 0 <= v <= limits[k] for k,v in counts.items())
            and counts["teacher_queries"] == counts["teacher_nfe"] == counts["optimizer_updates"] == 0
            and counts["physics_steps"] == counts["controls"]*50,
            "native attempt ledger inventory, bounds or scientific scope differs")
    require(ledger["contract_id"] == contract_id and ledger["counts"] == counts,"archived native ledger differs")
    actual = Counter()
    for row in attempted_rows:
        attempts = row["attempts"]
        require(set(attempts) == COUNT_KEYS and all(type(v) is int and v >= 0 for v in attempts.values())
                and attempts["physics_steps"] == attempts["controls"]*50
                and attempts["teacher_queries"] == attempts["teacher_nfe"] == attempts["optimizer_updates"] == 0,
                "unit reservation counters differ")
        actual.update(attempts)
    require(all(actual[k] <= counts[k] for k in COUNT_KEYS),"committed native work exceeds reserved attempts")
    return dict(reserved=counts,committed_units=dict(actual),pending=ledger.get("pending"),
                unallocated_reservations={k:counts[k]-actual[k] for k in COUNT_KEYS})


def checked_gzip(members, row, compressed_key, name_key, raw_bytes_key, raw_sha_key):
    name = row[name_key]
    require(PurePosixPath(name).name == name and "\\" not in name and name in members
            and audit.pinned(members[name],row[compressed_key]),"compressed trace secondary pin differs")
    raw = gzip.decompress(members[name])
    require(audit.proof(raw) == dict(bytes=row[raw_bytes_key],sha256=row[raw_sha_key]),"uncompressed trace secondary pin differs")
    return raw


def episode_trace(members, row, bounds, horizon):
    raw = checked_gzip(members,row,"compressed_trace","trace_file","trace_bytes","trace_sha256")
    observed = audit.trace_summary(raw,bounds,horizon,row)
    # Initial success is explicitly ineligible, never a counted native win.
    outcomes(observed["status"])
    return observed


def observer_records(body, mapping, controls):
    """Validate independent physical observations without treating time as motion.

    Final producer key adaptation is intentionally separate from this numeric
    core. Each normalized record has step/time and before/after state SHA.
    """
    records = [json.loads(line) for line in body.splitlines()]
    require(len(records) == controls+1 and [r["step"] for r in records] == list(range(controls+1)),
            "observer sample/control inventory differs")
    shapes = dict(qpos=(mapping["nq"],),qvel=(mapping["nv"],),body_xpos=(mapping["nbody"],3),
                  body_xquat=(mapping["nbody"],4),site_xpos=(mapping["nsite"],3))
    positions = []
    for i,row in enumerate(records):
        require(row["kind"] == ("reset" if i == 0 else "control")
                and audit.is_hash(row["before_state_sha256"])
                and row["before_state_sha256"] == row["after_state_sha256"]
                and math.isfinite(row["time"]),"observer mutation or phase identity differs")
        if i:
            require(math.isclose(row["time"]-records[i-1]["time"],.1,rel_tol=0,abs_tol=1e-9),
                    "observer native integration time differs")
        for key,shape in shapes.items():
            value = np.asarray(row[key],dtype=np.float64)
            require(value.shape == shape and np.isfinite(value).all(),"observer physical array differs: "+key)
        for contact in row["contacts"]:
            require(type(contact["geom1"]) is int and type(contact["geom2"]) is int
                    and 0 <= contact["geom1"] < mapping["ngeom"] and 0 <= contact["geom2"] < mapping["ngeom"]
                    and math.isfinite(contact["dist"])
                    and np.asarray(contact["pos"]).shape == (3,) and np.isfinite(contact["pos"]).all()
                    and np.asarray(contact["frame"]).shape == (9,) and np.isfinite(contact["frame"]).all(),
                    "observer contact geometry differs")
        positions.append(np.asarray(row["qpos"],dtype=np.float64))
    changes = [float(np.max(np.abs(b-a))) if len(a) else 0. for a,b in zip(positions,positions[1:])]
    return dict(samples=len(records),controls=controls,read_only_checks=len(records),
                maximum_per_control_qpos_delta=max(changes,default=0.),
                controls_with_nonzero_qpos_motion=sum(v > 0 for v in changes),
                time_field_excluded_from_motion_evidence=True)


def sentinel_branches(first, second):
    require(first["observer_enabled"] is False and second["observer_enabled"] is True
            and first["status"] == second["status"] == "COMPLETE"
            and first["physical_root_sha256"] == second["physical_root_sha256"]
            and audit.is_hash(first["physical_root_sha256"]),"sentinel off/on root or status differs")
    for branch in (first,second):
        require(len(branch["steps"]) == 12 and [s["step"] for s in branch["steps"]] == list(range(1,13)),
                "sentinel must retain exactly12 actual controls")
        for step in branch["steps"]:
            action = np.asarray(step["action"],dtype=np.float32)
            require(action.shape == (2,) and np.isfinite(action).all()
                    and all(audit.is_hash(step[k]) for k in ("observation_sha256","integration_sha256")),
                    "sentinel action/observation/integration evidence differs")
    require(first["steps"] == second["steps"],"observer changes deterministic sentinel execution")
    return dict(branches=2,controls_per_branch=12,exact_actions_observations_integration=True)


def fit_receipts(rows, models, indices):
    planned = {m["id"]:m for m in models}
    require(len(rows) == len(planned) == 4 and {r["endpoint_id"] for r in rows} == set(planned),
            "four full historical fit receipts required")
    for row in rows:
        expected = planned[row["endpoint_id"]]
        audit.check_fit(row["fit"],indices)
        require(readout.no_elapsed(row["fit"]) == readout.no_elapsed(expected["final_fit"]),
                "loaded model full945/223 prediction identity differs")
    return dict(models=4,train_windows=945,diagnostic_windows=223,batch_size=16,exact_prediction_sha=True)


def batch1_parity(rows, model_ids):
    require(len(rows) == len(model_ids) == 4 and {r["endpoint_id"] for r in rows} == set(model_ids),
            "four independent batch1 serving parity receipts required")
    for row in rows:
        require(row["batch_size"] == 1 and row["source"] == "historical_frames"
                and audit.is_hash(row["cached_action_sha256"])
                and row["cached_action_sha256"] == row["serving_action_sha256"]
                and row["max_abs_action_difference_m"] == 0.,
                "batch1 cached/image-joint serving differs; batch16 parity cannot substitute")
    return dict(models=4,batch_size=1,exact=True)


def qualification_prefixes(rows, model_ids):
    require(len(rows) == len(model_ids) == 4 and {r["endpoint_id"] for r in rows} == set(model_ids),
            "four loader/policy prefixes required")
    for row in rows:
        require(type(row["controls"]) is int and 0 <= row["controls"] <= 12,"policy prefix control cap differs")
        require(row["classification"] in ("POLICY_OUTCOME","ERROR"),"prefix outcome/error classification missing")
        if row["classification"] == "POLICY_OUTCOME":
            require(row["status"] in {"SUCCESS","ACTION_OUT_OF_ENVELOPE","PREFIX_LIMIT","INELIGIBLE_INITIAL"}
                    and row.get("error") is None,"known policy outcome confused with loader/simulation error")
        else:
            require(row["status"] == "TECHNICAL_UNKNOWN" and row.get("error") is not None,
                    "technical prefix error silently converted to policy outcome")
    return dict(models=4,policy_outcomes=sum(r["classification"] == "POLICY_OUTCOME" for r in rows),
                technical_errors=sum(r["classification"] == "ERROR" for r in rows),
                qualification_eligible=all(r["classification"] == "POLICY_OUTCOME" for r in rows))


def accepted_archive(runtime,spec,stage,remote_dir,notebook_checker=None):
    """Reconcile full accepted publication chain before bounded RAM extraction."""
    frozen_digest(spec)
    folder = runtime / f"shard_{stage['id']:02d}"
    accepted = read(folder / "ARCHIVE_ACCEPTANCE.json")
    receipt_body = (folder / "drive_relay/TRANSFER_RECEIPT.json").read_bytes()
    compact_body = (folder / "drive_relay/AB_B_B02A_RESULT.json").read_bytes()
    receipt,compact = json.loads(receipt_body),json.loads(compact_body)
    upload,compute,archive = accepted["uploaded"],accepted["compute"],compact["archive"]
    saved = read(folder / "SAVE_RESPONSE.json")
    require(accepted["status"] == "B02A_SHARD_ARCHIVED" and accepted["contract_id"] == compact["contract_id"] == spec["contract_id"]
            and accepted["shard"] == compact["shard"] == stage["id"]
            and accepted["provider_readback"] == receipt["status"] == upload["provider_readback"] == "FULL_BYTE_SHA256_PASS"
            and audit.pinned(receipt_body,accepted["publication"]) and audit.pinned(compact_body,accepted["compact_result"])
            and receipt["compute"] == compute and receipt["uploaded"] == upload
            and all(upload[k] == archive[k] for k in ("bytes","sha256"))
            and PurePosixPath(upload["name"]).name == upload["name"] and "\\" not in upload["name"],"native archive chain differs")
    require(compute["kernel_id"] == saved["kernelId"] and compute["version"] == saved["versionNumber"] == 1
            and compute["ref"] == stage.get("cloud_ref",spec["cloud_ref"])
            and saved["ref"] == "/code/"+compute["ref"]
            and compute["provider_status"] == "COMPLETE" and compute["automatic_replay"] is False,
            "exact native Save identity differs")
    pins = (notebook_checker or readout.notebook_proof)(folder,compute,spec,stage)
    with subprocess.Popen(["rclone","cat","--contimeout","15s","--timeout","60s","--retries","1",
                           f"{remote_dir.rstrip('/')}/{upload['name']}"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as process:
        try:
            members = audit.archive_members(process.stdout,archive,stage["archive_cap_bytes"])
            require(process.wait() == 0,"native Drive RAM stream failed")
        finally:
            if process.poll() is None:
                process.kill()
    terminal = {k:v for k,v in compact.items() if k != "archive"}
    require(json.loads(members["TERMINAL.json"]) == terminal,"native archived terminal differs")
    return compact,members,dict(compute=compute,archive=dict(bytes=archive["bytes"], sha256=archive["sha256"], members=len(archive["members"])),
        drive_file_id=upload["file_id"],embedded_sources_sha256=pins,compact_proof=audit.proof(compact_body))


def physical_stream(members, pin, mapping, controls):
    require(pin["file"] in members and audit.pinned(members[pin["file"]], pin["compressed"]),
            "observer compressed stream pin differs")
    raw = gzip.decompress(members[pin["file"]])
    require(audit.proof(raw) == dict(bytes=pin["raw_bytes"], sha256=pin["raw_sha256"]),
            "observer raw stream pin differs")
    return observer_records(raw, mapping, controls), [json.loads(line) for line in raw.splitlines()]


def qualification_data(spec, stage, compact, members, manifest):
    """Root adapter for the producer; the department supplied the numeric core.

    No claim of independently executed review is attached to this adapter.
    Exact input checkpoint bytes were already audited in their source stages.
    """
    import torch
    require(spec["mode"] == "qualification" and stage["id"] == 1
            and compact["status"] == "NATIVE_LOADER_OBSERVER_QUALIFICATION_PASS"
            and compact["failure"] is None and compact["pending"] is None,
            "native rehearsal is not fully qualified")
    require(0 <= compact["elapsed_seconds"] <= stage["active_seconds"], "native rehearsal active cap exceeded")
    pin = compact["matrix_detail"]
    require(pin["path"] == "SHARD_RESULT.json" and audit.pinned(members[pin["path"]], pin),
            "rehearsal detail pin differs")
    detail = json.loads(members[pin["path"]])
    for key in ("contract_id", "shard", "mode", "status", "counts", "pending", "failure", "models", "fits", "parities", "prefixes", "sentinels"):
        require(detail[key] == compact[key], "rehearsal compact/detail differs: "+key)
    require(detail["evaluations"] == [] and detail["physical_roots"] == {}, "qualification opened formal development roots")
    models = [m for source in spec["models_manifest"]["sources"] for m in source["models"]]
    wanted = {m["id"]: m for m in models}
    require(len(models) == len(wanted) == len(compact["models"]) == 4
            and {m["endpoint_id"] for m in compact["models"]} == set(wanted),
            "loaded checkpoint roster differs")
    for row in compact["models"]:
        model = wanted[row["endpoint_id"]] if "endpoint_id" in row else None
        require(model is not None and row["checkpoint_schema"] == model["checkpoint_schema"]
                and row["binding"] == model["expected_binding"] and row["frozen_fingerprint"] == model["frozen_fingerprint"]
                and row["optimizer_updates"] == 0, "loader source receipt differs")
        body = members[row["checkpoint"]["path"]]
        require(audit.pinned(body, row["checkpoint"]) and audit.pinned(body, model["checkpoint"]),
                "retained input checkpoint bytes differ")
        payload = torch.load(io.BytesIO(body), map_location="cpu", weights_only=False)
        require(payload["schema"] == model["checkpoint_schema"] and payload["binding"] == model["expected_binding"]
                and payload["frozen_fingerprint"] == model["frozen_fingerprint"], "archived payload identity differs")
        if model["role"] == "parent":
            require(payload["step"] == 1000 and payload["presentations"] == 16000, "original parent dose differs")
        else:
            require(payload["step"] == payload["child_step"] == 500 and payload["cumulative_step"] == 1500
                    and payload["presentations"] == 24000 and payload["additional_presentations"] == 8000,
                    "fixed child dose differs")
    extracted = json.loads(members["FEATURE_EXTRACTION.json"])
    expected = spec["expected_feature_extraction"]
    require(all(extracted[k] == expected[k] for k in ("tensor_shapes", "tensor_sha256", "train_windows", "diagnostic_windows",
                "learner_fields", "teacher_queries", "new_controls")) and
            sha256(json.dumps(list(zip(extracted["roots"], extracted["anchors"])), separators=(",", ":")).encode()).hexdigest()
            == expected["roots_anchors_sha256"], "feature extraction pins differ")
    partitions = [r["partition"] for r in manifest["episodes"] for _ in range(r["h6_windows"])]
    indices = {name: np.asarray([i for i,p in enumerate(partitions) if p == name], dtype=np.int64)
               for name in ("train", "validation")}
    require([len(indices[k]) for k in ("train", "validation")] == [945,223], "historical partition count differs")
    fits = fit_receipts(compact["fits"], models, indices)
    parities = batch1_parity(compact["parities"], wanted)
    sentinels = sentinel_branches(*compact["sentinels"])
    prefixes = qualification_prefixes(compact["prefixes"], wanted)
    require(prefixes["qualification_eligible"], "native prefix has technical errors")
    mapping = json.loads(members["PHYSICS_MODEL_MAP.json"])
    for kind,n in (("body", "nbody"), ("joint", "njnt"), ("geom", "ngeom"), ("site", "nsite")):
        require(len(mapping[kind+"_names"]) == mapping[n], "model name/address mapping differs")
    require(len(mapping["jnt_qposadr"]) == len(mapping["jnt_dofadr"]) == mapping["njnt"]
            and len(mapping["geom_bodyid"]) == mapping["ngeom"] and len(mapping["site_bodyid"]) == mapping["nsite"],
            "model joint/geometry address map differs")
    physical = []
    for branch in [*compact["sentinels"], *compact["prefixes"]]:
        require(branch["physical_root_sha256"] == spec["engineering_physical_root_sha256"], "new or mismatched engineering root")
        if "observer" in branch:
            summary, records = physical_stream(members, branch["observer"], mapping, branch["controls"])
            steps = [s for s in branch["steps"] if s.get("kind", "control") == "control"]
            require(len(steps) == branch["controls"] and all(s["integration_sha256"] == r["after_state_sha256"]
                    for s,r in zip(steps, records[1:])), "observer/actual-control integration link differs")
            physical.append(summary)
    counts = compact["counts"]
    ledger = bounded_ledger(counts, stage["limits"], json.loads(members["LEDGER.json"]), spec["contract_id"],
                            [*compact["sentinels"], *compact["prefixes"]])
    require(ledger["unallocated_reservations"] == {k: 4 if k == "fte_queries" else 0 for k in COUNT_KEYS}
            and counts["resets"] == 6 and counts["fte_queries"] == counts["native_policy_queries"]+4,
            "native/parity work is not exactly reconciled")
    return dict(status="NATIVE_REHEARSAL_ARCHIVE_PASS", contract_id=spec["contract_id"], counts=counts,
                elapsed_seconds=compact["elapsed_seconds"], checkpoints=4, fits=fits, parities=parities,
                sentinels=sentinels, prefixes=prefixes, physical_streams=physical,
                engineering_physical_root_sha256=spec["engineering_physical_root_sha256"],
                audit_execution="Department numeric core; Root completed adapter, fixtures and actual archive audit after department service limit.",
                limitation="Loader/observer execution qualification only; no new development roots, native calibration gain, method benefit or live Windows-to-cloud STOP qualification.")


def run_qualification(runtime, manifest_path, remote_dir):
    spec = read(runtime / "CONTRACT_FROZEN.json")
    body = manifest_path.read_bytes()
    require(sha256(body).hexdigest() == spec["input_manifest_sha256"], "actual historical manifest pin differs")
    stage, = spec["shards"]
    compact, members, provenance = accepted_archive(runtime, spec, stage, remote_dir)
    result = qualification_data(spec, stage, compact, members, json.loads(body))
    return dict(result, archive=provenance, contract_proof=audit.proof((runtime / "CONTRACT_FROZEN.json").read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix",type=Path,help="Matrix JSON or actual qualification runtime with --manifest")
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--remote-dir", default="gdrive:doastra-ab-b-20261110")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.manifest:
        result = run_qualification(args.matrix, args.manifest, args.remote_dir)
    else:
        matrix = read(args.matrix)
        result = paired_gate(matrix["models"],matrix["roots"],matrix["rows"])
    if args.output:
        with args.output.open("x", encoding="utf8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(result,indent=2,allow_nan=False))
