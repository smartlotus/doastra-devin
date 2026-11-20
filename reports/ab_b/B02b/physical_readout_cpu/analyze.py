"""Separate RAM-stream verification of body-specific old-prefix measurements."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"motion_readout_cpu"))
import analyze_cpu as source_audit

audit,require,read = source_audit.audit,source_audit.require,source_audit.read


def verify_branch(row,original,members,mapping):
    pin = original["observer"]
    body = members[pin["file"]]
    raw = gzip.decompress(body)
    require(audit.pinned(body,pin["compressed"]) and audit.proof(raw) == dict(bytes=pin["raw_bytes"],sha256=pin["raw_sha256"]),
            "actual source physical stream differs")
    records = [json.loads(line) for line in raw.splitlines()]
    require(len(records) == 13 and [r["step"] for r in records] == list(range(13))
            and original["controls"] == 12 and row["original_policy_status"] == original["status"]
            and row["physical_root_sha256"] == original["physical_root_sha256"],"all original prefix states/outcome required")
    steps = [s for s in original["steps"] if s.get("kind","control") == "control"]
    require(len(steps) == 12 and all(s["integration_sha256"] == r["after_state_sha256"] for s,r in zip(steps,records[1:]))
            and all(r["before_state_sha256"] == r["after_state_sha256"] for r in records),"original state/control links or mutation differs")
    positions = np.array([r["body_xpos"] for r in records],dtype=np.float64)
    quats = np.array([r["body_xquat"] for r in records],dtype=np.float64)
    for b,name in enumerate(mapping["body_names"]):
        p = positions[:,b]
        total = np.sqrt(np.square(p[1:]-p[:-1]).sum(axis=1)).sum()*1000.
        distances = np.sqrt(np.square(p-p[0]).sum(axis=1))*1000.
        q = quats[:,b]
        angles = np.rad2deg(2*np.arccos(np.clip(np.abs(np.einsum("ij,j->i",q,q[0])),-1,1)))
        expected = dict(name=name,initial_xyz_m=p[0].tolist(),final_xyz_m=p[-1].tolist(),
            max_translation_from_reset_mm=float(distances.max()),final_translation_from_reset_mm=float(distances[-1]),
            sampled_path_length_mm=float(total),max_orientation_change_deg=float(angles.max()))
        actual = row["body_motion"][str(b)]
        require(set(actual) == set(expected) and all(actual[k] == v if not isinstance(v,float) else
                np.isclose(actual[k],v,rtol=1e-12,atol=1e-10) for k,v in expected.items()),"per-body raw motion recomputation differs")
    names = mapping["body_names"]
    block,goal = names.index("T_block"),names.index("T_sign")
    robot = {names.index(n) for n in ("Base","Rotation_Pitch","Upper_Arm","Lower_Arm","Wrist_Pitch_Roll","Fixed_Jaw","Moving_Jaw")}
    require(row["block_body_id"] == block and row["goal_body_id"] == goal and row["robot_body_ids"] == sorted(robot),
            "block/goal/robot mapping differs")
    site_b,site_g = mapping["site_names"].index("T_block_anchor"),mapping["site_names"].index("T_sign_anchor")
    sampled_robot,sampled_all,dxy = 0,0,[]
    for record,sample in zip(records,row["samples"]):
        pairs = []
        for c in record["contacts"]:
            a,b = (mapping["geom_bodyid"][c[key]] for key in ("geom1","geom2"))
            if block not in (a,b):
                continue
            other = b if a == block else a
            pairs.append(dict(geom1=c["geom1"],geom2=c["geom2"],geom1_name=mapping["geom_names"][c["geom1"]],
                geom2_name=mapping["geom_names"][c["geom2"]],other_body_id=other,other_body_name=names[other],
                other_is_robot=other in robot,dist_m=c["dist"]))
        sampled_robot += any(p["other_is_robot"] for p in pairs)
        sampled_all += bool(pairs)
        sites = np.asarray(record["site_xpos"])
        distance = float(np.sqrt(np.square(sites[site_b,:2]-sites[site_g,:2]).sum())*1000.)
        require(sample["step"] == record["step"] and sample["time_seconds"] == record["time"]
                and sample["block_contacts"] == pairs and np.isclose(sample["block_goal_anchor_xy_distance_mm"],distance,rtol=1e-12,atol=1e-10),
                "sampled contact/anchor-distance recomputation differs")
        dxy.append(distance)
    require(row["sampled_block_robot_contact_states"] == sampled_robot and row["sampled_block_contact_states"] == sampled_all
            and all(np.isclose(row[key],value,rtol=1e-12,atol=1e-10) for key,value in
                    (("block_initial_goal_xy_distance_mm",dxy[0]),("block_final_goal_xy_distance_mm",dxy[-1]),("block_best_goal_xy_distance_mm",min(dxy)))),
            "block goal/contact totals differ")
    qpos = np.asarray([r["qpos"] for r in records],dtype=np.float64)
    joint = mapping["jnt_bodyid"].index(block)
    require(mapping["jnt_type"][joint] == 0,"object must have actual free-joint address")
    address = mapping["jnt_qposadr"][joint]
    offset = float(np.linalg.norm(qpos[:,address:address+3]-positions[:,block],axis=1).max()*1000.)
    return dict(id=row["id"],block_max_translation_mm=row["body_motion"][str(block)]["max_translation_from_reset_mm"],
        block_sampled_path_mm=row["body_motion"][str(block)]["sampled_path_length_mm"],
        block_orientation_change_deg=row["body_motion"][str(block)]["max_orientation_change_deg"],
        jaw_max_translation_mm=max(row["body_motion"][str(names.index(n))]["max_translation_from_reset_mm"] for n in ("Fixed_Jaw","Moving_Jaw")),
        initial_goal_xy_mm=dxy[0],final_goal_xy_mm=dxy[-1],sampled_robot_contact_states=int(sampled_robot),
        sampled_all_block_contact_states=int(sampled_all),max_free_qpos_vs_derived_body_position_difference_mm=offset,
        original_policy_status=original["status"])


def run(runtime,root,remote_dir):
    native = source_audit.native
    spec = read(runtime/"CONTRACT_FROZEN.json")
    stage, = spec["shards"]
    compact,members,provenance = native.accepted_archive(runtime,spec,stage,remote_dir,source_audit.notebook_check)
    require(compact["status"] == "COMPLETE" and compact["failure"] is compact["pending"] is None
            and compact["gpu_enabled"] is False and compact["model_forward_calls"] == 0
            and all(v == 0 for v in compact["counts"].values()) and compact["elapsed_seconds"] <= stage["active_seconds"],
            "physical CPU result incomplete or outside its frozen scope")
    old = root/".runtime/ab_b_local_20261110/native_calibration_qualification_001"
    paths = [old/p for p in ("CONTRACT_FROZEN.json","shard_01/ARCHIVE_ACCEPTANCE.json","shard_01/drive_relay/AB_B_B02A_RESULT.json")]
    source = spec["source"]
    require(all(audit.pinned(path.read_bytes(),source[key]) for path,key in zip(paths,("frozen","acceptance","compact"))),
            "actual old engineering source compact identity differs")
    accepted,old_compact = read(paths[1]),read(paths[2])
    old_members = source_audit.stream_archive(source["archive"],accepted["uploaded"],remote_dir,32*1024**2)
    original = json.loads(old_members["SHARD_RESULT.json"])
    mapping = json.loads(old_members["PHYSICS_MODEL_MAP.json"])
    require(json.loads(members["SOURCE_MODEL_MAP.json"]) == mapping,"original body/joint/geom address map differs")
    branches = [("sentinel_observer_on",original["sentinels"][1])]+[(r["endpoint_id"],r) for r in original["prefixes"]]
    require([r["id"] for r in compact["branches"]] == [name for name,_ in branches] and compact["recorded_physical_states"] == 65,
            "all five original physical branches/65states required")
    summaries = [verify_branch(row,old_row,old_members,mapping) for row,(_,old_row) in zip(compact["branches"],branches)]
    return dict(status="PHYSICAL_CPU_ARCHIVE_AUDIT_PASS",contract_id=spec["contract_id"],archive=provenance,
        elapsed_seconds=compact["elapsed_seconds"],branches=summaries,physical_root_sha256=spec["engineering_physical_root_sha256"],
        counts=compact["counts"],body_mapping=spec["source"]["archive"]["sha256"],
        audit_execution="Root independently recomputed raw motions/contacts from original archive; no independent department execution claimed.",
        limitation="One old engineering root and12controls per branch;post-control sampled contacts without forces,not full-episode policy learning or causal/native calibration benefit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime",type=Path)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--remote-dir",default="gdrive:doastra-ab-b-20261110")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = run(args.runtime,args.root,args.remote_dir)
    with args.output.open("x",encoding="utf8") as out:
        json.dump(result,out,indent=2,allow_nan=False);out.write("\n")
    print(json.dumps(result,indent=2))
