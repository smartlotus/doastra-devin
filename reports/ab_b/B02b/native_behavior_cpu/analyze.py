"""RAM-only source readback and independent numeric verification of all24 cells."""
import argparse
import gzip
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"motion_readout_cpu"))
import analyze_cpu as transport

loader=importlib.util.spec_from_file_location("behavior_entry_for_audit",HERE/"entry.py")
entry=importlib.util.module_from_spec(loader);loader.loader.exec_module(entry)
require,audit,read=transport.require,transport.audit,transport.read


def compare(actual,expected):
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and set(actual)==set(expected),"summary field inventory differs")
        for key in expected:compare(actual[key],expected[key])
    elif isinstance(expected,list):
        require(isinstance(actual,list) and len(actual)==len(expected),"summary list size differs")
        for a,b in zip(actual,expected):compare(a,b)
    elif isinstance(expected,float):
        require(isinstance(actual,(int,float)) and math.isfinite(actual)
                and math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-8),"independent numeric summary differs")
    else:
        require(actual==expected,"original identity/count/status differs")


def motion(points):
    distances=[math.dist(p,points[0])*1000 for p in points]
    return dict(final_displacement_mm=distances[-1],max_displacement_mm=max(distances),
                sampled_path_mm=math.fsum(math.dist(b,a)*1000 for a,b in zip(points,points[1:]))),distances


def distance(values):
    return dict(baseline_mm=values[0],final_mm=values[-1],best_mm=min(values),
                first_best_step=min(range(len(values)),key=values.__getitem__),
                final_minus_baseline_mm=values[-1]-values[0])


def verify_pointer(pointer,row):
    expected=dict(endpoint_id=row["endpoint_id"],evaluation_root_id=row["evaluation_root_id"],
        physical_root_sha256=row["physical_root_sha256"],original_status=row["status"],
        controls=row["controls"],states=row["controls"]+1)
    require(set(pointer)==set(expected)|{"file"},"compact cell pointer inventory differs")
    compare({k:pointer[k] for k in expected},expected)


def verify_episode(result,row,members,mapping):
    pin=row["observer"]
    compressed=members[pin["file"]];raw=gzip.decompress(compressed)
    require(audit.pinned(compressed,pin["compressed"])
            and audit.proof(raw)==dict(bytes=pin["raw_bytes"],sha256=pin["raw_sha256"]),"original physical source differs")
    records=[json.loads(line) for line in raw.splitlines()]
    trace_compressed=members[row["trace_file"]];trace_raw=gzip.decompress(trace_compressed)
    require(audit.pinned(trace_compressed,row["compressed_trace"])
            and audit.proof(trace_raw)==dict(bytes=row["trace_bytes"],sha256=row["trace_sha256"]),"original trace source differs")
    trace=[json.loads(line) for line in trace_raw.splitlines()]
    states=[x for x in trace if x["kind"] in ("reset","control")]
    require(len(records)==len(states)==row["controls"]+1 and len(result["timeline"])==len(records)
            and [x["step"] for x in records]==list(range(len(records)))
            and all(a["before_state_sha256"]==a["after_state_sha256"]==b["integration_sha256"] for a,b in zip(records,states))
            and trace[-1]["kind"]=="terminal" and trace[-1]["status"]==row["status"],"original exposure/observer/terminal differs")
    identity={k:row[k] for k in ("endpoint_id","evaluation_root_id","reset_seed","physical_root_sha256")}
    identity.update(original_status=row["status"],controls=row["controls"],states=len(records),original_queries=row["queries"],original_root_id=row.get("root_id"))
    for key,value in identity.items():compare(result[key],value)
    names=mapping["body_names"];block=names.index("T_block")
    block_site=mapping["site_names"].index("T_block_anchor");goal_site=mapping["site_names"].index("T_sign_anchor")
    robot={names.index(n) for n in ("Base","Rotation_Pitch","Upper_Arm","Lower_Arm","Wrist_Pitch_Roll","Fixed_Jaw","Moving_Jaw")}
    points=[x["body_xpos"][block][:2] for x in records]
    block_motion,displacement=motion(points);compare(result["block_planar_motion"],block_motion)
    goal=[math.dist(x["site_xpos"][block_site][:2],x["site_xpos"][goal_site][:2])*1000 for x in records]
    compare(result["goal_anchor_xy"],distance(goal))
    jaw_columns=[]
    for name in ("Fixed_Jaw","Moving_Jaw"):
        idx=names.index(name);positions=[x["body_xpos"][idx] for x in records]
        xyz,jaw_displacement=motion(positions);xy,_=motion([p[:2] for p in positions])
        separation=[math.dist(p[:2],b)*1000 for p,b in zip(positions,points)]
        compare(result["jaws"][name],dict(xyz_motion=xyz,planar_motion=xy,body_origin_to_block_origin_xy=distance(separation)))
        jaw_columns.extend([jaw_displacement,separation])
    contacts=[]
    for record in records:
        count=0
        for contact in record["contacts"]:
            a,b=[mapping["geom_bodyid"][contact[key]] for key in ("geom1","geom2")]
            count+=int((a==block and b in robot) or (b==block and a in robot))
        contacts.append(count)
    runs=[]
    for step,value in enumerate(contacts[1:],1):
        if value:
            if runs and runs[-1][-1]==step-1:runs[-1][-1]=step
            else:runs.append([step,step])
    n=row["controls"];count=sum(x>0 for x in contacts[1:])
    compare(result["sampled_robot_block_contact"],dict(reset_pair_count=contacts[0],postcontrol_states=n,
        first_postcontrol_step=runs[0][0] if runs else None,postcontrol_count=count,
        postcontrol_fraction=count/n if n else None,runs_inclusive=runs))
    groups={}
    for label,active in (("sampled_contact",True),("no_sampled_contact",False)):
        deltas=[goal[i]-goal[i-1] for i in range(1,len(goal)) if (contacts[i]>0)==active]
        total=math.fsum(deltas)
        groups[label]=dict(interval_count=len(deltas),sum_goal_error_delta_mm=total,
                           mean_goal_error_delta_mm=total/len(deltas) if deltas else None)
    groups["alignment"]="Interval(t-1,t) goal distance delta grouped by contact snapshot at executed control t; descriptive association only"
    groups["reconciled_final_minus_baseline_mm"]=goal[-1]-goal[0]
    compare(result["descriptive_goal_delta_by_postcontrol_contact"],groups)
    expected=np.column_stack(([x["time"] for x in records],
        [(p[0]-points[0][0])*1000 for p in points],[(p[1]-points[0][1])*1000 for p in points],
        displacement,goal,*jaw_columns,contacts))
    timeline=np.asarray(result["timeline"],dtype=np.float64)
    require(timeline.shape==expected.shape and np.isfinite(timeline).all()
            and np.max(np.abs(timeline-expected))<=.50001e-6
            and result["timeline_round_decimal_places"]==6
            and result["read_only_integration_links"]==len(records),"complete rounded timeline differs from raw archive")
    require(result["timeline_columns"]==["time_seconds","block_dx_mm","block_dy_mm","block_displacement_mm","goal_anchor_xy_mm",
        "fixed_jaw_xyz_displacement_mm","fixed_jaw_block_origin_xy_mm","moving_jaw_xyz_displacement_mm",
        "moving_jaw_block_origin_xy_mm","robot_block_contact_pair_count"],"timeline column semantics differ")
    return dict(identity,block_planar_motion=block_motion,goal_anchor_xy=distance(goal),
                sampled_robot_block_contact=result["sampled_robot_block_contact"],
                descriptive_goal_delta_by_postcontrol_contact=groups)


def run(runtime,remote_dir="gdrive:doastra-ab-b-20261110"):
    spec=read(runtime/"CONTRACT_FROZEN.json")
    transport.native.frozen_digest(spec)
    from hashlib import sha256
    require(spec["analysis_sources_sha256"]=={"analyze.py":sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest()},
            "frozen CPU analysis source changed")
    require(spec["enable_gpu"] is spec["enable_tpu"] is spec["enable_internet"] is False,"CPU-only frozen settings required")
    stage,=spec["shards"]
    compact,members,proofs=transport.native.accepted_archive(runtime,spec,stage,remote_dir,transport.notebook_check)
    require(compact["status"]=="COMPLETE" and compact["failure"] is compact["pending"] is None
            and compact["gpu_enabled"] is False and compact["model_forward_calls"]==0
            and all(v==0 for v in compact["counts"].values()) and compact["elapsed_seconds"]<=stage["active_seconds"]
            and compact["original_cells"]==24 and compact["physical_units"]==6,"CPU readout incomplete or outside scope")
    require(compact["original_primary_gate_unchanged"] is True and compact["source_archives"]==[
        dict(shard=s["shard"],endpoint_id=s["endpoint_id"],archive=s["archive"]) for s in spec["archive_sources"]],"CPU original source inventory differs")
    native,prefix,sources=entry.source_bindings()
    require(sources==spec["archive_sources"] and native["contract_id"]==spec["formal_contract_id"]
            and prefix["expected_paired_roots"]==spec["expected_physical_roots"],"actual four accepted sources changed")
    maps=json.loads(members["SOURCE_MODEL_MAPS.json"])
    pointers={(r["endpoint_id"],r["evaluation_root_id"]):r for r in compact["rows"]}
    require(len(pointers)==len(compact["rows"])==24 and len({r["file"] for r in compact["rows"]})==24,"all24 unique CPU outputs required")
    verified=[]
    for source in sources:
        original=transport.stream_archive(source["archive"],source["uploaded"],remote_dir,64*1024**2)
        detail=json.loads(original["SHARD_RESULT.json"]);mapping=json.loads(original["PHYSICS_MODEL_MAP.json"])
        require(maps[str(source["shard"])]==mapping,"CPU actual-name/address source map differs")
        for row in detail["evaluations"]:
            pointer=pointers[row["endpoint_id"],row["evaluation_root_id"]]
            verify_pointer(pointer,row)
            result=json.loads(members[pointer["file"]])
            require(result["source"]==dict(shard=source["shard"],archive_sha256=source["archive"]["sha256"],
                observer=row["observer"],trace_file=row["trace_file"],compressed_trace=row["compressed_trace"],
                trace_raw=dict(bytes=row["trace_bytes"],sha256=row["trace_sha256"])),"CPU source pointer differs")
            verified.append(verify_episode(result,row,original,mapping))
        del original
    require(sum(r["states"] for r in verified)==compact["recorded_physical_states"],"all original exposure required")
    return dict(status="NATIVE_BEHAVIOR_CPU_ARCHIVE_AUDIT_PASS",contract_id=spec["contract_id"],
        archive=proofs,elapsed_seconds=compact["elapsed_seconds"],counts=compact["counts"],rows=verified,
        physical_roots=prefix["expected_paired_roots"],audit_execution="Root independent math.dist/fsum reconstruction from four original archives; no new scientific execution",
        limitation="Post-hoc six-root descriptive readout; sampled contact and distance changes are associations, no causal/newmethod/confirmation claim")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("runtime",type=Path)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--remote-dir",default="gdrive:doastra-ab-b-20261110")
    args=parser.parse_args();result=run(args.runtime,args.remote_dir)
    with args.output.open("x",encoding="utf8") as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps(dict(status=result["status"],contract_id=result["contract_id"])))
