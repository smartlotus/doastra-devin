"""CPU-only body-specific motion and sampled-contact readout of old prefixes."""
from datetime import datetime,timezone
from hashlib import sha256
import gzip
import json
from pathlib import Path
import signal
import tarfile
import time

import numpy as np


def require(value,message):
    if not value:
        raise ValueError(message)


def proof(body):
    return dict(bytes=len(body),sha256=sha256(body).hexdigest())


def write(path,value):
    with path.open("x",encoding="utf8") as out:
        json.dump(value,out,indent=2,allow_nan=False);out.write("\n")


def motion(records,mapping):
    n = mapping["nbody"]
    require(len(records) == 13 and [r["step"] for r in records] == list(range(13)),"all13engineering states required")
    positions = np.asarray([r["body_xpos"] for r in records],dtype=np.float64)
    quats = np.asarray([r["body_xquat"] for r in records],dtype=np.float64)
    require(positions.shape == (13,n,3) and quats.shape == (13,n,4)
            and np.isfinite(positions).all() and np.isfinite(quats).all()
            and np.allclose(np.linalg.norm(quats,axis=-1),1.,rtol=0,atol=1e-8),"body poses/quaternions differ")
    bodies = {}
    for body_id,name in enumerate(mapping["body_names"]):
        displacement = np.linalg.norm(positions[:,body_id]-positions[0,body_id],axis=1)*1000.
        path = np.linalg.norm(np.diff(positions[:,body_id],axis=0),axis=1)*1000.
        cosine = np.abs((quats[:,body_id]*quats[0,body_id]).sum(axis=1))
        rotation = np.degrees(2*np.arccos(np.clip(cosine,-1.,1.)))
        bodies[str(body_id)] = dict(name=name,initial_xyz_m=positions[0,body_id].tolist(),final_xyz_m=positions[-1,body_id].tolist(),
            max_translation_from_reset_mm=float(displacement.max()),final_translation_from_reset_mm=float(displacement[-1]),
            sampled_path_length_mm=float(path.sum()),max_orientation_change_deg=float(rotation.max()))
    block = mapping["body_names"].index("T_block")
    goal = mapping["body_names"].index("T_sign")
    block_site = mapping["site_names"].index("T_block_anchor")
    goal_site = mapping["site_names"].index("T_sign_anchor")
    require(mapping["site_bodyid"][block_site] == block and mapping["site_bodyid"][goal_site] == goal,
            "actual block/goal anchor body map differs")
    robot_names = ("Base","Rotation_Pitch","Upper_Arm","Lower_Arm","Wrist_Pitch_Roll","Fixed_Jaw","Moving_Jaw")
    robot = {mapping["body_names"].index(name) for name in robot_names}
    samples = []
    for record in records:
        require(record["before_state_sha256"] == record["after_state_sha256"],"archived observer mutation")
        pairs = []
        for contact in record["contacts"]:
            geom1,geom2 = contact["geom1"],contact["geom2"]
            require(0 <= geom1 < mapping["ngeom"] and 0 <= geom2 < mapping["ngeom"],"contact geometry id differs")
            a,b = mapping["geom_bodyid"][geom1],mapping["geom_bodyid"][geom2]
            if block not in (a,b):
                continue
            other = b if a == block else a
            pairs.append(dict(geom1=geom1,geom2=geom2,geom1_name=mapping["geom_names"][geom1],geom2_name=mapping["geom_names"][geom2],
                other_body_id=other,other_body_name=mapping["body_names"][other],other_is_robot=other in robot,dist_m=contact["dist"]))
        sites = np.asarray(record["site_xpos"],dtype=np.float64)
        require(sites.shape == (mapping["nsite"],3) and np.isfinite(sites).all(),"sampled anchor positions differ")
        samples.append(dict(step=record["step"],time_seconds=record["time"],
                            block_goal_anchor_xy_distance_mm=float(np.linalg.norm(sites[block_site,:2]-sites[goal_site,:2])*1000.),
                            block_contacts=pairs))
    return dict(body_motion=bodies,block_body_id=block,goal_body_id=goal,robot_body_ids=sorted(robot),samples=samples,
        sampled_block_robot_contact_states=sum(any(p["other_is_robot"] for p in r["block_contacts"]) for r in samples),
        sampled_block_contact_states=sum(bool(r["block_contacts"]) for r in samples),
        block_initial_goal_xy_distance_mm=samples[0]["block_goal_anchor_xy_distance_mm"],
        block_final_goal_xy_distance_mm=samples[-1]["block_goal_anchor_xy_distance_mm"],
        block_best_goal_xy_distance_mm=min(s["block_goal_anchor_xy_distance_mm"] for s in samples),
        scope="13post-control/reset snapshots over12controls; contacts may occur between snapshots, no force/impulse evidence; only one old engineering root")


def run(spec,output,deadline):
    def guard():
        if time.monotonic() >= deadline or (output/"STOP.json").exists():
            raise TimeoutError("physical CPU readout bounded boundary")
    source = spec["source"]
    archive = source["archive"]
    matches = []
    for path in Path("/kaggle/input").rglob(archive["name"]):
        guard()
        if path.stat().st_size == archive["bytes"] and proof(path.read_bytes()) == {k:archive[k] for k in ("bytes","sha256")}:
            matches.append(path)
    require(len(matches) == 1,"exact old qualification archive missing or ambiguous")
    expected = {m["path"]:m for m in archive["members"]}
    members = {}
    with tarfile.open(matches[0],"r:") as tar:
        for member in tar:
            guard()
            require(member.isfile() and member.name in expected and member.name not in members,"source inventory differs")
            body = tar.extractfile(member).read()
            require(proof(body) == {k:expected[member.name][k] for k in ("bytes","sha256")},"original qualification member differs")
            members[member.name] = body
    require(set(members) == set(expected),"full original source inventory required")
    result = json.loads(members["SHARD_RESULT.json"])
    require(result["contract_id"] == source["contract_id"] and result["status"] == "NATIVE_LOADER_OBSERVER_QUALIFICATION_PASS"
            and result["failure"] is result["pending"] is None,"accepted engineering source incomplete")
    mapping = json.loads(members["PHYSICS_MODEL_MAP.json"])
    write(output/"SOURCE_MODEL_MAP.json",mapping)
    rows = []
    branches = [("sentinel_observer_on",result["sentinels"][1])]+[(row["endpoint_id"],row) for row in result["prefixes"]]
    require(len(branches) == 5,"all five enabled physical streams required")
    for name,row in branches:
        guard()
        require(row["physical_root_sha256"] == spec["engineering_physical_root_sha256"] and row["controls"] == 12,
                "same old engineering root and full12-control prefixes required")
        pin = row["observer"]
        body = members[pin["file"]]
        require(proof(body) == pin["compressed"],"source compressed physics proof differs")
        raw = gzip.decompress(body)
        require(proof(raw) == dict(bytes=pin["raw_bytes"],sha256=pin["raw_sha256"]),"source raw physics proof differs")
        records = [json.loads(line) for line in raw.splitlines()]
        linked = [s for s in row["steps"] if s.get("kind","control") == "control"]
        require(len(linked) == 12 and all(s["integration_sha256"] == r["after_state_sha256"] for s,r in zip(linked,records[1:])),
                "physical/control integration links differ")
        value = dict(id=name,physical_root_sha256=row["physical_root_sha256"],original_policy_status=row["status"],
                     physics_source=dict(path=pin["file"],**proof(body)),**motion(records,mapping))
        write(output/(name+"_MOTION.json"),value)
        rows.append(value)
    return dict(status="COMPLETE",branches=rows,recorded_physical_states=65,new_native_controls=0,
                interpretation="Localpost-hocreadout of allfive12-controloldengineeringstreams;no freshroots,completeepisodes,force,causalpolicygainornewmethodclaim")


def cloud_job(spec):
    started = time.monotonic()
    output = Path("/kaggle/working/PHYSICAL_READOUT_EVIDENCE")
    output.mkdir(exist_ok=False)
    def timeout(*_):
        raise TimeoutError("physical CPU readout active/finalization limit")
    signal.signal(signal.SIGALRM,timeout);signal.alarm(spec["shards"][0]["active_seconds"])
    failure = None
    try:
        require(datetime.now(timezone.utc) < datetime.fromisoformat(spec["latest_compute_start_utc"]),"CPU start window expired")
        result = run(spec,output,started+spec["shards"][0]["active_seconds"])
    except Exception as error:
        failure = dict(type=type(error).__name__,message=str(error))
        result = dict(status="INCOMPLETE",branches=[json.loads(p.read_bytes()) for p in sorted(output.glob("*_MOTION.json"))])
    finally:
        signal.alarm(60)
    result.update(contract_id=spec["contract_id"],shard=1,episodes=[],samples=[],pending=None,failure=failure,
        automatic_replay=False,elapsed_seconds=time.monotonic()-started,gpu_enabled=False,model_forward_calls=0,
        counts=dict(controls=0,physics_steps=0,teacher_queries=0,teacher_nfe=0,fte_queries=0,resets=0,optimizer_updates=0))
    write(output/"TERMINAL.json",result)
    files = sorted(p for p in output.iterdir() if p.is_file())
    members = [dict(path=p.name,**proof(p.read_bytes())) for p in files]
    require(sum(512+((m["bytes"]+511)//512)*512 for m in members)+10240 <= spec["shards"][0]["archive_cap_bytes"],"physical readout output cap")
    archive = Path("/kaggle/working/AB_B_B02A_NATIVE.tar")
    with tarfile.open(archive,"x",format=tarfile.USTAR_FORMAT) as tar:
        for path in files:
            tar.add(path,arcname=path.name,recursive=False)
    result["archive"] = dict(name=archive.name,**proof(archive.read_bytes()),members=members)
    write(Path("/kaggle/working/AB_B_B02A_RESULT.json"),result)
    signal.alarm(0)
