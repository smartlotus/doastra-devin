"""Readonly CPU behavior readout, admitted only after four genuine native audits."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"native_calibration"),str(HERE.parent/"motion_readout_cpu")]
import native_formal_entry as formal
import cpu_entry as launcher

ROOT,base=launcher.ROOT,launcher.base
FORMAL=ROOT/".runtime/ab_b_local_20261110/native_calibration_formal_002"
RUNTIME=ROOT/".runtime/ab_b_local_20261110/native_behavior_cpu_001"


def source_bindings(runtime=FORMAL):
    spec,_=formal.load(runtime)
    prefix=formal.accepted_prefix(spec,5,runtime)
    sources=[]
    for stage in spec["shards"]:
        i=stage["id"]
        folder=runtime/f"shard_{i:02d}"
        ap,cp,np=folder/"ARCHIVE_ACCEPTANCE.json",folder/"drive_relay/AB_B_B02A_RESULT.json",folder/"NATIVE_AUDIT.json"
        accepted,compact,audit=[base.read(p) for p in (ap,cp,np)]
        formal.checked(compact["status"]=="COMPLETE" and compact["failure"] is compact["pending"] is None
            and compact["contract_id"]==accepted["contract_id"]==audit["contract_id"]==spec["contract_id"]
            and compact["shard"]==accepted["shard"]==audit["shard"]==i
            and audit["status"]=="NATIVE_FORMAL_SHARD_ARCHIVE_PASS"
            and audit["planned_cells"]==audit["observed_cells"]==compact["evaluations_count"]==6
            and compact["physical_roots"]==audit["physical_roots"]==prefix["expected_paired_roots"]
            and accepted["provider_readback"]=="FULL_BYTE_SHA256_PASS"
            and accepted["compact_result"]==audit["compact_proof"]==base.proof(cp)
            and audit["acceptance_proof"]==base.proof(ap)
            and all(compact["archive"][k]==accepted["uploaded"][k]==audit["archive"][k] for k in ("bytes","sha256")),
            "All four actual complete native archives/audits required")
        sources.append(dict(contract_id=spec["contract_id"],shard=i,endpoint_id=stage["endpoint_ids"][0],
            archive=compact["archive"],kernel_source=accepted["compute"]["ref"]+"/1",
            compact=base.proof(cp),acceptance=base.proof(ap),audit=base.proof(np),
            uploaded=accepted["uploaded"]))
    formal.checked(len(sources)==4 and len(prefix["expected_paired_roots"])==6,"Original24 cells/six shared roots required")
    return spec,prefix,sources


def freeze():
    if RUNTIME.exists() or (ROOT/"STOP").exists() or (FORMAL/"STOP").exists():
        raise RuntimeError("Preserve existing CPU runtime or scoped STOP")
    native,prefix,sources=source_bindings()
    worker=(HERE/"worker.py").read_text(encoding="utf8")
    spec=dict(schema="ab-b-native-behavior-cpu-frozen-v1",execution_enabled=True,
        authorization_source="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; user instruction to continue KaggleCPU work",
        question="Where do all fixed native parent/candidate episodes exhibit sampled contact, planar block movement and goal-error change?",
        scope="Post-hoc descriptive readout of all24originalcells/fourcheckpoints/sixsharedphysicalroots; zero new model/native/training calls",
        preread="Parent-s1 1/6success known before implementation; all primary outcomes may be known before CPU freeze. No primary gate or trajectory selection is changed.",
        cloud_ref="lotus30/doastra-ab-b-native-behavior-cpu-20261114-001",
        compiled_utc=datetime.now(timezone.utc).isoformat(),formal_contract_id=native["contract_id"],
        formal_contract=base.proof(FORMAL/"CONTRACT_FROZEN.json"),
        evaluation_roots=native["evaluation_roots"],endpoints=native["endpoints"],
        expected_physical_roots=prefix["expected_paired_roots"],archive_sources=sources,
        B01_acceptance=native["B01_acceptance"],sources=[],kernel_sources=[s["kernel_source"] for s in sources],
        sources_sha256={"worker.py":sha256(worker.encode()).hexdigest()},
        analysis_sources_sha256={"analyze.py":sha256((HERE/"analyze.py").read_text(encoding="utf8").encode()).hexdigest()},
        enable_gpu=False,enable_tpu=False,enable_internet=False,model_forward_calls=0,
        measurements=["Alloriginalpost-control/reset samples, per-episode exposure and original terminal status",
            "Body-map-specific block/jaw displacement and sampled planar path",
            "Block/goal anchorXY distance and sampled robot-block contact counts/first/runs",
            "Descriptive contact/noncontact-associated error changes, without causal attribution"],
        limitations=["Contacts sampled after control; no inference that unobserved substep contacts did not occur",
            "No force/impulse data; derived poses and latest raw qpos need not share an integration phase",
            "Early success/refusal exposure varies; time samples are not independent roots",
            "Readout cannot establish new method, pureLR causality or independent confirmation"],
        limits=dict(controls=0,physics_steps=0,teacher_queries=0,teacher_nfe=0,fte_queries=0,resets=0,optimizer_updates=0),
        shards=[dict(id=1,active_seconds=600,lease_seconds=900,archive_cap_bytes=8*1024**2)],
        stop_conditions=["Any source/member/physical pairing/state link mismatch","STOP or600active seconds; at most60finalization within900lease",
            "All24cells retained; no automatic replay, endpoint selection or budget extension"])
    body=launcher.canonical(spec)
    formal.checked(len(body)<48*1024,"CPU contract exceeds existing private relay bound")
    spec["contract_id"]=sha256(body).hexdigest()
    RUNTIME.mkdir()
    base.write(RUNTIME/"CONTRACT_FROZEN.json",spec)
    return dict(status="NATIVE_BEHAVIOR_CPU_FROZEN",contract_id=spec["contract_id"],spec_bytes=len(body),gpu_seconds=0)


def operation(name):
    launcher.HERE,launcher.RUNTIME=HERE,RUNTIME
    launcher.configure()
    return freeze() if name=="freeze" else launcher.operation(name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("freeze","prepare","bind-relay","submit","publish","observe"))
    print(json.dumps(operation(parser.parse_args().operation),indent=2))
