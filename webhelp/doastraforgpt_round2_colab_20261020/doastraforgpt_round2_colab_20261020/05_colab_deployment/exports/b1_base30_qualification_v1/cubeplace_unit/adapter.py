"""New CubePlace R2 schema: shared base30 statistics, explicit uncollected members."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import numpy as np
from portable_unit.manifest import atomic,digest,inside,read,sha
from .vendor_data import FEATURES,ChunkDataset

SCHEMA="doastra.cubeplace.round2.v1"
RECIPE=dict(updates=10000,batch_size=4,learning_rate=1e-4,weight_decay=1e-4,
            chunk_size=16,action_steps=4,dim_model=128,encoder_layers=2,
            n_heads=4,n_decoder_layers=1,latent_dim=16,n_vae_encoder_layers=1,
            dropout=0.,kl_weight=10.,pretrained_backbone_weights=None,
            sampling_mode="legacy_episode_then_frame_uniform_v1",
            task_reference="goal_position_v1",control_memory="executed_target_v1",
            image_size=128,max_delta=.008,control_hz=10,clipnorm=10.,
            scheduler=None,amp=False,accumulation=1,selection="fixed_final_10000")


def contract_hash(m):
    return digest({k:v for k,v in m.items() if k!="contract_id"})


def prepare(source_bundle):
    """Read source metadata only; never turn validation/test into expansion data."""
    source_bundle=Path(source_bundle).resolve()
    receipt=read(source_bundle/"bundle.json");b=receipt["payload"]
    old_digest=hashlib.sha256(json.dumps(b,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    if old_digest!=receipt["sha256"] or b["source"]!="simulation_expert" or b["purpose"]!="research":
        raise ValueError("Original source bundle identity/profile differs")
    base=b["splits"]["train"];validation=b["splits"]["validation"];test=b["splits"]["test"]
    if len(base)!=30 or b["stats_from"]!=base:
        raise ValueError("Verified base30 statistics required")
    rows={r["id"]:r for r in b["episodes"]}
    if len(set(base+validation+test))!=len(base+validation+test):
        raise ValueError("Original split overlap")
    selected=[deepcopy(rows[i]) for i in base+validation]
    for row in selected:
        row["partition"]="train" if row["id"] in base else "validation"
        row["status"]="COLLECTED"
        row["source_locator_audit_only"]=row.pop("source_run")
    m=dict(schema=SCHEMA,status="DATA_INCOMPLETE_NOT_LAUNCHABLE",line_id="branch1_cubeplace",
           parent_bundle_sha256=sha(source_bundle/"bundle.json"),parent_payload_sha256=receipt["sha256"],
           source="simulation_expert",task_contract=deepcopy(b["task_contract"]),
           data=dict(base30_ids=list(base),expanded_ids=list(base),
                     pending=[dict(slot=i,status="NOT_COLLECTED",root=None,episode_id=None) for i in range(90)],
                     validation_ids=list(validation),
                     reserved_test_metadata=[dict(id=i,root=rows[i]["seed"],group=rows[i]["group"]) for i in test],
                     fit_ids=list(base),stats_sha256=digest(b["stats"])),
           episodes=selected,stats=deepcopy(b["stats"]),recipe=deepcopy(RECIPE),
           experiment=dict(doses=[30,120],seeds=[],model_order=[],development_roots=[],confirmation_roots=[]),
           stage="B1_R2_01_ADAPTER_PREPARATION",cloud_execution="NOT_RUN")
    m["contract_id"]=contract_hash(m)
    return m


def metadata(m,formal=False):
    if m.get("schema")!=SCHEMA or m.get("line_id")!="branch1_cubeplace" or m["contract_id"]!=contract_hash(m):
        raise ValueError("CubePlace R2 schema/identity mismatch")
    if m.get("source")!="simulation_expert":
        raise ValueError("Unexpected training source")
    if m["recipe"]!=RECIPE:
        raise ValueError("Recipe differs from current B1 R2")
    spec=m["task_contract"]["spec"]
    for k,v in dict(task="cube_place",image_size=128,max_delta=.008,control_hz=10,place_tolerance=.018).items():
        if spec[k]!=v:raise ValueError("Task semantics drift: "+k)
    d=m["data"];base=d["base30_ids"];large=d["expanded_ids"];valid=d["validation_ids"]
    reserved=d["reserved_test_metadata"]
    if len(base)!=30 or len(set(base))!=30 or d["fit_ids"]!=base or not set(base)<=set(large):
        raise ValueError("Nested base30/fit_ids differ")
    if len(large)!=len(set(large)) or len(large)>120 or len(valid)!=len(set(valid)) or not valid:
        raise ValueError("Invalid dose/validation inventory")
    if len(large)+len(d["pending"])!=120 or any(
        x["status"]!="NOT_COLLECTED" or x["root"] is not None or x["episode_id"] is not None for x in d["pending"]):
        raise ValueError("Missing data must remain explicit NOT_COLLECTED")
    rows=m["episodes"];byid={r["id"]:r for r in rows}
    if len(rows)!=len(byid) or set(byid)!=set(large+valid):
        raise ValueError("Duplicate/missing or non-whitelisted episode")
    if set(large)&set(valid) or set(large+valid)&{r["id"] for r in reserved}:
        raise ValueError("Cross-split episode leakage")
    roots=[r["seed"] for r in rows]+[r["root"] for r in reserved]
    groups=[r["group"] for r in rows]+[r["group"] for r in reserved]
    if len(roots)!=len(set(roots)) or len(groups)!=len(set(groups)):
        raise ValueError("Cross-split root/group leakage")
    if d["stats_sha256"]!=digest(m["stats"]):
        raise ValueError("Stats hash drift")
    for row in rows:
        if row["partition"]!=("train" if row["id"] in large else "validation") or row["status"]!="COLLECTED":
            raise ValueError("Episode partition/status drift")
        if set(row["files"])!=set(FEATURES) or type(row["frames"])is not int or not 1<=row["frames"]<=240:
            raise ValueError("Input whitelist/length differs")
        if len(row["initial_goal"])<2 or not np.isfinite(row["initial_goal"]).all():
            raise ValueError("Known reset goal required")
        if not row.get("source_manifest_sha256") or not row.get("trace_sha256"):
            raise ValueError("Original source provenance missing")
    if formal:
        if len(large)!=120 or d["pending"]:
            raise ValueError("NOT_COLLECTED expansion blocks all formal dose training")
        e=m["experiment"];seeds=e["seeds"];order=e["model_order"]
        if len(seeds)!=3 or len(set(seeds))!=3 or any(type(s)is not int or s<0 for s in seeds):
            raise ValueError("Freeze three explicit paired optimizer seeds")
        if len(order)!=6 or {(r["dose"],r["seed"]) for r in order}!={(n,s) for n in (30,120) for s in seeds}:
            raise ValueError("Incomplete six-model order")
        if set(roots)&set(e["development_roots"]+e["confirmation_roots"]):
            raise ValueError("Training/source and evaluation root leakage")
    return byid


def verify(root,m,formal=False):
    """Portable view checks, in addition to the separately retained source-side audit."""
    metadata(m,formal=formal)
    root=Path(root).resolve();values={k:[] for k in ("observation.state","action")}
    assets=[]
    for row in m["episodes"]:
        n=row["frames"]
        for key,r in row["files"].items():
            p=inside(root,r["path"])
            if sha(p)!=r["sha256"]:raise ValueError("Portable feature hash mismatch")
            a=np.load(p,mmap_mode="r",allow_pickle=False)
            expected=(n,4) if key=="action" else (n+1,6) if key=="observation.state" else (n+1,128,128,3)
            if a.shape!=expected:
                raise ValueError("Action/state/image dimension or N/N+1 timing differs")
            if key.startswith("observation.images"):
                if a.dtype!=np.uint8:raise ValueError("Expected raw uint8 RGB")
            elif not np.isfinite(a).all():
                raise ValueError("NaN/Inf source")
            if key=="action" and (np.abs(a)>1).any():raise ValueError("Normalized action range")
            if row["id"] in m["data"]["fit_ids"] and key in values:
                values[key].append(np.asarray(a[:n]))
            assets.append(dict(path=r["path"],sha256=r["sha256"],bytes=p.stat().st_size))
    for key,items in values.items():
        a=np.concatenate(items).astype(np.float64)
        for name,value in dict(mean=a.mean(0),std=np.maximum(a.std(0),1e-3)).items():
            if not np.allclose(value,m["stats"][key][name],rtol=0,atol=1e-12):
                raise ValueError("Shared statistics do not reproduce from base30 only")
    return dict(status="PORTABLE_INPUT_PASS_NOT_CLOUD_QUALIFIED",assets=assets,
                train_count=len(m["data"]["expanded_ids"]),pending_count=len(m["data"]["pending"]),
                fit_count=30,formal_ready=not m["data"]["pending"] and formal)


def dataset(root,m,dose=30,partition="train"):
    """Use exact original batch code on the new, already verified data view."""
    metadata(m)
    if partition not in ("train","validation"):
        raise ValueError("No reserved test payload access")
    if dose not in (30,120):raise ValueError("Unregistered dose")
    if dose==120 and m["data"]["pending"]:raise ValueError("Expanded120 is NOT_COLLECTED")
    b=dict(source="simulation_expert",purpose="research",task_contract=m["task_contract"],
           stats=m["stats"],episodes=m["episodes"],
           splits=dict(train=m["data"]["expanded_ids"],validation=m["data"]["validation_ids"],test=[]))
    ids=m["data"]["base30_ids"] if partition=="train" and dose==30 else b["splits"][partition]
    return ChunkDataset(Path(root).resolve(),partition,16,bundle=b,episode_ids=ids,
                        task_reference="goal_position_v1",control_memory="executed_target_v1")

