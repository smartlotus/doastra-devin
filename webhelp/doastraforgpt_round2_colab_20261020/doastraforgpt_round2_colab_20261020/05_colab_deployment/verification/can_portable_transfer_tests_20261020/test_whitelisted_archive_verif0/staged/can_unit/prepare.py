"""Read only raw source identities/masks; never render, reconstruct q or train."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time
from portable_unit.manifest import atomic,digest,read,sha
from .contract import RAW_SHA,RAW_BYTES,SOURCE_REVISION,SCHEMA,SALT,selection,check


def masks_from_dump(text):
    masks={}
    for name in ("train","valid"):
        match=re.search(r'DATASET\s+"/mask/'+name+r'"\s*\{.*?DATA\s*\{(.*?)\}',text,re.S)
        if not match:raise ValueError("Missing exact official mask dataset: "+name)
        tokens=re.findall(r'"([^"\n]*)"',match.group(1))
        ids=[]
        for value in tokens:
            value=value.replace(r"\000","")
            if not re.fullmatch(r"demo_(0|[1-9][0-9]*)",value):raise ValueError("Unexpected HDF5 mask string")
            ids.append(value)
        masks[name]=ids
    selection(masks["train"],masks["valid"])
    return masks


def prepare(raw,metadata,num_samples,h5dump,output,salt=SALT):
    started=time.monotonic()
    raw,metadata,num_samples,h5dump,output=map(Path,(raw,metadata,num_samples,h5dump,output))
    if output.exists():raise FileExistsError("Choose a new explicit Can preparation directory")
    if raw.stat().st_size!=RAW_BYTES or sha(raw)!=RAW_SHA:raise ValueError("Original raw Can file size/SHA differs")
    before={str(p):sha(p) for p in (metadata,num_samples,h5dump)}
    saved=read(metadata);counts=read(num_samples)
    if saved["payload_sha256"]!=RAW_SHA:raise ValueError("Saved metadata belongs to another source")
    process=subprocess.run([str(h5dump.resolve()),"-d","/mask/train","-d","/mask/valid","-y","-w","0",str(raw.resolve())],
                           capture_output=True,text=True,encoding="utf8",errors="strict",timeout=60)
    if process.returncode:raise RuntimeError("h5dump mask read failed: "+process.stderr[-2000:])
    masks=masks_from_dump(process.stdout)
    if masks!=saved["masks"]:raise ValueError("Current raw masks differ from saved metadata")
    byid={r["id"]:r for r in counts}
    if len(byid)!=200 or len(counts)!=200:raise ValueError("Saved sample denominator differs")
    rows=[]
    for old in saved["episodes"]:
        name=old["id"];n=byid[name]["num_samples"]
        if old["num_samples"]!=n or old["actions"]["shape"]!=[n,7] or old["states"]["shape"]!=[n,71]:
            raise ValueError("Saved source metadata inconsistent")
        rows.append(dict(id=name,source_episode_id=name,raw_source_sha256=RAW_SHA,actions=n,
            partition="train" if name in masks["train"] else "validation",
            visual_status="NOT_RECONSTRUCTED_UNQUALIFIED",files={}))
    m=dict(schema=SCHEMA,status="SOURCE_AND_NESTED_SELECTION_PREPARED_VISUAL_UNQUALIFIED",line_id="branch3_can",
        source=dict(repository="robomimic/robomimic_datasets",source_revision_sha=SOURCE_REVISION,
                    card_schema_revision=1,raw_path="v1.5/can/ph/demo_v15.hdf5",raw_bytes=RAW_BYTES,raw_sha256=RAW_SHA),
        data=selection(masks["train"],masks["valid"],salt),episodes=rows,
        raw_environment_declaration=saved["env_args"],qualification=None,observations=None,
        action_semantics=None,normalization=None,training_recipe=None,
        evidence=dict(raw_bytes_rehashed_now=True,official_masks_read_now=True,
            saved_shape_counts_reused_from=dict(metadata_sha256=before[str(metadata)],num_samples_sha256=before[str(num_samples)]),
            h5dump_sha256=before[str(h5dump)],physical_initial_state_independence="UNQUALIFIED",
            full_array_finiteness="NOT_RECHECKED",raw71D_used_as_model_input=False))
    m["contract_id"]=digest(m);check(m)
    if any(sha(Path(p))!=v for p,v in before.items()) or sha(raw)!=RAW_SHA:
        raise ValueError("Source changed during preparation")
    if time.monotonic()-started>120:raise TimeoutError("Bounded120sCanCPUpreparation expired")
    output.mkdir(parents=True)
    atomic(output/"DATA_CONTRACT.json",m)
    (output/"CURRENT_MASKS_H5DUMP.txt").write_text(process.stdout,encoding="utf8")
    report=dict(status=m["status"],contract_id=m["contract_id"],raw_sha256=RAW_SHA,
        raw_bytes=RAW_BYTES,official_train=180,official_validation=20,base45=45,
        raw_actions=23207,train_actions=20883,valid_actions=2324,
        base45_action_rows=sum(byid[i]["num_samples"] for i in m["data"]["base45_ids"]),
        qualified_visual_episodes=0,elapsed_s=time.monotonic()-started,
        model_constructions=0,optimizer_updates=0,physics=0,renders=0,raw_observation_conversion=False,
        normalization_fitted=False,license="Repository MIT declaration inherited; asset redistribution scope remainsUNKNOWN; no source upload")
    atomic(output/"PREPARATION_RESULT.json",report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","metadata","num-samples","h5dump","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--salt",default=SALT)
    a=p.parse_args()
    print(json.dumps(prepare(a.raw,a.metadata,a.num_samples,a.h5dump,a.output,a.salt),indent=2))


if __name__=="__main__":main()
