"""Export only legal train/validation inputs, binding original receipts, raw hashes and cache bytes."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import tarfile
import time
import numpy as np
from portable_unit.manifest import atomic,digest,inside,read,sha,verify as verify_outer
from .adapter import prepare,verify,metadata

VERSIONS=dict(torch="2.10.0+cu128",torchvision="0.25.0+cu128",lerobot="0.4.4",
              numpy="2.2.6",pillow="11.3.0",safetensors="0.6.2")


def source_chain(source,m,deadline):
    rows=[]
    for r in m["episodes"]:
        if time.monotonic()>deadline:raise TimeoutError("Source export time cap")
        run=Path(r["source_locator_audit_only"]).resolve()
        parent=run/"manifest.json"
        if sha(parent)!=r["source_manifest_sha256"]:raise ValueError("Original source manifest drift")
        manifest=read(parent);episode=run/"episodes"/str(r["source_index"]).zfill(3)
        receipt=read(episode/"episode.json");raw=episode/"trace.npz"
        if receipt["identity"]!=manifest["identity_hash"] or receipt["index"]!=r["source_index"]:
            raise ValueError("Original source receipt identity drift")
        if (receipt["seed"],receipt["steps"],receipt["success"],receipt["error"])!=(r["seed"],r["frames"],True,None):
            raise ValueError("Source receipt not a complete qualified demonstration")
        if sha(raw)!=r["trace_sha256"] or receipt["trace_sha256"]!=r["trace_sha256"]:
            raise ValueError("Original raw bytes differ")
        # Only these four legal features are decoded, never Truth/phase/test arrays.
        with np.load(raw,allow_pickle=False) as archive:
            for key,item in r["files"].items():
                cache=inside(source,item["path"])
                if sha(cache)!=item["sha256"]:raise ValueError("Cached feature drift")
                current=np.load(cache,mmap_mode="r",allow_pickle=False)
                if not np.array_equal(current,archive[key]):
                    raise ValueError("Portable feature differs from original accepted trace")
        rows.append(dict(id=r["id"],root=r["seed"],group=r["group"],source_manifest_sha256=sha(parent),
                         source_manifest=manifest,episode_receipt=receipt,
                         episode_receipt_sha256=sha(episode/"episode.json"),raw_trace_sha256=sha(raw),
                         cached_features=r["files"],raw_locator_audit_only=str(raw)))
    return dict(schema="cubeplace-source-to-portable-v1",status="BYTE_CHAIN_PASS_NOT_NEW_SCIENTIFIC_AUDIT",
                units=rows,legal_features_only=True,old_success_predicate_recomputed=False,
                test_payload_access=False,teacher_calls=0,physics=0,renders=0)


def build(source,output,lerobot_hashes,kind="qualification"):
    started=time.monotonic();deadline=started+600
    source,output=Path(source).resolve(),Path(output).resolve()
    archive=output.with_suffix(".tar")
    if output.exists() or archive.exists():raise FileExistsError("Explicit new immutable export required")
    m=prepare(source)
    if kind!="qualification":raise ValueError("Expanded120 export requires its separate completed data contract")
    check=verify(source,m)
    needed=sum(a["bytes"] for a in check["assets"])
    if shutil.disk_usage(source).free < needed*2+3*1024**3:
        raise ValueError("Insufficient free space for copy, archive and3GiB reserve")
    chain=source_chain(source,m,deadline)
    output.mkdir(parents=True)
    for row in m["episodes"]:
        for item in row["files"].values():
            target=inside(output,item["path"]);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(inside(source,item["path"]),target)
            if sha(target)!=item["sha256"]:raise ValueError("Export readback mismatch")
    atomic(output/"cubeplace_contract.json",m)
    atomic(output/"SOURCE_ADMISSION.json",chain)
    shutil.copyfile(source/"bundle.json",output/"ORIGINAL_DATASET_RECEIPT.json")
    # Retain exact source JSON bytes, so the cloud can check both provenance layers.
    for row in m["episodes"]:
        origin=Path(row["source_locator_audit_only"])
        refs=((origin/"manifest.json","provenance/manifest_"+row["source_manifest_sha256"]+".json"),
              (origin/"episodes"/str(row["source_index"]).zfill(3)/"episode.json",
               "provenance/episode_"+row["id"]+".json"))
        for original,rel in refs:
            target=inside(output,rel);target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copyfile(original,target)
    base=Path(__file__).resolve().parents[1]
    for package in ("cubeplace_unit","portable_unit"):
        for p in (base/package).glob("*.py"):
            target=output/package/p.name;target.parent.mkdir(exist_ok=True)
            shutil.copyfile(p,target)
        if (base/package/"SOURCE_MANIFEST.json").is_file():
            shutil.copyfile(base/package/"SOURCE_MANIFEST.json",output/package/"SOURCE_MANIFEST.json")
    runtime=read(lerobot_hashes)
    files=[p for p in output.rglob("*") if p.is_file()]
    outer=dict(schema="doastra.round2.portable.v1",status="QUALIFICATION_INPUT_FROZEN_NOT_FORMAL",
               line_id="branch1_cubeplace",cubeplace_contract="cubeplace_contract.json",
               source_admission="SOURCE_ADMISSION.json",runtime=dict(versions=VERSIONS,lerobot_source_hashes=runtime),
               qualification=dict(seed=886102,max_seconds=300,max_updates=200,required_optimizer_calls=3,
                                  run_name="b1_r2_q_"+m["contract_id"][:12],
                                  comparison="two_continuous_vs_one_save_restore_one_two_processes"),
               budget=dict(min_free_bytes=8*1024**3,max_output_bytes=16*1024**3,checkpoint_reserve_bytes=512*1024**2,
                           max_wall_seconds_per_model=2400,cu_available_observed=None,cu_per_hour_observed=None,
                           seconds_per_update_observed=None,prep_io_qualification_hours=None,max_cu=None),
               assets=[dict(relative_path=p.relative_to(output).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)])
    outer["contract_id"]=digest(outer);atomic(output/"manifest.json",outer)
    verify_outer(output);verify(output,m)
    with tarfile.open(archive,"x") as tf:
        for p in sorted(output.rglob("*")):
            if p.is_file():tf.add(p,arcname=p.relative_to(output).as_posix(),recursive=False)
    if time.monotonic()>deadline:raise TimeoutError("Export exceeded600s; retain bytes without claiming readiness")
    record=dict(status="QUALIFICATION_EXPORT_PASS_NOT_CLOUD_EXECUTED",archive=archive.name,
                sha256=sha(archive),bytes=archive.stat().st_size,contract_id=outer["contract_id"],
                source_units=len(chain["units"]),train=30,validation=9,test_exported=0,expanded_not_collected=90,
                payload_files=len(files),elapsed_s=time.monotonic()-started,
                model_constructions=0,optimizer_updates=0,physics=0,renders=0)
    atomic(archive.with_name(archive.name+".COMMITTED.json"),record)
    archive.with_name(archive.name+".sha256").write_text(record["sha256"]+"  "+archive.name+"\n",encoding="utf8")
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--lerobot-hashes",type=Path,required=True)
    a=p.parse_args()
    import json
    print(json.dumps(build(a.source,a.output,a.lerobot_hashes),indent=2))


if __name__=="__main__":main()

