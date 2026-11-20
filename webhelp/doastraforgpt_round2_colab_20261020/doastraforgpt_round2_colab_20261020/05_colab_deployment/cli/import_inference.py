"""Verify and import a trained inference archive into a new local directory."""
from pathlib import Path
import argparse
import json
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--destination",type=Path,required=True)
    args=p.parse_args()
    base=Path(__file__).resolve().parents[1]
    args.destination.resolve().relative_to(base)
    sys.path.insert(0,str(base))
    from portable_unit.manifest import stage,verify,read,digest,sha,atomic
    stage(args.archive,args.sha256,args.destination,max_bytes=256*1024**2,max_members=100)
    m=verify(args.destination)
    if (m.get("bundle_kind")!="cubeplace_inference" or m["step"]!=10000
            or m.get("status")!="TRAINED_FINAL_INFERENCE_ONLY_NOT_RECOVERY_CAPSULE"):
        raise ValueError("Only a fixed final trained B1 inference package is supported")
    c=read(args.destination/"TRAINING_CONTRACT.json")
    if c["contract_id"]!=digest({k:v for k,v in c.items() if k!="contract_id"}):
        raise ValueError("Training contract content differs")
    result=read(args.destination/"TRAINING_RESULT.json")
    if (c["contract_id"]!=m["training_contract"] or result["identity"]!=c["contract_id"] or result["step"]!=10000
            or result.get("status")!="COMPLETE_FIXED_FINAL_BASE30_STANDALONE"):
        raise ValueError("Inference/training/result binding differs")
    if digest(read(args.destination/"STATS.json"))!=m["stats_sha256"] or digest(read(args.destination/"RECIPE.json"))!=m["recipe_sha256"]:
        raise ValueError("Stats or recipe identity differs")
    if not (args.destination/"model.safetensors").is_file():raise ValueError("Inference weights missing")
    forbidden=("optimizer", "rng", "sampler")
    if any(p.name in forbidden for p in args.destination.rglob("*")):
        raise ValueError("Inference export unexpectedly contains recovery state")
    record=dict(status="LOCAL_INFERENCE_ARCHIVE_HASH_AND_BINDING_PASS_MODEL_LOAD_PENDING",
                source_sha256=args.sha256,destination=str(args.destination.resolve()),
                contract_id=m["contract_id"],training_contract=m["training_contract"],step=10000,
                optimizer_downloaded=False,closed_loop_evaluation=False)
    atomic(args.destination/"LOCAL_IMPORT_RECEIPT.json",record)
    print(json.dumps(record,indent=2))


if __name__=="__main__":main()
