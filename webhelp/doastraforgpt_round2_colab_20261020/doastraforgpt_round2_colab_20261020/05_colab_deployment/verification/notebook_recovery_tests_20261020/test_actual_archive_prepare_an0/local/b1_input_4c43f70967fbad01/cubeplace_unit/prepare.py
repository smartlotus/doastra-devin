"""CPU-only preparation of B1-R2-01 adapter artifacts. No model/native execution."""
import argparse
import ast
import json
from pathlib import Path
import time
import numpy as np
from portable_unit.manifest import atomic,digest,read,sha
from .adapter import prepare,verify,dataset,RECIPE
from . import vendor_data,vendor_model


def original_class(source):
    """Compile the original pure dataset view without importing its runtime/renderer dependencies."""
    import sys,types
    lab=source.parents[2]
    package=types.ModuleType("_b1_original_view")
    package.__path__=[str(source.parent)]
    sys.modules[package.__name__]=package
    text=source.read_text(encoding="utf-8-sig");tree=ast.parse(text)
    namespace=dict(__package__=package.__name__,np=np,Path=Path,digest=digest,
                   inside=lambda p:Path(p).resolve(),TASK_REFERENCE_CONTRACTS=vendor_data.TASK_REFERENCE_CONTRACTS,
                   FEATURES=vendor_data.FEATURES)
    for name in ("task_reference_contract","normalize","ChunkDataset"):
        node=next(n for n in tree.body if getattr(n,"name",None)==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),"exec"),namespace)
    return namespace["ChunkDataset"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cpu-verify",action="store_true")
    args=parser.parse_args()
    start=time.monotonic()
    if args.output.exists():raise FileExistsError("Use a new immutable preparation directory")
    args.output.mkdir(parents=True)
    m=prepare(args.source)
    atomic(args.output/"CONTRACT.json",m)
    atomic(args.output/"BASE30_IDS.json",dict(ids=m["data"]["base30_ids"],stats_sha256=m["data"]["stats_sha256"]))
    atomic(args.output/"EXPOSURE_LEDGER.json",dict(actual_optimizer_updates=0,sampled_windows=0,
           by_episode={i:0 for i in m["data"]["base30_ids"]},not_collected=90))
    package=Path(__file__).parent
    original=next(p for p in package.parents if (p/"extensions/manipulation_lab/src/manipulation_lab/dataset.py").is_file())
    original=original/"extensions/manipulation_lab/src/manipulation_lab/dataset.py"
    sources=read(package/"SOURCE_MANIFEST.json")
    for rel,h in sources["sources"].items():
        root=next(p for p in package.parents if (p/rel).is_file())
        if sha(root/rel)!=h:raise ValueError("Source snapshot changed during preparation")
    atomic(args.output/"SOURCE_MANIFEST.json",sources)
    result=dict(status="PREPARED_DATA_INCOMPLETE",cloud_execution="NOT_RUN",
                model_constructions=0,optimizer_updates=0,physics=0,renders=0,
                actual_new_roots=0,base30=30,expanded_not_collected=90)
    if args.cpu_verify:
        check=verify(args.source,m)
        old_bundle=read(args.source/"bundle.json")["payload"]
        Old=original_class(original)
        old=Old(args.source.resolve(),"train",16,bundle=old_bundle,episode_ids=m["data"]["base30_ids"],
                task_reference="goal_position_v1",control_memory="executed_target_v1")
        new=dataset(args.source,m)
        probes=[(episode,t) for episode in (0,1,29) for t in (0,new.rows[episode]["frames"]//2,new.rows[episode]["frames"]-1)]
        a,b=old.batch(probes,"cpu"),new.batch(probes,"cpu")
        equal={k:bool(np.array_equal(a[k].numpy(),b[k].numpy())) for k in a}
        if not all(equal.values()):raise ValueError("Old/new actual batch differs")
        rng1=np.random.default_rng(123);rng2=np.random.default_rng(123)
        for _ in range(4):
            if old.sample(rng1,4,return_trace=True)!=new.sample(rng2,4,return_trace=True):
                raise ValueError("Original sampler sequence differs")
        result.update(status="CPU_ADAPTER_EQUIVALENCE_PASS_FORMAL_DATA_INCOMPLETE",
                      actual_feature_files_verified=len(check["assets"]),actual_probe_anchors=len(probes),
                      equal_batch_fields=equal,stats_fit_count=30,input_width=11,action_dim=4,
                      images=[3,128,128],prediction_horizon=16,execution_horizon=4,
                      mmap=all(isinstance(a["action"],np.memmap) for a in new.arrays))
    result["elapsed_seconds"]=time.monotonic()-start
    if result["elapsed_seconds"]>1800:raise TimeoutError("CPU preparation cap1800s")
    atomic(args.output/"CPU_RESULT.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

