"""Expert commands keep development probes distinct from formal data generation."""
import uuid
from .core import ROOT,inside,read_json,write_json,conditions
from .runtime import ProjectLock,require_idle,resource_fingerprint,snapshot_input_dirs
from .expert_data import (collection_config,collection_jobs,collect,verify_collection,ExpertDataset)

def dispatch(args):
    path=ROOT/"configs"/"expert_collection.json"
    if args.command=="expert-init":
        write_json(path,collection_config()); print(path); return 0
    spec=read_json(path)
    jobs=collection_jobs(spec)
    if args.command=="expert-data-check":
        if not args.run: raise ValueError("--run required")
        from .expert_data import check_policy_input_contract
        run=inside(ROOT,args.run)
        verify_collection(run)
        result=check_policy_input_contract(run/"dataset.json")
        output=run/("policy_input_check_"+uuid.uuid4().hex+".json")
        write_json(output,result); print(result); print(output); return 0
    if args.command=="expert-verify":
        if not args.run: raise ValueError("--run required")
        run=inside(ROOT,args.run)
        from .expert_data import visual_check
        print(verify_collection(run)); print(visual_check(run)); return 0
    if args.command=="expert-collect" and args.confirm!="COLLECT":
        raise ValueError("Formal expert collection requires --confirm COLLECT after user instruction")
    smoke=args.command=="expert-smoke"
    validation=args.command=="expert-validate"
    if validation:
        lookup={c["id"]:c for c in conditions()}
        names=["home","target_x_p040","target_y_m040","target_y_p040",
               "object_x_m040","object_x_p040","joint_y_m040","joint_y_p040"]
        jobs=[{"condition":lookup[name],"seed":41100+i,"split":"development"} for i,name in enumerate(names)]
        spec["expert"]["max_seconds"]=60.
    if smoke:
        from .expert_data import qualification_jobs
        jobs=qualification_jobs()
    prefix="expert_smoke_" if smoke else "expert_validation_" if validation else "expert_collection_"
    run=inside(ROOT,args.run) if args.run else ROOT/"runs"/(prefix+uuid.uuid4().hex)
    with ProjectLock(run=run):
        require_idle("cuda",0 if smoke or validation else 30)
        before=resource_fingerprint(); directories=snapshot_input_dirs()
        try:
            result=collect(run,jobs,spec["expert"],hours=spec["hours"],
                           minimum_train_per_cell=spec["minimum_train_per_cell"])
            if smoke and result["accepted"]:
                data=ExpertDataset(result["dataset"],split="development")
                sample=data[0]
                shapes={k:list(v.shape) for k,v in sample.items()}
                write_json(run/"reader_smoke.json",{"sample_shapes":shapes,
                           "feature_keys":sorted(sample),"privileged_features_exposed":False})
            print(result); print(f"RUN={run}")
        finally:
            after=resource_fingerprint()
            current_directories=snapshot_input_dirs()
            changes=sorted(p for p in set(directories)|set(current_directories)
                           if directories.get(p)!=current_directories.get(p))
            write_json(run/("isolation_"+uuid.uuid4().hex+".json"),
                       {"input_hashes_unchanged":before==after,"directory_changes":changes})
            if before!=after or changes: raise ValueError("Source resource drift during expert run")
    return 0









