"""Evaluate an explicit student checkpoint; never discover the latest model."""
import time,uuid
from pathlib import Path
from .core import ROOT,inside,write_json,read_json,digest,stable_key,conditions,file_hash
from .workflow import run_jobs,verify_records,load_record
from .analysis import report_stage
from .runtime import code_fingerprint,Paused
from .student_train import verify_checkpoint

def evaluation_jobs(catalog,modes,seed_base,count,checkpoint_hash):
    jobs=[]
    for mode in modes:
        for cond in catalog:
            for seed in range(seed_base,seed_base+count):
                j={"variant":mode,"condition":cond,"seed":seed,"repeat":0,
                   "inference_seed":1000000+seed,"checkpoint_hash":checkpoint_hash}
                j["key"]=stable_key("student-eval-v1",mode,cond["id"],seed,checkpoint_hash)
                jobs.append(j)
    return jobs

def evaluate(run,checkpoint,catalog,modes,seed_base,count,max_steps=1000,hours=24.,progress=None,legacy=False):
    from .backend import RealBackend
    from .student_data import learning_conditions
    run=inside(ROOT,run);run.mkdir(parents=True,exist_ok=True)
    if legacy:
        cp_hash="legacy_registered";checkpoint=None
    else:
        checkpoint=inside(ROOT,checkpoint);receipt=verify_checkpoint(checkpoint)
        cp_hash=receipt["files"]["model.safetensors"]
    jobs=evaluation_jobs(catalog,modes,seed_base,count,cp_hash)
    identity={"checkpoint":str(checkpoint) if checkpoint else "legacy","checkpoint_hash":cp_hash,
              "jobs_hash":digest(jobs),"max_steps":max_steps,"hours":hours,"code":code_fingerprint()}
    manifest=run/"manifest.json"
    if manifest.exists():
        if read_json(manifest)!=identity:raise ValueError("Evaluation identity drift")
    else:write_json(manifest,identity)
    if (run/"jobs.json").exists():
        if read_json(run/"jobs.json")!=jobs:raise ValueError("Evaluation jobs drift")
    else:write_json(run/"jobs.json",jobs)
    if (run/"gate.json").exists():
        if verify_records(run,jobs)["verdict"]!="PASS":raise ValueError("Evaluation records corrupt")
        return read_json(run/"gate.json")
    prior=read_json(run/"elapsed.json")["seconds"] if (run/"elapsed.json").exists() else 0.
    if prior>=hours*3600:raise Paused("Evaluation budget exhausted")
    backend=RealBackend("cuda")
    if not legacy:
        backend.paths["act"]=checkpoint
        backend.expected={str(checkpoint/name):{"sha256":h} for name,h in receipt["files"].items()}
        # checkpoint.json is an envelope, not a model/processor file.
        backend.expected[str(checkpoint/"checkpoint.json")]={"sha256":file_hash(checkpoint/"checkpoint.json")}
    prior=read_json(run/"elapsed.json")["seconds"] if (run/"elapsed.json").exists() else 0.
    start=time.monotonic()
    def emit(job,rows):
        seconds=prior+time.monotonic()-start
        write_json(run/"elapsed.json",{"seconds":seconds},overwrite=True)
        row={"status":"RUNNING","completed":len(rows),"expected":len(jobs),"seconds":seconds,
             "variant":job["variant"],"condition":job["condition"]["id"],"seed":job["seed"]}
        write_json(run/"heartbeat.json",row,overwrite=True)
        if progress:progress(row)
        print(f"student-eval {run.name}: {len(rows)}/{len(jobs)} {job['variant']} {job['condition']['id']}",flush=True)
    try:
        rows=run_jobs(run,jobs,backend,max_steps,hours*3600-prior,root=ROOT,progress=emit)
        gate=verify_records(run,jobs)
        if gate["verdict"]!="PASS":raise ValueError("Student evaluation gate failed")
        out=run/("analysis_"+uuid.uuid4().hex)
        report_stage(out,rows,root=ROOT,plots=False)
        gate.update(checkpoint=str(checkpoint),analysis=str(out),jobs_hash=digest(jobs))
        write_json(run/"gate.json",gate)
        write_json(run/"heartbeat.json",{"status":"COMPLETE","completed":len(jobs),"expected":len(jobs),
                                         "seconds":prior+time.monotonic()-start},overwrite=True)
        return gate
    finally:
        backend.close()
        write_json(run/"elapsed.json",{"seconds":prior+time.monotonic()-start},overwrite=True)

def loaded_rows(run):
    return [load_record(run,j) for j in read_json(Path(run)/"jobs.json")]


