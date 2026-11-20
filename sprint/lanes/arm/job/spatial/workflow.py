"""Deterministic job identity, durable episode commits, restart and validation."""
import io
import math
import time
from pathlib import Path
from .core import (ROOT,canonical,digest,stable_key,conditions,variants,write_json,read_json,
                   atomic_bytes,file_hash,inside)
from .runtime import Paused

def jobs_for(stage,c,selected=None):
    cs=conditions(); vs=list(variants())
    if stage=="nano":
        cs=[x for x in cs if x["id"] in ("home","object_x_p010")]
        seed_base,count,repeats=31000,2,1
    else:
        s=c["confirmation" if stage=="confirmation" else stage]
        seed_base,count,repeats=s["seed_base"],s["count"],s["repeats"]
        if stage=="baseline": cs=cs[:1]
        elif stage=="scan": vs=["act_a2","diffusion"]
        elif stage=="mechanism":
            cs=[x for x in cs if x["kind"]=="home" or max(abs(v) for v in x["delta"])==.02]
            vs=["act_a0","act_step1"] # A2 is referenced from scan; no duplicate execution
        elif stage=="confirmation":
            if not selected: raise ValueError("Frozen selected conditions required")
            cs=[x for x in cs if x["id"] in selected]
            if len(cs)!=len(set(selected)): raise ValueError("Unknown confirmation condition")
            vs=["act_a2","diffusion"]
        else: raise ValueError(stage)
    jobs=[]
    for v in vs:
        for cond in cs:
            for seed in range(seed_base,seed_base+count):
                for rep in range(repeats):
                    job={"condition":cond,"variant":v,"seed":seed,"repeat":rep,
                         "inference_seed":1000000+1000*rep+seed}
                    job["key"]=stable_key(c["protocol"],stage,v,cond["id"],seed,rep)
                    jobs.append(job)
    # Stable randomized order within model avoids temporal confounding and reload overhead.
    import random
    rng=random.Random(74001)
    result=[]
    for v in vs:
        group=[j for j in jobs if j["variant"]==v]; rng.shuffle(group); result.extend(group)
    return result

def check_arrays(arrays,row):
    import numpy as np
    n=row["steps"]
    if not isinstance(n,int) or not 1<=n<=1000: raise ValueError("Invalid step count")
    for field in ("wall_s","final_dxy","final_yaw_error_deg"):
        if not math.isfinite(row[field]) or row[field]<0: raise ValueError(f"invalid {field}")
    for field in ("success","valid","initial_success"):
        if type(row[field]) is not bool: raise ValueError(f"invalid boolean {field}")
    required={"t":(n+1,),"block_xy":(n+1,2),"target_xy":(n+1,2),
              "ee_xy":(n+1,2),"block_yaw":(n+1,),"target_yaw":(n+1,),
              "joint_state":(n+1,5),"dxy":(n+1,),"yaw_error_deg":(n+1,),
              "coverage":(n+1,),"action_xy":(n,2)}
    for k,shape in required.items():
        a=arrays[k]
        if a.shape!=shape or not np.isfinite(a).all(): raise ValueError(f"Invalid trace {k}")
    if not np.allclose(arrays["t"],np.arange(n+1)*.1): raise ValueError("trace time")
    distances=np.linalg.norm(arrays["block_xy"]-arrays["target_xy"],axis=1)
    if not np.allclose(distances,arrays["dxy"],atol=1e-8): raise ValueError("geometric distance")
    angle=np.abs(np.degrees(np.arctan2(np.sin(arrays["block_yaw"]-arrays["target_yaw"]),
                                     np.cos(arrays["block_yaw"]-arrays["target_yaw"]))))
    if not np.allclose(angle,arrays["yaw_error_deg"],atol=1e-6): raise ValueError("angle")
    if not np.all((arrays["coverage"]>=0)&(arrays["coverage"]<=1)): raise ValueError("coverage")
    if abs(float(arrays["dxy"][-1])-row["final_dxy"])>1e-8: raise ValueError("terminal dxy")
    if abs(float(angle[-1])-row["final_yaw_error_deg"])>1e-6: raise ValueError("terminal yaw")
    initial=bool(distances[0]<=.015 and angle[0]<=5.)
    final=bool(distances[-1]<=.015 and angle[-1]<=5.)
    if initial!=row["initial_success"] or row["valid"]==initial: raise ValueError("initial validity")
    if final!=row["success"]: raise ValueError("success disagrees with final truth")

def load_record(run,job):
    import numpy as np
    p=Path(run)/"episodes"/(job["key"]+".json")
    row=read_json(p)
    if row["key"]!=job["key"] or row["job_hash"]!=digest(job): raise ValueError("job identity mismatch")
    expected={"variant":job["variant"],"condition":job["condition"]["id"],"kind":job["condition"]["kind"],
              "delta":job["condition"]["delta"],"seed":job["seed"],"repeat":job["repeat"]}
    if any(row.get(k)!=v for k,v in expected.items()): raise ValueError("record metadata differs from frozen job")
    trace=inside(run,Path(run)/row["trace"])
    if file_hash(trace)!=row["trace_sha256"]: raise ValueError("trace fingerprint mismatch")
    with np.load(trace,allow_pickle=False) as arrays: check_arrays(arrays,row)
    return row

def verify_records(run,jobs):
    run=Path(run); rows=[]; errors=[]
    for j in jobs:
        try: rows.append(load_record(run,j))
        except (OSError,ValueError,KeyError) as e: errors.append({"key":j["key"],"error":str(e)})
    expected={j["key"] for j in jobs}
    found={p.stem for p in (run/"episodes").glob("*.json")}
    extra=sorted(found-expected)
    return {"verdict":"PASS" if not errors and not extra else "FAIL","expected":len(jobs),
            "observed":len(rows),"errors":errors,"unexpected":extra,
            "successes":sum(r["success"] and r["valid"] for r in rows),
            "valid":sum(r["valid"] for r in rows)}

def run_jobs(run,jobs,backend,max_steps,budget_seconds,root=None,retries=0,progress=None):
    import numpy as np
    root=Path(root) if root else Path(run)
    run=inside(root,run); run.mkdir(parents=True,exist_ok=True)
    started=time.monotonic(); rows=[]
    for job in jobs:
        record=run/"episodes"/(job["key"]+".json")
        if record.exists():
            row=load_record(run,job); rows.append(row); continue
        if (ROOT/"STOP").exists(): raise Paused("STOP marker requested")
        remaining=budget_seconds-(time.monotonic()-started)
        predicted=max([r.get("wall_s",0)*1.5 for r in rows] or [1.])
        if remaining<max(1.,predicted): raise Paused("Stage budget exhausted or too little time for another episode")
        if progress: progress(job,rows)
        for attempt in range(retries+1):
            try:
                row,arrays=backend.episode(job,max_steps)
                check_arrays(arrays,row)
                break
            except OSError:
                if attempt>=retries: raise
        row.update({"key":job["key"],"job_hash":digest(job),"variant":job["variant"],
                    "condition":job["condition"]["id"],"kind":job["condition"]["kind"],
                    "delta":job["condition"]["delta"],"seed":job["seed"],"repeat":job["repeat"]})
        buf=io.BytesIO(); np.savez_compressed(buf,**arrays)
        raw=buf.getvalue(); h=__import__("hashlib").sha256(raw).hexdigest()
        trace=run/"traces"/(job["key"]+"_"+h+".npz")
        if not trace.exists(): atomic_bytes(trace,raw,root=root)
        elif file_hash(trace)!=h: raise ValueError("Existing trace corrupted")
        row["trace"]=str(trace.relative_to(run)); row["trace_sha256"]=h
        write_json(record,row,root=root)
        rows.append(row)
    return rows

def choose_confirmation(rows,tau=.8,limit=7):
    grouped={}
    for r in rows:
        if r["valid"]: grouped.setdefault((r["condition"],r["variant"]),[]).append(float(r["success"]))
    scores={}
    for (condition,v),values in grouped.items():
        scores.setdefault(condition,[]).append(sum(values)/len(values))
    cs=conditions(); selected=["home"]
    for kind in ("target","object","joint"):
        for axis in (0,1):
            options=[c for c in cs if c["kind"]==kind and c["delta"][axis]!=0 and c["id"] in scores]
            if options:
                best=min(options,key=lambda c:(abs(sum(scores[c["id"]])/len(scores[c["id"]])-tau),
                                                abs(c["delta"][axis]),c["id"]))
                selected.append(best["id"])
    return selected[:limit]




