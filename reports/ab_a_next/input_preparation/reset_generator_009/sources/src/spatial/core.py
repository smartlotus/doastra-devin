"""Pure contracts, storage, statistics. No GPU import or launch side effects."""
import csv
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("C:/Users/28389/Desktop/lerobot/so101-workspace")

def inside(root, path):
    root=Path(root).resolve()
    path=Path(path).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"Output escapes project: {path}")
    return path

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",",":"), allow_nan=False)

def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()

def file_hash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""): h.update(b)
    return h.hexdigest()

def stable_key(*args): return digest(list(args))

def read_json(path):
    with open(path,encoding="utf-8-sig") as f: return json.load(f)

def atomic_bytes(path, content, root=ROOT, overwrite=False):
    path=inside(root,path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and not overwrite: raise FileExistsError(path)
    fd,tmp=tempfile.mkstemp(prefix="."+path.name+".",suffix=".tmp",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(content); f.flush(); os.fsync(f.fileno())
        if overwrite:
            # Windows readers can briefly deny delete-sharing during JSON refresh.
            import time
            for attempt in range(6):
                try:
                    os.replace(tmp,path)
                    break
                except PermissionError:
                    if os.name!="nt" or attempt==5: raise
                    time.sleep(.02*(2**attempt))
        else:
            # Windows rename is exclusive when destination exists.
            if os.name=="nt": os.rename(tmp,path)
            else:
                os.link(tmp,path); os.unlink(tmp)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def write_json(path,value,root=ROOT,overwrite=False):
    atomic_bytes(path,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf-8"),
                 root=root,overwrite=overwrite)

def write_csv(path,rows,root=ROOT):
    import io
    text=io.StringIO(newline="")
    if rows:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(text,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    atomic_bytes(path,text.getvalue().encode("utf-8-sig"),root)

def conditions():
    rows=[{"id":"home","kind":"home","delta":[0.,0.]}]
    for kind in ("target","object","joint"):
        for axis in (0,1):
            for mm in (-40,-20,-10,10,20,40):
                d=[0.,0.]; d[axis]=mm/1000
                rows.append({"id":f"{kind}_{'xy'[axis]}_{'m' if mm<0 else 'p'}{abs(mm):03d}",
                             "kind":kind,"delta":d})
    rows.append({"id":"target_x_m0517","kind":"target","delta":[-.0517,0.]})
    return rows

def variants():
    return {
        "act_a0":{"type":"act","steps":6,"te":None},
        "act_step1":{"type":"act","steps":1,"te":None},
        "act_a2":{"type":"act","steps":1,"te":.01},
        "diffusion":{"type":"diffusion","steps":6,"te":None},
    }

def wilson(k,n,z=1.96):
    if not n: return None,None
    if n<0 or k<0 or k>n: raise ValueError("invalid binomial count")
    p=k/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0.,mid-h),min(1.,mid+h)

def paired(b,c):
    n=b+c
    return min(1., 2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n) if n else 1.

def yaw_error(a,b):
    return abs(math.degrees(math.atan2(math.sin(a-b),math.cos(a-b))))

def default_config():
    return {
        "schema_version":2,"protocol":"spatial-gpt-v2-expert","source_root":str(SOURCE),
        "max_steps":1000,"tau":.8,"retries":2,"gpu_wait_minutes":30,
        "baseline":{"seed_base":31000,"count":20,"repeats":3,"hours":12},
        "scan":{"seed_base":32000,"count":20,"repeats":1,"hours":96},
        "mechanism":{"seed_base":32000,"count":20,"repeats":1,"hours":12},
        "confirmation":{"seed_base":33000,"count":100,"repeats":1,"hours":96,
                        "max_conditions":7},
        "confirmation_selection":"nearest_tau_per_kind_axis_including_home",
        "budget_mode":"stop_at_budget","device":"cuda",
        "data_manifest":None,"allowed_demo_sources":["simulation_expert"],"expert_collection":None,
        "run_training":False,"run_hardware":False,
    }

def validate_config(c):
    required=set(default_config())
    if set(c)!=required: raise ValueError(f"Configuration keys differ: {set(c)^required}")
    if c["schema_version"]!=2 or c["protocol"]!="spatial-gpt-v2-expert": raise ValueError("unknown protocol")
    if Path(c["source_root"]).resolve()!=SOURCE.resolve(): raise ValueError("Unexpected source_root")
    if c["run_training"] or c["run_hardware"]: raise ValueError("Training/hardware launch is outside this workflow")
    if c["device"] not in ("cuda","cpu"): raise ValueError("device")
    if not 0<c["tau"]<1 or not math.isfinite(c["tau"]): raise ValueError("tau")
    if not isinstance(c["max_steps"],int) or not 1<=c["max_steps"]<=1000: raise ValueError("max_steps")
    if c["budget_mode"]!="stop_at_budget": raise ValueError("budget_mode")
    if c["confirmation_selection"]!="nearest_tau_per_kind_axis_including_home": raise ValueError("selection rule")
    if c["allowed_demo_sources"]!=["simulation_expert"]: raise ValueError("This protocol requires simulation_expert provenance")
    if c["expert_collection"] is not None:
        inside(ROOT,c["expert_collection"])
        if c["data_manifest"] is not None: raise ValueError("Choose generation or existing manifest, not both")
    if not isinstance(c["retries"],int) or not 0<=c["retries"]<=2: raise ValueError("retries")
    if not 0<=c["gpu_wait_minutes"]<=120: raise ValueError("gpu_wait_minutes")
    if not 1<=c["confirmation"]["max_conditions"]<=7: raise ValueError("max_conditions")
    ranges=[]
    for stage in ("baseline","scan","mechanism","confirmation"):
        s=c[stage]
        for k in ("count","repeats","seed_base"):
            if not isinstance(s[k],int) or s[k]<1: raise ValueError(f"{stage}.{k}")
        if not math.isfinite(s["hours"]) or not 0<s["hours"]<=168: raise ValueError(f"{stage}.hours")
        ranges.append(set(range(s["seed_base"],s["seed_base"]+s["count"])))
    if ranges[0]&ranges[1] or ranges[3]&(ranges[0]|ranges[1]|ranges[2]):
        raise ValueError("Baseline/development/confirmation seed leakage")
    for field in ("seed_base","count","repeats"):
        if c["mechanism"][field]!=c["scan"][field]:
            raise ValueError("Mechanism requires the same development seed/repeat set as scan")
    for stage in ("baseline","scan","mechanism","confirmation"):
        if c[stage]["count"]>1000 or c[stage]["repeats"]>10: raise ValueError("sample budget too large")
    if c["data_manifest"] is not None: inside(ROOT,c["data_manifest"])
    return c

def source_files():
    act=SOURCE/"work/outputs/01-new-stage/training/act/checkpoints_2026-08-27_23-14/final_model"
    dp=SOURCE/"work/models/so100-pusht-diffusion"
    xml=SOURCE/"reference/pushT-so100/chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/human_env.xml"
    return {"act":act,"diffusion":dp,"xml":xml,"dataset":SOURCE/"work/data/so100-pusht",
            "env_source":SOURCE/"work/pushT-so100/src"}









