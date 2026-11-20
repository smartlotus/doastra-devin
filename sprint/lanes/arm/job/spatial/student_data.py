"""Frozen expert subsets, train-only statistics and memory-mapped learning windows."""
import copy,io,os,uuid
from pathlib import Path
import numpy as np
from .core import ROOT,inside,read_json,write_json,file_hash,digest,atomic_bytes
from .expert_data import verify_episode

CELLS=("home","target_x_m020","target_x_p020","target_y_m020","target_y_p020")
DATASET=ROOT/"runs/campaign_20260906_133552_3b44e6f2/expert_collection/dataset.json"

def select_ids(rows,group,n,seed):
    if group not in ("current_support","random","stratified"):raise ValueError("group")
    if any(r["split"]!="train" for r in rows):raise ValueError("Non-train row in candidate pool")
    if any(r["cell"] not in CELLS for r in rows):raise ValueError("Unregistered training cell")
    if len({r["id"] for r in rows})!=len(rows):raise ValueError("duplicate ids")
    rng=np.random.default_rng(seed)
    if group=="current_support":rows=[r for r in rows if r["cell"]=="home"]
    if group!="stratified":
        if len(rows)<n:raise ValueError("insufficient candidates")
        return sorted(rows[i]["id"] for i in rng.choice(len(rows),n,replace=False))
    if n%len(CELLS):raise ValueError("stratified N must be divisible by five")
    chosen=[]
    for cell in CELLS:
        part=[r for r in rows if r["cell"]==cell]
        if len(part)<n//5:raise ValueError("insufficient cell "+cell)
        chosen.extend(part[i]["id"] for i in rng.choice(len(part),n//5,replace=False))
    return sorted(chosen)

def learning_conditions():
    rows=[{"id":"home","kind":"home","delta":[0.,0.]}]
    for axis in (0,1):
        for mm in (-30,-20,-10,10,20,30):
            delta=[0.,0.];delta[axis]=mm/1000
            rows.append({"id":f"target_{'xy'[axis]}_{'m' if mm<0 else 'p'}{abs(mm):03d}",
                         "kind":"target","delta":delta})
    return rows

class SampleStream:
    """Episode-uniform, then frame-uniform; state is independent of model RNG."""
    def __init__(self,lengths,seed):
        if not lengths or any(x<1 for x in lengths):raise ValueError("empty episode")
        self.lengths=list(lengths);self.rng=np.random.default_rng(seed)
    def draw(self,n):
        ep=self.rng.integers(0,len(self.lengths),n)
        return [(int(i),int(self.rng.integers(self.lengths[i]))) for i in ep]
    def state(self):return copy.deepcopy(self.rng.bit_generator.state)
    def restore(self,state):self.rng.bit_generator.state=copy.deepcopy(state)

def _cache(row):
    source=inside(ROOT,row["path"])
    if file_hash(source)!=row["sha256"]:raise ValueError("Expert source hash drift")
    key=digest({"source":row["sha256"],"schema":"student-cache-v1"})
    folder=ROOT/"data/student_cache"/key
    if folder.exists():
        meta=read_json(folder/"cache.json")
        if meta["source"]!=row["sha256"]:raise ValueError("cache identity")
        for name,h in meta["files"].items():
            if file_hash(folder/name)!=h:raise ValueError("Cache corruption: "+name)
        return folder
    if not verify_episode(row)["accepted"]:raise ValueError("Rejected expert episode")
    tmp=inside(ROOT,folder.parent/("_partial_"+uuid.uuid4().hex))
    tmp.mkdir(parents=True)
    hashes={}
    with np.load(source,allow_pickle=False) as a:
        for key in ("cam_top","cam_side","joint_state","action_xy"):
            arr=a[key][:row["frames"]]
            if key not in ("cam_top","cam_side"):arr=arr.astype(np.float32)
            p=tmp/(key+".npy")
            with p.open("wb") as f:np.save(f,arr,allow_pickle=False)
            hashes[p.name]=file_hash(p)
    write_json(tmp/"cache.json",{"source":row["sha256"],"frames":row["frames"],"files":hashes})
    os.rename(inside(ROOT,tmp),inside(ROOT,folder))
    return folder

def prepare_bundle(out,dataset=DATASET):
    out=inside(ROOT,out);out.mkdir(parents=True,exist_ok=True)
    dataset=inside(ROOT,dataset);obj=read_json(dataset)
    if obj["source"]!="simulation_expert":raise ValueError("Wrong data source")
    terminal=read_json(dataset.parent/"terminal.json")
    if terminal["dataset_sha256"]!=file_hash(dataset):raise ValueError("Expert manifest drift")
    if read_json(dataset.parent/"gate.json")["verdict"]!="PASS":raise ValueError("Expert gate not PASS")
    train=sorted([r for r in obj["episodes"] if r["split"]=="train" and r["cell"] in CELLS],key=lambda r:r["id"])
    validation=sorted([r for r in obj["episodes"] if r["split"]=="validation" and r["cell"] in CELLS],key=lambda r:r["id"])
    if {r["cell"] for r in train}!=set(CELLS) or {r["cell"] for r in validation}!=set(CELLS):
        raise ValueError("Missing calibration/validation cells")
    if {r["seed"] for r in train}&{r["seed"] for r in validation}:raise ValueError("split leakage")
    catalog={}
    for row in train+validation:
        path=_cache(row)
        catalog[row["id"]]={"id":row["id"],"cell":row["cell"],"split":row["split"],"seed":row["seed"],
                            "frames":row["frames"],"cache":str(path),"cache_hash":file_hash(path/"cache.json"),
                            "source_sha256":row["sha256"]}
    stats={}
    for feature,key in (("observation.state","joint_state"),("action","action_xy")):
        arrays=[np.load(Path(catalog[r["id"]]["cache"])/(key+".npy"),mmap_mode="r") for r in train]
        x=np.concatenate(arrays).astype(np.float64)
        stats[feature]={"mean":x.mean(0).tolist(),"std":np.maximum(x.std(0),1e-6).tolist(),
                        "min":x.min(0).tolist(),"max":x.max(0).tolist()}
    # Shared ImageNet image preprocessing, not estimated from held-out visual frames.
    for key in ("cam_top","cam_side"):
        stats["observation.images."+key]={"mean":[[[.485]],[[.456]],[[.406]]],"std":[[[.229]],[[.224]],[[.225]]]}
    bundle={"schema":"student-data-v1","dataset":str(dataset),"dataset_hash":file_hash(dataset),
            "train_ids":[r["id"] for r in train],"validation_ids":[r["id"] for r in validation],
            "catalog":catalog,"stats":stats,"calibration":"five allowed train cells only; shared across groups"}
    path=out/"bundle.json"
    if path.exists():
        if read_json(path)!=bundle:raise ValueError("Frozen data bundle changed")
    else:write_json(path,bundle)
    return path

class CachedDataset:
    def __init__(self,bundle,ids):
        self.bundle=read_json(inside(ROOT,bundle))
        if len(set(ids))!=len(ids):raise ValueError("duplicate selected id")
        self.rows=[self.bundle["catalog"][i] for i in ids]
        if not self.rows:raise ValueError("empty selection")
        self.arrays=[]
        for row in self.rows:
            p=inside(ROOT,row["cache"])
            if file_hash(p/"cache.json")!=row["cache_hash"]:raise ValueError("cache metadata drift")
            meta=read_json(p/"cache.json")
            # Verify actual bytes once each training/evaluation load, not every batch.
            for name,h in meta["files"].items():
                if file_hash(p/name)!=h:raise ValueError("cache file drift")
            self.arrays.append({k:np.load(p/(k+".npy"),mmap_mode="r") for k in ("cam_top","cam_side","joint_state","action_xy")})
    def batch(self,indices,device):
        import torch
        batch={k:[] for k in ("observation.images.cam_top","observation.images.cam_side","observation.state","action","action_is_pad")}
        for ep,t in indices:
            a=self.arrays[ep];n=self.rows[ep]["frames"];idx=np.arange(t,t+16)
            for k in ("cam_top","cam_side"):
                batch["observation.images."+k].append(a[k][t].transpose(2,0,1).astype(np.float32)/255)
            batch["observation.state"].append(a["joint_state"][t].copy())
            batch["action"].append(a["action_xy"][np.minimum(idx,n-1)].copy())
            batch["action_is_pad"].append(idx>=n)
        return {k:torch.from_numpy(np.stack(v)).to(device) for k,v in batch.items()}


