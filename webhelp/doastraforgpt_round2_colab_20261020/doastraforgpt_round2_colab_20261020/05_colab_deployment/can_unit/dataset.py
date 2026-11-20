"""Lazy legal Can RGB/proprio/action data; no 71D raw-state conversion or model."""
from pathlib import Path
import numpy as np
from portable_unit.manifest import inside,read,sha
from .contract import check


def normalize(value,mode,stat):
    value=np.asarray(value,dtype=np.float32)
    if mode=="NONE":return value
    if mode!="MEAN_STD" or not isinstance(stat,dict):raise ValueError("Explicit mode/statistics required")
    mean=np.asarray(stat["mean"],dtype=np.float32);std=np.asarray(stat["std"],dtype=np.float32)
    if mean.shape!=value.shape[-1:] or std.shape!=mean.shape or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
        raise ValueError("Normalization shape/finiteness differs")
    return (value-mean)/std


def load_episode(root,m,row):
    obs=m["observations"]
    expected={"proprio","action"}|{"rgb/"+name for name in obs["cameras"]}
    if set(row["files"])!=expected:raise ValueError("Hidden/raw-state/unknown features forbidden")
    arrays={}
    n=row["actions"];frames=n+int(obs["includes_terminal_observation"])
    for feature in sorted(expected):
        item=row["files"][feature]
        path=inside(root,item["path"])
        if path.stat().st_size!=item["bytes"] or sha(path)!=item["sha256"]:raise ValueError("Source-bound feature bytes differ")
        a=np.load(path,mmap_mode="r",allow_pickle=False)
        if feature.startswith("rgb/"):
            if a.dtype!=np.uint8 or a.shape!=(frames,*obs["image_shape"]):raise ValueError("Unqualified RGB dtype/frame/camera shape")
        else:
            size=obs["proprio_dim"] if feature=="proprio" else 7
            expected_shape=(frames,size) if feature=="proprio" else (n,size)
            if a.dtype.kind!="f" or a.shape!=expected_shape or not np.isfinite(a).all():raise ValueError("Legal proprio/action alignment differs")
            if feature=="action" and (np.abs(a)>1).any():raise ValueError("Raw normalized Can actions outside[-1,1]; do not silently clip")
        arrays[feature]=a
    return arrays


def verify_receipt(root,m):
    check(m,admitted=True)
    q=m["qualification"]
    path=inside(root,q["receipt_path"])
    if sha(path)!=q["receipt_sha256"]:raise ValueError("Native qualification receipt changed")
    receipt=read(path)
    if receipt!={k:v for k,v in q.items() if k not in ("receipt_path","receipt_sha256")}:
        raise ValueError("Native qualification receipt fields differ")
    return receipt


def verify_visual(root,m):
    verify_receipt(root,m)
    # Hashes and declared records are necessary evidence binding. This loader
    # never certifies physics or motion equivalence itself.
    assets=0
    for row in m["episodes"]:
        arrays=load_episode(root,m,row);assets+=len(arrays)
    verify_stats(root,m)
    return dict(status="DECLARED_LEGAL_VISUAL_ASSETS_AND_RECEIPT_BINDING_PASS_NOT_NATIVE_REQUALIFICATION",
                episodes=200,train=180,validation=20,base45=45,assets=assets,
                native_calls=0,model_calls=0,test_access=False)


def verify_stats(root,m):
    norm=m["normalization"]
    fitted=fit_base45(root,m) if "MEAN_STD" in norm["mode"].values() else {}
    for key in ("proprio","action"):
        if norm["mode"][key]=="MEAN_STD":
            expected=fitted[key]
            actual=norm["stats"][key]
            for field in ("mean","std"):
                if not np.allclose(actual[field],expected[field],rtol=0,atol=1e-12):
                    raise ValueError("Stats not reproducible from base45 only")


def fit_base45(root,m):
    verify_receipt(root,m)
    byid={row["id"]:row for row in m["episodes"]}
    pieces={"proprio":[],"action":[]}
    for name in m["data"]["fit_ids"]:
        row=byid[name];arrays=load_episode(root,m,row)
        # Fit only action-aligned observation rows; terminal observation never
        # adds an optimizer anchor or another data source.
        for feature in pieces:
            pieces[feature].append(np.asarray(arrays[feature][:row["actions"]],dtype=np.float64))
    result={}
    floor=m["normalization"].get("std_floor")
    if type(floor) not in (int,float) or not np.isfinite(floor) or floor<=0:raise ValueError("Frozen positive std floor required")
    for feature,values in pieces.items():
        a=np.concatenate(values)
        result[feature]=dict(mean=a.mean(0).tolist(),std=np.maximum(a.std(0),floor).tolist(),rows=len(a))
    return result


class Dataset:
    def __init__(self,root,manifest,dose=45,partition="train",horizon=None):
        verify_receipt(root,manifest)
        verify_stats(root,manifest)
        if dose not in (45,180) or partition not in ("train","validation"):raise ValueError("Only official nested doses/train-valid supported")
        if type(horizon)is not int or horizon<1:raise ValueError("No inherited horizon; explicit frozen value required")
        self.root=Path(root).resolve();self.manifest=manifest;self.horizon=horizon
        byid={r["id"]:r for r in manifest["episodes"]}
        ids=manifest["data"]["validation_ids"] if partition=="validation" else manifest["data"]["base45_ids" if dose==45 else "large180_ids"]
        self.rows=[byid[i] for i in ids]
        self.arrays=[load_episode(self.root,manifest,r) for r in self.rows]

    def batch_numpy(self,indices):
        if not indices:raise ValueError("Nonempty explicit episode/anchor pairs required")
        m=self.manifest;obs=m["observations"];norm=m["normalization"]
        image_mean=np.asarray(norm["image_mean"],dtype=np.float32)
        image_std=np.asarray(norm["image_std"],dtype=np.float32)
        if image_mean.shape!=(3,) or image_std.shape!=(3,) or not np.isfinite(image_mean).all() or not np.isfinite(image_std).all() or (image_std<=0).any():
            raise ValueError("Explicit frozen3channel image normalization required")
        result={"observation.state":[],"action":[],"action_is_pad":[]}
        for camera in obs["cameras"]:result["observation.images."+camera]=[]
        for episode,t in indices:
            if type(episode)is not int or not 0<=episode<len(self.rows):raise ValueError("Unknown episode index")
            row=self.rows[episode];n=row["actions"];a=self.arrays[episode]
            if type(t)is not int or not 0<=t<n:raise ValueError("Terminal observation is not an action anchor")
            result["observation.state"].append(normalize(a["proprio"][t],norm["mode"]["proprio"],norm["stats"]["proprio"]))
            for camera in obs["cameras"]:
                image=a["rgb/"+camera][t].astype(np.float32)/255.
                result["observation.images."+camera].append(np.moveaxis((image-image_mean)/image_std,-1,0))
            positions=t+np.arange(self.horizon)
            action=a["action"][np.minimum(positions,n-1)]
            result["action"].append(normalize(action,norm["mode"]["action"],norm["stats"]["action"]))
            result["action_is_pad"].append(positions>=n)
        return {k:np.stack(v) for k,v in result.items()}

    def batch(self,indices,device):
        import torch
        return {key:torch.from_numpy(value).to(device) for key,value in self.batch_numpy(indices).items()}
