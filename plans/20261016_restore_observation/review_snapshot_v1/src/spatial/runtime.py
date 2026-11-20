"""Runtime containment and explicit read-only resource inventory."""
import os
import sys
import subprocess
import time
from pathlib import Path
from .core import ROOT,SOURCE,inside,source_files,file_hash,read_json,write_json,digest

class Paused(RuntimeError): pass

def check_runtime():
    if Path.cwd().resolve()!=ROOT: raise ValueError("Use scripts/run.ps1: cwd must be project root")
    if not sys.dont_write_bytecode: raise ValueError("Python -B required")
    for key in ("HF_HOME","HF_HUB_CACHE","HF_DATASETS_CACHE","TORCH_HOME","TORCH_EXTENSIONS_DIR",
                "MPLCONFIGDIR","XDG_CACHE_HOME","TEMP","TMP","TMPDIR","CUDA_CACHE_PATH","NUMBA_CACHE_DIR"):
        if not os.environ.get(key): raise ValueError(f"Missing {key}")
        inside(ROOT,os.environ[key])
    if os.environ.get("HF_HUB_OFFLINE")!="1": raise ValueError("Offline loading required")
    return {"cwd":str(ROOT),"bytecode_disabled":True,"cache_root":str(ROOT/".runtime")}

def code_fingerprint():
    files=sorted((ROOT/"src").rglob("*.py"))+sorted((ROOT/"scripts").glob("*.ps1"))
    return {str(p.relative_to(ROOT)):file_hash(p) for p in files}

def resource_fingerprint():
    paths=source_files()
    files=set()
    for name in ("act","diffusion"):
        p=paths[name]
        if not (p/"model.safetensors").is_file(): raise FileNotFoundError(p/"model.safetensors")
        files.update(x for x in p.iterdir() if x.is_file())
    files.update((paths["env_source"]/n for n in ("env_gym_ee.py","helper.py")))
    files.add(paths["xml"])
    files.add(SOURCE/"cache/torch/hub/checkpoints/resnet18-f37072fd.pth")
    # Include relative XML includes and mesh assets, not just top-level XML.
    files.update(p for p in paths["xml"].parent.rglob("*") if p.is_file() and p.suffix.lower() in (".xml",".stl",".obj",".png"))
    files.update(p for p in (paths["dataset"]/"meta").rglob("*") if p.is_file() and p.suffix.lower() in (".json",".jsonl",".parquet"))
    result={}
    for p in sorted(files):
        if not p.is_file(): raise FileNotFoundError(p)
        result[str(p)]={"sha256":file_hash(p),"size":p.stat().st_size}
    return result

def snapshot_input_dirs():
    paths=source_files()
    dirs=[paths["act"],paths["diffusion"],paths["env_source"]]
    return {str(p):(p.stat().st_size,p.stat().st_mtime_ns)
            for d in dirs for p in d.rglob("*") if p.is_file()}

def is_observer_command(cmdline):
    try:
        index=cmdline.index("-m");module=cmdline[index+1]
        if module=="spatial.control_worker":return True
        return module=="spatial" and len(cmdline)>index+2 and cmdline[index+2] in ("tui","status","preflight","verify","stop")
    except (ValueError,IndexError):return False

def gpu_busy():
    try:
        r=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],
                         capture_output=True,text=True,timeout=10,check=True)
    except (OSError,subprocess.SubprocessError) as e:
        raise Paused(f"Cannot verify GPU ownership: {e}")
    rows=[]
    for line in r.stdout.splitlines():
        parts=line.split(",")
        if parts and parts[0].strip().isdigit() and int(parts[0])!=os.getpid(): rows.append(line.strip())
    # WDDM may not list every process; also inspect Python/known training command lines.
    import psutil
    for p in psutil.process_iter(["pid","name","cmdline"]):
        if p.info["pid"] in (os.getpid(),os.getppid()): continue
        name=(p.info["name"] or "").lower()
        if is_observer_command(p.info["cmdline"] or []):continue
        cmd=" ".join(p.info["cmdline"] or []).lower()
        if "python" in name and any(t in cmd for t in ("train","eval","spatial","nano")):
            rows.append(f"pid={p.pid} {name} running a possible GPU research job")
    return sorted(set(rows))

class ProjectLock:
    def __init__(self,run=None):
        self.run=str(inside(ROOT,run)) if run is not None else None
        self.path=inside(ROOT,ROOT/".runtime"/"campaign.lock")
        self.token=None
    def __enter__(self):
        import psutil
        self.path.parent.mkdir(parents=True,exist_ok=True)
        current=psutil.Process()
        self.token={"pid":os.getpid(),"created":current.create_time(),"run":self.run}
        try:
            write_json(self.path,self.token)
        except FileExistsError:
            old=read_json(self.path)
            try:
                process=psutil.Process(old["pid"])
                alive=abs(process.create_time()-old["created"])<.01
            except psutil.NoSuchProcess: alive=False
            if alive: raise Paused(f"Active campaign lock: {old}")
            self.path.unlink()
            write_json(self.path,self.token)
        return self
    def __exit__(self,*args):
        if self.path.exists() and read_json(self.path)==self.token: self.path.unlink()

def require_idle(device, wait_minutes):
    if device!="cuda": return
    deadline=time.monotonic()+wait_minutes*60
    while True:
        if (ROOT/"STOP").exists(): raise Paused("STOP requested while waiting for resources")
        busy=gpu_busy()
        if not busy: return
        if time.monotonic()>=deadline: raise Paused("Other GPU/research processes active: "+"; ".join(busy))
        print("Waiting for other research jobs to finish...",flush=True)
        time.sleep(min(30,max(0,deadline-time.monotonic())))

def validate_demo_manifest(path):
    base={"training_started":False,"required_source":"simulation_expert","status":"NOT_READY"}
    if path is None: return dict(base,reason="No accepted simulation-expert manifest configured.")
    path=inside(ROOT,path)
    if not path.is_file(): return dict(base,reason=f"Missing manifest: {path}")
    obj=read_json(path)
    rows=obj.get("episodes",[])
    issues=[]
    if obj.get("source")!="simulation_expert": issues.append("manifest source must be simulation_expert")
    if not rows: issues.append("episodes empty")
    ids=set(); hashes=set(); splits=set()
    for row in rows:
        needed={"id","path","sha256","source","split","cell","support"}
        if not needed<=row.keys(): issues.append("missing episode fields"); continue
        if row["id"] in ids: issues.append("duplicate id")
        ids.add(row["id"]); splits.add(row["split"])
        if row["sha256"] in hashes: issues.append("duplicate content or split leakage")
        hashes.add(row["sha256"])
        if row["source"]!="simulation_expert": issues.append("unexpected source")
        else:
            from .expert_data import verify_episode
            try:
                if not verify_episode(row)["accepted"]: issues.append("rejected expert episode")
            except (OSError,ValueError,KeyError,TypeError) as exc:
                issues.append("expert validation: "+str(exc))
        if row["split"] not in ("train","validation","test"): issues.append("unknown split")
        p=inside(ROOT,row["path"])
        if not p.is_file() or file_hash(p)!=row["sha256"]: issues.append("missing/corrupt episode")
    if not {"train","validation","test"}<=splits: issues.append("train/validation/test split required")
    if obj.get("deficient_train_cells"): issues.append("insufficient accepted train coverage")
    if obj.get("source")=="simulation_expert":
        from .expert_data import verify_collection
        try: verify_collection(path.parent)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            issues.append("collection contract: "+str(exc))
    return dict(base,status="READY_FOR_DESIGN_REVIEW" if not issues else "NOT_READY",
                reason="; ".join(issues) if issues else "Manifest validated; training is not launched by this workflow.",
                episodes=len(rows))


def prepare_local_backbone():
    """torchvision constructs the pretrained backbone before restoring ACT weights."""
    from .core import atomic_bytes
    source=SOURCE/"cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
    target=inside(ROOT,ROOT/".runtime/cache/torch/hub/checkpoints/resnet18-f37072fd.pth")
    if not source.is_file(): raise FileNotFoundError(f"Required offline backbone cache: {source}")
    expected=file_hash(source)
    if target.exists():
        if file_hash(target)!=expected: raise ValueError("Local backbone cache differs from read-only source")
    else:
        atomic_bytes(target,source.read_bytes())
    return {"source":str(source),"local":str(target),"sha256":expected}












