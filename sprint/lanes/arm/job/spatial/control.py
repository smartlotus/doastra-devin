"""TUI control plane. It never writes algorithm state or kills research processes."""
import contextlib
import datetime
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from .core import ROOT,inside,read_json,write_json,digest
from .runtime import code_fingerprint

def process_identity(pid):
    import psutil
    try:return {"pid":pid,"created":psutil.Process(pid).create_time()}
    except (psutil.NoSuchProcess,psutil.AccessDenied):return {"pid":pid,"created":None}

def process_alive(identity):
    if not identity or not identity.get("pid"):return False
    import psutil
    try:
        p=psutil.Process(identity["pid"])
        return identity.get("created") is None or abs(p.create_time()-identity["created"])<.01
    except psutil.NoSuchProcess:return False
    except psutil.AccessDenied:return True # unknown ownership must not permit duplicate launch

def safe_json(path,default=None):
    try:return read_json(path)
    except (OSError,ValueError,TypeError):return {} if default is None else default

def child_command(request,root=ROOT):
    run=inside(root,request["run"]); config=inside(root,request["config"])
    if request["command"] not in ("launch","expert-collect","student-launch","student-pilot"):raise ValueError("Unsupported control command")
    if run.parent!=Path(root).resolve()/"runs":raise ValueError("Only direct run directories are controllable")
    word={"launch":"LAUNCH","expert-collect":"COLLECT","student-launch":"RELAUNCH","student-pilot":"TRAIN"}[request["command"]]
    return [sys.executable,"-u","-B","-m","spatial",request["command"],
            "--confirm",word,"--config",str(config),"--run",str(run)]

class Controller:
    def __init__(self,root=ROOT,spawn=None,alive=process_alive,identity=process_identity):
        self.root=Path(root).resolve();self.spawn=spawn or subprocess.Popen
        self.alive=alive;self.identity=identity
        self.operations=self.root/".runtime/control/operations"
    def operation_dirs(self):
        return sorted(self.operations.glob("*")) if self.operations.exists() else []
    def active(self):
        if self.alive(safe_json(self.root/".runtime/campaign.lock")):return True
        for op in self.operation_dirs():
            status=safe_json(op/"status.json")
            if self.alive(status.get("child")) or self.alive(status.get("supervisor")):
                return True
            if self.alive(safe_json(op/"worker_identity.json")):return True
            reservation=safe_json(op/"reservation.json")
            if time.time()-reservation.get("at",0)<60 and self.alive(reservation.get("owner")):
                return True
        return False
    @contextlib.contextmanager
    def dispatch_lock(self):
        lock=inside(self.root,self.root/".runtime/control/dispatch.lock")
        token={"token":uuid.uuid4().hex,"owner":self.identity(os.getpid())}
        try:write_json(lock,token,root=self.root)
        except FileExistsError:
            old=safe_json(lock)
            if not old or self.alive(old.get("owner")):raise RuntimeError("另一个界面正在提交操作")
            lock.unlink()
            write_json(lock,token,root=self.root)
        try:yield
        finally:
            if safe_json(lock)==token:lock.unlink()
    def _submit(self,command,run,config,resume):
        with self.dispatch_lock():
            if self.active():raise RuntimeError("已有运行或发车请求；请先暂停并等待进程退出")
            op=self.operations/(datetime.datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8])
            request={"command":command,"run":str(run),"config":str(config),"resume":resume,
                     "requested_at":datetime.datetime.now(datetime.timezone.utc).isoformat()}
            child_command(request,self.root)
            write_json(op/"request.json",request,root=self.root)
            write_json(op/"reservation.json",{"at":time.time(),"owner":self.identity(os.getpid())},root=self.root)
            stop=inside(self.root,self.root/"STOP")
            previous=stop.read_bytes() if stop.exists() else None
            try:
                if stop.exists():stop.unlink() # explicit F/E/R requests running, so clear own pause marker
                flags=(subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW) if os.name=="nt" else 0
                with open(op/"supervisor.log","ab",buffering=0) as log:
                    proc=self.spawn([sys.executable,"-u","-B","-m","spatial.control_worker",
                                     "--request",str(op/"request.json")],cwd=str(self.root),
                                    stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                                    creationflags=flags,close_fds=True)
                write_json(op/"worker_identity.json",self.identity(proc.pid),root=self.root)
            except Exception:
                if previous is not None and not stop.exists():
                    from .core import atomic_bytes
                    atomic_bytes(stop,previous,root=self.root)
                write_json(op/"dispatch_error.json",{"error":"worker launch failed"},root=self.root)
                raise
            finally:
                (op/"reservation.json").unlink(missing_ok=True)
            return op
    def launch(self,expert_only=False,student=False):
        command="student-launch" if student else "expert-collect" if expert_only else "launch"
        prefix="student_campaign_" if student else "expert_collection_" if expert_only else "campaign_"
        run=self.root/"runs"/(prefix+datetime.datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8])
        config=self.root/("configs/student.json" if student else "configs/research.json")
        if not config.is_file():raise ValueError("缺少configs/research.json")
        return self._submit(command,run,config,False)
    def pause(self):
        if not self.active():raise RuntimeError("当前没有活动任务；不创建未来暂停标记")
        stop=inside(self.root,self.root/"STOP")
        if not stop.exists():
            from .core import atomic_bytes
            try:atomic_bytes(stop,b"TUI pause requested; finish current work unit.\n",root=self.root)
            except FileExistsError:pass
    def resume(self,run):
        run=inside(self.root,run)
        if run.parent!=self.root/"runs" or not run.name.startswith(("campaign_","expert_collection_","student_campaign_","student_pilot_")):
            raise ValueError("仅可继续正式campaign或正式专家采集，不能继续开发预演")
        if (run/"terminal.json").exists():raise ValueError("该运行已经完成；需要新实验请发车")
        manifest=safe_json(run/"manifest.json")
        if not manifest:raise ValueError("尚无冻结清单，不能继续；请查看失败日志后重新发车")
        config=self.root/"configs/research.json"
        if run.name.startswith(("student_campaign_","student_pilot_")):
            identity=manifest.get("identity",{})
            if identity.get("scope")!="student":raise ValueError("学生运行身份无效")
            config=inside(self.root,manifest["config_path"])
            if read_json(config)!=identity.get("config"):raise ValueError("学生配置已变化")
            expected_code=identity.get("code")
            command="student-pilot" if identity.get("mode")=="pilot" else "student-launch"
        elif run.name.startswith("campaign_"):
            identity=manifest.get("identity",{})
            if identity.get("scope")!="campaign":raise ValueError("不是正式科研运行")
            if identity.get("config")!=read_json(config):raise ValueError("配置已变化，拒绝继续旧运行")
            expected_code=identity.get("code")
            expert=identity["config"].get("expert_collection")
            if expert and digest(read_json(inside(self.root,expert)))!=identity.get("expert_spec_hash"):
                raise ValueError("专家配置已变化")
            command="launch"
        else:
            expected_code=manifest.get("code");command="expert-collect"
        if self.root==ROOT and expected_code!=code_fingerprint():
            raise ValueError("代码已变化，拒绝把新代码混入旧运行")
        return self._submit(command,run,config,True)

STAGES=[("nano","神经预演"),("expert_qualification","专家资格"),("baseline","固定基线"),
        ("scan","空间扫描"),("mechanism","机制对照"),("confirmation","独立确认"),
        ("expert_collection","专家数据")]

class SnapshotReader:
    def __init__(self,root=ROOT,alive=process_alive):
        self.root=Path(root).resolve();self.alive=alive;self.cache={}
    def read(self,path):
        try:
            path=inside(self.root,path)
            stat=path.stat(); signature=(stat.st_mtime_ns,stat.st_size)
            cached=self.cache.get(str(path))
            if cached and cached[0]==signature:return cached[1]
            value=read_json(path);self.cache[str(path)]=(signature,value);return value
        except (OSError,ValueError,TypeError):return {}
    def operations(self):
        ops=[]
        for path in (self.root/".runtime/control/operations").glob("*/request.json"):
            request=self.read(path)
            if request:
                try:inside(self.root,request["run"])
                except (ValueError,KeyError):continue
                status=self.read(path.parent/"status.json")
                worker=self.read(path.parent/"worker_identity.json")
                active=self.alive(status.get("child")) or self.alive(status.get("supervisor")) or self.alive(worker)
                ops.append({"dir":path.parent,"request":request,"status":status,"active":active})
        return sorted(ops,key=lambda x:x["request"].get("requested_at",""),reverse=True)
    def runs(self,ops):
        paths={str(p) for p in (self.root/"runs").glob("*") if p.is_dir()
               and p.name.startswith(("campaign_","expert_collection_","student_campaign_","student_pilot_"))}
        paths.update(o["request"]["run"] for o in ops)
        return sorted(paths,reverse=True)
    def snapshot(self,selected=None):
        ops=self.operations();runs=self.runs(ops)
        if selected is None and runs:
            preferred=next((o["request"]["run"] for o in ops if o["active"]),None)
            known_lock=self.read(self.root/".runtime/campaign.lock")
            if preferred is None and self.alive(known_lock) and known_lock.get("run") in runs:
                preferred=known_lock["run"]
            selected=Path(preferred or runs[0])
        selected=inside(self.root,selected) if selected is not None else None
        matching=[o for o in ops if selected is not None and Path(o["request"]["run"])==selected]
        op=matching[0] if matching else None
        lock=self.read(self.root/".runtime/campaign.lock")
        lock_live=self.alive(lock)
        active=bool(op and op["active"])
        manifest=self.read(selected/"manifest.json") if selected else {}
        terminal=self.read(selected/"terminal.json") if selected else {}
        heartbeat=self.read(selected/"heartbeat.json") if selected else {}
        status=self.read(selected/"status.json") if selected else {}
        if not matching and selected and lock_live:
            try:
                if lock.get("run")==str(selected):active=True
                else:
                    active=bool(heartbeat.get("status")=="RUNNING" and
                                (selected/"heartbeat.json").stat().st_mtime>=lock.get("created",float("inf")))
            except OSError:active=False
        stopped=(self.root/"STOP").exists()
        state="READY"
        if terminal:state=terminal.get("status","COMPLETE")
        elif active:state="PAUSE_REQUESTED" if stopped else "RUNNING" if heartbeat.get("status")=="RUNNING" else "STARTING"
        elif selected:
            state=status.get("status") or (op or {}).get("status",{}).get("state") or "INTERRUPTED"
        stages=[]
        cfg=manifest.get("identity",{}).get("config") or self.read(self.root/"configs/research.json")
        spec=self.read(self.root/"configs/expert_collection.json")
        expert_total=38*(spec.get("train_per_condition",4)+spec.get("validation_per_condition",1)+spec.get("test_per_condition",1))+spec.get("home_train_count",24)-spec.get("train_per_condition",4)
        predicted={"nano":16,"expert_qualification":4,"baseline":4*cfg.get("baseline",{}).get("count",20)*cfg.get("baseline",{}).get("repeats",3),
                   "scan":38*2*cfg.get("scan",{}).get("count",20)*cfg.get("scan",{}).get("repeats",1),
                   "mechanism":13*2*cfg.get("mechanism",{}).get("count",20)*cfg.get("mechanism",{}).get("repeats",1),
                   "confirmation":2*cfg.get("confirmation",{}).get("count",100)*cfg.get("confirmation",{}).get("max_conditions",7),
                   "expert_collection":expert_total}
        items=[("expert_collection","专家数据")] if selected and selected.name.startswith("expert_collection_") else STAGES
        current=heartbeat.get("stage","")
        for stage,label in items:
            base=selected if len(items)==1 else selected/stage if selected else None
            gate=self.read(base/"gate.json") if base else {}
            frozen=self.read(base/"jobs.json") if base else {}
            if stage.startswith("expert") and base:
                frozen=self.read(base/"manifest.json").get("jobs",[])
            known=bool(frozen)
            expected=len(frozen) if isinstance(frozen,list) else predicted[stage]
            if not known:expected=predicted[stage]
            directory="receipts" if stage.startswith("expert") else "episodes"
            records=[self.read(p) for p in (base/directory).glob("*.json")] if base else []
            records=[r for r in records if r]
            done=len(records)
            if stage.startswith("expert"):
                good=sum(bool(r.get("quality",{}).get("accepted")) for r in records);valid=done
            else:
                valid=sum(bool(r.get("valid")) for r in records)
                good=sum(bool(r.get("success")) and bool(r.get("valid")) for r in records)
            elapsed=self.read(base/"elapsed.json") if base else {}
            seconds=elapsed.get("elapsed_s",elapsed.get("seconds",0.))
            estate=self.read(base/"heartbeat.json") if base and stage.startswith("expert") else {}
            if elapsed.get("reservation_for"):
                seconds=estate.get("seconds",0.) # reserved attempt budget is not actual elapsed time
            if not terminal and not current and estate and not gate:current=stage
            stages.append({"id":stage,"label":label,"done":done,"expected":expected,"estimated":not known,
                           "success":good,"valid":valid,"seconds":seconds,
                           "state":"PASS" if gate.get("verdict")=="PASS" else "RUN" if current==stage and active else "PENDING"})
        if selected and (selected/"expert_qualification/manifest.json").exists() and not (selected/"expert_qualification/terminal.json").exists():
            current="expert_qualification"
        if manifest.get("stage_plan"):
            stages=self.student_stages(selected,manifest["stage_plan"],current,active)
        error=status.get("error") or (op or {}).get("status",{}).get("error","")
        log=[]
        if op:
            try:
                with open(op["dir"]/"output.log","rb") as f:
                    f.seek(0,2);size=f.tell();f.seek(max(0,size-16384));log=f.read().decode("utf-8",errors="replace").splitlines()[-10:]
            except OSError:pass
        age=None
        if selected and (selected/"heartbeat.json").exists():
            age=max(0,time.time()-(selected/"heartbeat.json").stat().st_mtime)
        return {"run":str(selected) if selected else None,"runs":runs,"state":state,"active":active,
                "any_active":lock_live or any(o["active"] for o in ops),"stage":current,"stages":stages,
                "heartbeat_age":age,"heartbeat":heartbeat,"stop_requested":stopped,"error":error,
                "log":log,"worker":(op or {}).get("status",{}),"root":str(self.root),
                "units_mixed":bool(manifest.get("stage_plan"))}

















    def student_stages(self,run,plan,current,active):
        result=[];terminal=self.read(run/"terminal.json")
        skipped=set(terminal.get("matrix_skipped",[]))
        for node in plan:
            p=run/node["id"];h=self.read(p/"heartbeat.json");t=self.read(p/"terminal.json");g=self.read(p/"gate.json")
            expected=node["expected"];done=0;good=0;valid=0;metric="—"
            if node["kind"]=="train":
                done=h.get("updates",self.read(p/"train_state.json").get("step",0))
                if t:done=t.get("updates",done)
                if h.get("loss") is not None:metric=f"L={h['loss']:.4f}"
                elif t.get("validation_l1") is not None:metric=f"V={t['validation_l1']:.4f}"
                seconds=h.get("elapsed",t.get("elapsed",0.))
            elif node["kind"]=="eval":
                rows=[self.read(f) for f in (p/"episodes").glob("*.json")]
                done=len(rows);valid=sum(bool(x.get("valid")) for x in rows)
                good=sum(bool(x.get("valid")) and bool(x.get("success")) for x in rows)
                metric=f"{good}/{valid}";seconds=self.read(p/"elapsed.json").get("seconds",0)
            elif node["kind"]=="expert":
                rows=[self.read(f) for f in (p/"receipts").glob("*.json")]
                done=len(rows);valid=done;good=sum(bool(x.get("quality",{}).get("accepted")) for x in rows)
                metric=f"{good}/{valid}";seconds=h.get("seconds",0.)
            else:
                done=1 if g.get("verdict")=="PASS" else 0;seconds=0.
            state="SKIPPED" if node["id"] in skipped else "PASS" if t.get("status")=="COMPLETE" or g.get("verdict")=="PASS" else "RUN" if current==node["id"] and active else "PENDING"
            result.append({"id":node["id"],"label":node["label"],"done":done,"expected":expected,
                           "estimated":False,"success":good,"valid":valid,"metric":metric,
                           "seconds":seconds,"state":state})
        return result

