"""Frozen second-stage campaign: real student training and controlled evaluation."""
import time,uuid,datetime,traceback,gc
from pathlib import Path
from .core import ROOT,inside,read_json,write_json,digest,file_hash,conditions,atomic_bytes,write_csv
from .runtime import check_runtime,ProjectLock,require_idle,code_fingerprint,resource_fingerprint,Paused,prepare_local_backbone
from .student_data import DATASET,CELLS,prepare_bundle,select_ids,learning_conditions
from .student_train import train,train_spec,verify_checkpoint
from .student_eval import evaluate,loaded_rows

def suite_spec():
    return {"version":"student-stage-v1","dataset":str(DATASET),
            "dataset_sha256":"786e7c7503210df15e4821220932ea91a7a79a08adcb7cf473b03d983daa178e",
            "n":20,"groups":["current_support","random","stratified"],
            "train_seeds":[101,202,303],"selection_seeds":[901,902,903],
            "training":train_spec(),"pilot_updates":1000,"pilot_count":20,"pilot_seed_base":70000,
            "minimum_pilot_gain":2,"local_count":100,"local_seed_base":34000,
            "final_count":100,"final_seed_base":80000,"eval_hours":24.,
            "local_hours":36.,"oracle_count":20,"oracle_hours":8.,
            "modes":["act_a0","act_a2"],"run_diffusion_student":False,"run_hardware":False}
def validate_suite(c):
    if set(c)!=set(suite_spec()) or c["version"]!="student-stage-v1":raise ValueError("student suite schema")
    from .student_train import validate_train_spec
    validate_train_spec(c["training"])
    if c["n"]!=20 or c["groups"]!=suite_spec()["groups"]:raise ValueError("registered three groups / N20 required")
    if len(c["train_seeds"])!=3 or len(c["selection_seeds"])!=3 or len(set(c["train_seeds"]))!=3:raise ValueError("replicate seeds")
    if c["run_diffusion_student"] or c["run_hardware"]:raise ValueError("Diffusion training/hardware not in this stage")
    if c["modes"]!=["act_a0","act_a2"]:raise ValueError("registered inference modes")
    for k in ("pilot_updates","pilot_count","local_count","final_count","oracle_count"):
        if type(c[k]) is not int or c[k]<1:raise ValueError(k)
    if c["pilot_updates"]>5000 or max(c["pilot_count"],c["local_count"],c["final_count"])>100:raise ValueError("suite budget")
    ranges=[]
    for name in ("pilot","local","final"):
        base=c[name+"_seed_base"];count=c[name+"_count"]
        if type(base) is not int or base<0:raise ValueError("seed base")
        ranges.append(set(range(base,base+count)))
    if ranges[0]&ranges[1] or ranges[0]&ranges[2] or ranges[1]&ranges[2]:raise ValueError("evaluation seed leakage")
    if not 0<=c["minimum_pilot_gain"]<=c["pilot_count"]:raise ValueError("pilot gain")
    for key in ("eval_hours","local_hours","oracle_hours"):
        if not 0<c[key]<=168:raise ValueError(key)
    path=inside(ROOT,c["dataset"])
    if file_hash(path)!=c["dataset_sha256"]:raise ValueError("registered expert dataset changed")
    expert_seeds={r["seed"] for r in read_json(path)["episodes"]}
    if any(s & expert_seeds for s in ranges):raise ValueError("Evaluation seeds overlap expert data")
    if c["oracle_count"]>c["local_count"]:raise ValueError("Oracle cases must be paired with local confirmation")
    if any(type(s) is not int or s<0 for s in c["train_seeds"]+c["selection_seeds"]):raise ValueError("replicate seed type")
    return c

def plan(c,mode):
    out=[{"id":"prepare","label":"数据准备","kind":"prepare","expected":1}]
    if mode=="smoke":
        return out+[{"id":"train_nano","label":"训练预演","kind":"train","expected":150},
                    {"id":"eval_nano","label":"预演评估","kind":"eval","expected":3}]
    out += [{"id":"pilot_train","label":"学生小试","kind":"train","expected":c["pilot_updates"]},
            {"id":"pilot_initial","label":"未训练对照","kind":"eval","expected":c["pilot_count"]},
            {"id":"pilot_eval","label":"小试评估","kind":"eval","expected":c["pilot_count"]}]
    if mode=="pilot":return out
    out += [{"id":"local_confirmation","label":"局部反转确认","kind":"eval","expected":9*c["local_count"]},
            {"id":"oracle","label":"配对专家诊断","kind":"expert","expected":3*c["oracle_count"]}]
    for seed in c["train_seeds"]:
        for group in c["groups"]:
            stem=f"{group}_{seed}";short={"current_support":"CS","random":"RND","stratified":"STR"}[group]
            out += [{"id":"train_"+stem,"label":f"训练 {short}/{seed}","kind":"train","expected":c["training"]["updates"]},
                    {"id":"eval_"+stem,"label":f"评估 {short}/{seed}","kind":"eval","expected":13*len(c["modes"])*c["final_count"]}]
    return out

def run_suite(run,c,mode,config_path):
    validate_suite(c);prepare_local_backbone()
    run=inside(ROOT,run);run.mkdir(parents=True,exist_ok=True)
    identity={"scope":"student","mode":mode,"config":c,"code":code_fingerprint(),
              "resources":resource_fingerprint()}
    manifest={"identity":identity,"config_path":str(config_path),"stage_plan":plan(c,mode)}
    if (run/"manifest.json").exists():
        if read_json(run/"manifest.json")!=manifest:raise ValueError("Student campaign identity drift")
    else:write_json(run/"manifest.json",manifest)
    if (run/"terminal.json").exists():
        verify_suite(run);return read_json(run/"terminal.json")
    event={"status":"RUNNING","stage":"prepare","started":datetime.datetime.now(datetime.timezone.utc).isoformat()}
    def stage(name):
        event.clear();event.update(status="RUNNING",stage=name)
        write_json(run/"heartbeat.json",event,overwrite=True)
    def progress(values):
        stage_name=event["stage"];event.update(values);event["stage"]=stage_name
        event["updated"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(run/"heartbeat.json",event,overwrite=True)
    try:
        bundle_path=prepare_bundle(run/"prepare",Path(c["dataset"]));bundle=read_json(bundle_path)
        if not (run/"prepare/gate.json").exists():write_json(run/"prepare/gate.json",{"verdict":"PASS","bundle":str(bundle_path),"hash":file_hash(bundle_path)})
        pool=[bundle["catalog"][i] for i in bundle["train_ids"]]
        ids=select_ids(pool,"current_support",16,901)
        cfg=dict(c["training"])
        cfg.update(seed=101,updates=150 if mode=="smoke" else c["pilot_updates"],
                   checkpoint_every=100 if mode=="smoke" else max(100,c["pilot_updates"]//2),
                   warmup=15 if mode=="smoke" else min(500,max(1,c["pilot_updates"]//10)))
        name="train_nano" if mode=="smoke" else "pilot_train"
        stage(name);require_idle("cuda",30)
        pilot=train(run/name,bundle_path,ids,cfg,drill=mode=="smoke",progress=progress,validation_cells=["home"])
        home=[conditions()[0]]
        if mode=="smoke":
            stage("eval_nano")
            evaluate(run/"eval_nano",Path(pilot["last_checkpoint"]),home,["act_a0"],71000,3,max_steps=100,hours=1.,progress=progress)
            signal=True;skipped=[]
        else:
            stage("pilot_initial")
            base=evaluate(run/"pilot_initial",run/"pilot_train/checkpoints/step_000000",home,["act_a0"],
                          c["pilot_seed_base"],c["pilot_count"],hours=c["eval_hours"],progress=progress)
            stage("pilot_eval")
            learned=evaluate(run/"pilot_eval",Path(pilot["checkpoint"]),home,["act_a0"],
                             c["pilot_seed_base"],c["pilot_count"],hours=c["eval_hours"],progress=progress)
            signal=learned["successes"]>=base["successes"]+c["minimum_pilot_gain"]
            gate={"learning_signal":signal,"untrained":base["successes"],"trained":learned["successes"],
                  "n":c["pilot_count"],"engineering_gate_not_a_significance_test":True}
            if not (run/"pilot_learning_gate.json").exists():write_json(run/"pilot_learning_gate.json",gate)
            skipped=[]
        if mode=="full":
            focus=[r for r in conditions() if r["id"] in ("home","target_x_p020","joint_x_p020")]
            stage("local_confirmation")
            evaluate(run/"local_confirmation",None,focus,["act_a0","act_a2","diffusion"],
                     c["local_seed_base"],c["local_count"],hours=c["local_hours"],progress=progress,legacy=True)
            from .analysis import paired_table
            pairs=paired_table(loaded_rows(run/"local_confirmation"))
            wanted={("target_x_p020","act_a2","diffusion"),("target_x_p020","act_a0","diffusion"),("joint_x_p020","act_a2","diffusion")}
            primary=[r for r in pairs if (r["condition"],r["a"],r["b"]) in wanted]
            rolling=0
            for rank,row in enumerate(sorted(primary,key=lambda r:r["p_exact"])):
                rolling=max(rolling,min(1,(len(primary)-rank)*row["p_exact"]));row["p_holm3"]=rolling
            if not (run/"local_primary.csv").exists():write_csv(run/"local_primary.csv",primary)
            stage("oracle")
            from .expert_data import collect
            from .expert import expert_config
            jobs=[{"condition":cond,"seed":seed,"split":"diagnostic"}
                  for cond in focus for seed in range(c["local_seed_base"],c["local_seed_base"]+c["oracle_count"])]
            collect(run/"oracle",jobs,expert_config(),hours=c["oracle_hours"])
            if signal:
                for seed,selection_seed in zip(c["train_seeds"],c["selection_seeds"]):
                    for group in c["groups"]:
                        stem=f"{group}_{seed}"
                        ids=select_ids(pool,group,c["n"],selection_seed)
                        cfg=dict(c["training"]);cfg["seed"]=seed
                        stage("train_"+stem);require_idle("cuda",30)
                        learned=train(run/("train_"+stem),bundle_path,ids,cfg,progress=progress)
                        stage("eval_"+stem)
                        evaluate(run/("eval_"+stem),Path(learned["checkpoint"]),learning_conditions(),c["modes"],
                                 c["final_seed_base"],c["final_count"],hours=c["eval_hours"],progress=progress)
            else:
                skipped=[s["id"] for s in plan(c,mode) if s["id"].startswith(("train_current","train_random","train_stratified","eval_current","eval_random","eval_stratified"))]
        stage("report")
        summarize_suite(run,c,mode)
        if code_fingerprint()!=identity["code"] or resource_fingerprint()!=identity["resources"]:
            raise ValueError("Code/source drift during student campaign")
        result={"status":"COMPLETE" if signal or mode=="smoke" else "COMPLETE_WITH_LIMITATIONS",
                "mode":mode,"trained":True,"matrix_skipped":skipped,
                "learning_signal":signal if mode!="smoke" else None,"scope":"student_stage",
                "finished":datetime.datetime.now(datetime.timezone.utc).isoformat()}
        write_json(run/"terminal.json",result)
        write_json(run/"heartbeat.json",dict(result,stage="complete"),overwrite=True)
        return result
    except BaseException as exc:
        failure={"status":"PAUSED" if isinstance(exc,Paused) else "FAILED","stage":event.get("stage"),
                 "error":repr(exc),"traceback":traceback.format_exc()}
        write_json(run/("failure_"+uuid.uuid4().hex+".json"),failure)
        write_json(run/"status.json",failure,overwrite=True);write_json(run/"heartbeat.json",failure,overwrite=True)
        raise

def summarize_suite(run,c,mode):
    rows=[]
    for seed in c["train_seeds"]:
        for group in c["groups"]:
            p=run/f"eval_{group}_{seed}"
            if not (p/"gate.json").exists():continue
            data=loaded_rows(p)
            for variant in c["modes"]:
                for region in ("home","trained20","interpolation10","extrapolation30"):
                    rr=[r for r in data if r["variant"]==variant and
                        (("home" if r["condition"]=="home" else {10:"interpolation10",20:"trained20",30:"extrapolation30"}[round(max(abs(x) for x in r["delta"])*1000)])==region)]
                    valid=[r for r in rr if r["valid"]]
                    rows.append({"group":group,"train_seed":seed,"mode":variant,"region":region,
                                 "success":sum(r["success"] for r in valid),"valid":len(valid),
                                 "rate":sum(r["success"] for r in valid)/len(valid) if valid else None})
    out=run/("report_"+uuid.uuid4().hex);out.mkdir()
    write_csv(out/"matrix_summary.csv",rows)
    text="# Student stage report\\n\\n".replace("\\n","\n")
    text+=f"Mode: {mode}. Data: validated simulation_expert. Real optimizer training performed.\n"
    text+="Checkpoint selection uses only validation trajectories from training locations.\n"
    text+="Final 10/30 mm rollout outcomes never select checkpoints or inference mode.\n"
    text+="Three training replicates are not hundreds of independent trained models.\n"
    if not rows:text+="No formal matrix results yet; inspect pilot_learning_gate and training logs.\n"
    else:
        text+="\n|Group|Seed|Mode|Region|Success/valid|\n|---|---|---|---|---|\n"
        for r in rows:text+=f"|{r['group']}|{r['train_seed']}|{r['mode']}|{r['region']}|{r['success']}/{r['valid']}|\n"
    atomic_bytes(out/"report.md",text.encode())
    write_json(run/"report_pointer.json",{"directory":str(out)},overwrite=True)

def verify_suite(run):
    """Audit archived evidence without requiring today's code to match an old run."""
    run=inside(ROOT,run);m=read_json(run/"manifest.json");terminal=read_json(run/"terminal.json")
    identity=m["identity"];mode=identity["mode"];c=identity["config"]
    expected_plan=plan(c,mode)
    if identity["scope"]!="student" or m["stage_plan"]!=expected_plan or terminal["mode"]!=mode:
        raise ValueError("Student plan identity mismatch")
    skipped=terminal.get("matrix_skipped",[])
    matrix=[s["id"] for s in expected_plan if s["id"].startswith(
        ("train_current","train_random","train_stratified","eval_current","eval_random","eval_stratified"))]
    signal=terminal["learning_signal"]
    allowed=matrix if mode=="full" and signal is False else []
    if sorted(skipped)!=sorted(allowed):
        raise ValueError("Illegal skipped stages")
    status="COMPLETE_WITH_LIMITATIONS" if mode!="smoke" and signal is False else "COMPLETE"
    if terminal["status"]!=status:raise ValueError("Terminal status mismatch")
    if mode!="smoke":
        learning=read_json(run/"pilot_learning_gate.json")
        base=read_json(run/"pilot_initial/gate.json")
        learned=read_json(run/"pilot_eval/gate.json")
        actual=learned["successes"]>=base["successes"]+c["minimum_pilot_gain"]
        if (learning["learning_signal"]!=actual or signal!=actual or learning["n"]!=c["pilot_count"]
            or learning["untrained"]!=base["successes"] or learning["trained"]!=learned["successes"]):
            raise ValueError("Pilot learning gate mismatch")
    from .workflow import verify_records
    for stage in expected_plan:
        if stage["id"] in skipped:continue
        p=run/stage["id"]
        if stage["kind"]=="train":
            t=read_json(p/"terminal.json");training=read_json(p/"manifest.json")
            if t["updates"]!=stage["expected"] or not t["trained"] or t["status"]!="COMPLETE":
                raise ValueError("Incomplete training "+stage["id"])
            if training["code"]!=identity["code"] or t["identity_hash"]!=digest(training):
                raise ValueError("Training identity mismatch")
            for key in ("checkpoint","last_checkpoint"):
                cp=inside(p/"checkpoints",t[key]);receipt=verify_checkpoint(cp)
                if receipt["identity_hash"]!=digest(training):raise ValueError("Checkpoint identity mismatch")
                if key=="last_checkpoint" and receipt["step"]!=stage["expected"]:
                    raise ValueError("Last checkpoint update mismatch")
        elif stage["kind"]=="eval":
            jobs=read_json(p/"jobs.json");ev=read_json(p/"manifest.json");gate=read_json(p/"gate.json")
            if len(jobs)!=stage["expected"] or len({j["key"] for j in jobs})!=len(jobs):
                raise ValueError("Evaluation job count mismatch")
            if digest(jobs)!=ev["jobs_hash"] or digest(jobs)!=gate["jobs_hash"] or ev["code"]!=identity["code"]:
                raise ValueError("Evaluation identity mismatch")
            actual=verify_records(p,jobs)
            if actual["verdict"]!="PASS" or any(gate[k]!=actual[k] for k in ("expected","observed","valid","successes","verdict")):
                raise ValueError("Incomplete or inconsistent evaluation")
        elif stage["kind"]=="expert":
            from .expert_data import verify_collection
            if verify_collection(p)["attempted"]!=stage["expected"]:raise ValueError("Expert attempt count")
        else:
            gate=read_json(p/"gate.json")
            if gate["verdict"]!="PASS" or file_hash(inside(p,gate["bundle"]))!=gate["hash"]:
                raise ValueError("Data prepare gate")
    report=inside(run,read_json(run/"report_pointer.json")["directory"])
    if not (report/"report.md").is_file() or not (report/"matrix_summary.csv").is_file():
        raise ValueError("Missing report artifacts")
    return {"verdict":"PASS","mode":mode,"matrix_skipped":skipped}



def dispatch(args):
    cfg=ROOT/"configs/student.json" if args.config==str(ROOT/"configs/research.json") else inside(ROOT,args.config)
    if args.command=="student-init":
        write_json(cfg,suite_spec());print(cfg);return 0
    if args.command=="student-verify":
        if not args.run:raise ValueError("--run required")
        print(verify_suite(args.run));return 0
    mode={"student-smoke":"smoke","student-pilot":"pilot","student-launch":"full"}[args.command]
    if mode=="full" and args.confirm!="RELAUNCH":raise ValueError("完整学生阶段等待“再度发车”：需要RELAUNCH")
    if mode=="pilot" and args.confirm!="TRAIN":raise ValueError("真实pilot需要TRAIN")
    c=validate_suite(read_json(cfg))
    prefix={"smoke":"student_smoke_","pilot":"student_pilot_","full":"student_campaign_"}[mode]
    run=inside(ROOT,args.run) if args.run else ROOT/"runs"/(prefix+datetime.datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8])
    with ProjectLock(run=run):
        require_idle("cuda",0 if mode=="smoke" else 30)
        print(f"RUN={run}",flush=True)
        result=run_suite(run,c,mode,cfg)
        print(result)
    return 0





