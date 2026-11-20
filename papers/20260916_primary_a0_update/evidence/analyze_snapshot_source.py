"""Immutable completed-A0 analysis; read-only with respect to the active campaign."""
from pathlib import Path
import json,csv,hashlib,datetime,collections,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(r"C:\Users\28389\Desktop\doastraforgpt")
RUN=ROOT/"runs/student_campaign_20260910_095428_89133ce2"
OUT=Path(__file__).resolve().parent
if (OUT/"snapshot.json").exists():raise RuntimeError("Preserve snapshot; use a new output directory")
for d in ("tables","figures"):(OUT/d).mkdir(exist_ok=True)
hashes={}
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 b=p.read_bytes();hashes[str(p.relative_to(ROOT))]=hashlib.sha256(b).hexdigest();return json.loads(b.decode("utf-8-sig"))
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def csvout(name,rr):
 with (OUT/"tables"/name).open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
start=datetime.datetime.now(datetime.timezone.utc).isoformat()
# Freeze each directory listing before reading records written later by the live worker.
frozen={}
for group in ("current_support","random","stratified"):
 for seed in (101,202,303):
  p=RUN/f"eval_{group}_{seed}"
  frozen[group,seed]=sorted((p/"episodes").glob("*.json"))
rows=[];stages=[];training=[];regional=[]
for (group,seed),paths in frozen.items():
 p=RUN/f"eval_{group}_{seed}";jobs=read(p/"jobs.json");lookup={j["key"]:j for j in jobs};ev=read(p/"manifest.json")
 assert digest(jobs)==ev["jobs_hash"] and len(jobs)==2600
 rr=[]
 for path in paths:
  r=read(path);j=lookup[r["key"]]
  assert path.stem==r["key"] and r["job_hash"]==digest(j)
  assert r["variant"]==j["variant"] and r["condition"]==j["condition"]["id"] and r["seed"]==j["seed"]
  rr.append(r)
 assert len({r["key"] for r in rr})==len(rr)
 gate=read(p/"gate.json") if (p/"gate.json").exists() else None
 if gate:
  assert gate["verdict"]=="PASS" and gate["observed"]==len(rr)==2600
  assert gate["valid"]==sum(r["valid"] for r in rr)
  assert gate["successes"]==sum(r["valid"] and r["success"] for r in rr)
 a0=[r for r in rr if r["variant"]=="act_a0"]
 a0jobs=[j for j in jobs if j["variant"]=="act_a0"]
 assert len(a0)==1300 and {r["key"] for r in a0}=={j["key"] for j in a0jobs},"Incomplete A0"
 t=read(RUN/f"train_{group}_{seed}/terminal.json");tm=read(RUN/f"train_{group}_{seed}/manifest.json")
 assert t["status"]=="COMPLETE" and t["updates"]==5000 and t["identity_hash"]==digest(tm)
 cp=Path(t["checkpoint"]);receipt=read(cp/"checkpoint.json")
 assert receipt["identity_hash"]==digest(tm)
 training.append(dict(group=group,training_seed=seed,updates=t["updates"],selected_step=receipt["step"],validation_l1=t["validation_l1"],training_minutes=t["elapsed"]/60,checkpoint=str(cp)))
 stages.append(dict(group=group,training_seed=seed,recorded=len(rr),expected=2600,gate_pass=gate is not None,a0_recorded=len(a0),a2_recorded=len(rr)-len(a0)))
 for r in rr:
  rows.append(dict(group=group,training_seed=seed,**r))
 for mode in ("act_a0","act_a2"):
  mr=[r for r in rr if r["variant"]==mode]
  if len(mr)!=1300:continue
  assert len({r["condition"] for r in mr})==13
  for region in ("home","interp10","train20","extra30"):
   part=[r for r in mr if ("home" if r["condition"]=="home" else {"010":"interp10","020":"train20","030":"extra30"}[r["condition"][-3:]])==region]
   valid=[r for r in part if r["valid"]];by=collections.defaultdict(list)
   for r in valid:by[r["condition"]].append(r["success"])
   regional.append(dict(group=group,training_seed=seed,mode=mode,region=region,
     successes=sum(r["success"] for r in valid),valid=len(valid),excluded=len(part)-len(valid),
     pooled_rate=sum(r["success"] for r in valid)/len(valid),macro_rate=float(np.mean([np.mean(v) for v in by.values()]))))
summary=[];effects=[]
for group in ("current_support","random","stratified"):
 for region in ("home","interp10","train20","extra30"):
  part=[r for r in regional if r["group"]==group and r["mode"]=="act_a0" and r["region"]==region]
  assert len(part)==3
  values=[r["macro_rate"] for r in part]
  summary.append(dict(group=group,region=region,trained_models=3,successes=sum(r["successes"] for r in part),valid=sum(r["valid"] for r in part),
    mean_macro=float(np.mean(values)),sd_across_runs=float(np.std(values,ddof=1)),min_macro=min(values),max_macro=max(values)))
for seed in (101,202,303):
 for region in ("home","interp10","train20","extra30"):
  dd={r["group"]:r for r in regional if r["mode"]=="act_a0" and r["training_seed"]==seed and r["region"]==region}
  for baseline in ("current_support","random"):
   effects.append(dict(training_seed=seed,region=region,contrast="stratified_minus_"+baseline,difference_pp=100*(dd["stratified"]["macro_rate"]-dd[baseline]["macro_rate"])))
# Verify common valid initial-state sets, rather than assuming the same denominators.
for condition in sorted({r["condition"] for r in rows if r["variant"]=="act_a0"}):
 sets=[{r["seed"] for r in rows if r["group"]==g and r["training_seed"]==s and r["variant"]=="act_a0" and r["condition"]==condition and r["valid"]}
       for g in ("current_support","random","stratified") for s in (101,202,303)]
 assert all(x==sets[0] for x in sets)
csvout("regional_counts.csv",regional);csvout("a0_summary.csv",summary);csvout("a0_paired_run_effects.csv",effects)
csvout("stage_status.csv",stages);csvout("training_selection.csv",training)
csvout("frozen_records.csv",[dict(group=r["group"],training_seed=r["training_seed"],mode=r["variant"],condition=r["condition"],reset_seed=r["seed"],key=r["key"],valid=r["valid"],success=r["success"]) for r in rows])
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
colors=["#2563a6","#de8a23","#29826c"];names=["Home-only","Random","Balanced"]
fig,axs=plt.subplots(1,4,figsize=(12,4.3),sharey=True)
for ax,reg,label in zip(axs,("home","interp10","train20","extra30"),("Home","Goal ±10 mm","Goal ±20 mm","Goal ±30 mm")):
 for gi,(g,col) in enumerate(zip(("current_support","random","stratified"),colors)):
  rr=sorted([r for r in regional if r["group"]==g and r["mode"]=="act_a0" and r["region"]==reg],key=lambda r:r["training_seed"])
  val=[r["macro_rate"] for r in rr]
  ax.plot([gi-.15,gi,gi+.15],val,"o",color=col,ms=6)
  ax.plot([gi-.22,gi+.22],[np.mean(val)]*2,color=col,lw=2)
 ax.set_xticks(range(3),["Home","Random","Balanced"],rotation=35,ha="right");ax.set_title(label);ax.set_ylim(0,.65);ax.grid(axis="y",alpha=.2)
axs[0].set_ylabel("Condition-macro success probability")
fig.suptitle("Complete A0 block: dots = training seeds 101, 202, 303; bars = means",fontsize=11);fig.tight_layout()
for ext in ("png","svg","pdf"):fig.savefig(OUT/"figures"/("a0_all_seeds."+ext),dpi=300,bbox_inches="tight")
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4.3),sharey=True)
for ax,contrast,title in zip(axs,("stratified_minus_current_support","stratified_minus_random"),("Balanced − home-only","Balanced − random")):
 for seed,col in zip((101,202,303),colors):
  pp=[next(r["difference_pp"] for r in effects if r["training_seed"]==seed and r["contrast"]==contrast and r["region"]==reg) for reg in ("home","interp10","train20","extra30")]
  ax.plot(range(4),pp,"o-",label=f"Seed {seed}",color=col)
 ax.axhline(0,color="black",lw=.8);ax.set_xticks(range(4),["Home","±10","±20","±30"]);ax.set_title(title);ax.grid(axis="y",alpha=.2);ax.set_xlabel("Goal displacement (mm)")
axs[0].set_ylabel("Within-run contrast (percentage points)");axs[1].legend();fig.tight_layout()
for ext in ("png","svg","pdf"):fig.savefig(OUT/"figures"/("a0_run_contrasts."+ext),dpi=300,bbox_inches="tight")
plt.close(fig)
snapshot=dict(started_utc=start,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_run=str(RUN),
 recorded=sum(r["recorded"] for r in stages),expected=23400,a0_complete=True,a0_recorded=11700,
 stages=stages,training=training,summary=summary,effects=effects,
 campaign_terminal_at_end=(RUN/"terminal.json").exists(),
 audit="JSON identities, jobs, gate counts, common valid A0 reset sets, training manifest and checkpoint receipt identities. No full checkpoint file rehash or NPZ replay.",
 scope="A0 is complete for all nine students; incomplete A2 results are retained as a monitoring snapshot only.")
(OUT/"snapshot.json").write_text(json.dumps(snapshot,indent=2),encoding="utf8")
(OUT/"input_sha256.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")
print(json.dumps({"recorded":snapshot["recorded"],"stages":stages,"summary":summary,"effects":effects},indent=2),flush=True)

