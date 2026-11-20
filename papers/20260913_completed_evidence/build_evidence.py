"""Read-only research snapshot, numerical audit, and publication figures. CPU only."""
from pathlib import Path
import os,json,hashlib,csv,math,datetime,collections,html,sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(r"C:\Users\28389\Desktop\doastraforgpt")
OUT=Path(__file__).resolve().parent
OLD=ROOT/"runs/campaign_20260906_133552_3b44e6f2"
NEW=ROOT/"runs/student_campaign_20260910_095428_89133ce2"
for d in ("figures","tables","evidence"): (OUT/d).mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
 "axes.spines.right":False,"svg.fonttype":"none","pdf.fonttype":42,"savefig.dpi":300})
provenance={}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def read(p):
 p=Path(p);provenance[str(p.relative_to(ROOT))]=sha(p)
 return json.loads(p.read_text(encoding="utf-8-sig"))
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def write(name,v): (OUT/name).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding="utf-8")
def csvout(name,rows):
 with (OUT/"tables"/name).open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def wilson(k,n):
 z=1.96;p=k/n;d=1+z*z/n;mid=(p+z*z/(2*n))/d;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return mid-half,mid+half
def pair(b,c):
 n=b+c
 return min(1.,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n) if n else 1.
def audited(stage):
 jobs=read(stage/"jobs.json");gate=read(stage/"gate.json")
 assert gate["verdict"]=="PASS"
 assert {p.stem for p in (stage/"episodes").glob("*.json")}=={j["key"] for j in jobs}
 rows=[]
 for job in jobs:
  r=read(stage/"episodes"/(job["key"]+".json"))
  assert r["key"]==job["key"] and r["job_hash"]==digest(job)
  assert r["seed"]==job["seed"] and r["variant"]==job["variant"] and r["condition"]==job["condition"]["id"]
  rows.append(r)
 assert len(rows)==gate["observed"]==gate["expected"]
 assert sum(r["valid"] for r in rows)==gate["valid"]
 assert sum(r["valid"] and r["success"] for r in rows)==gate["successes"]
 return rows
def summaries(rows):
 groups=collections.defaultdict(list)
 for r in rows:groups[r["variant"],r["condition"]].append(r)
 result=[]
 for (v,c),rr in sorted(groups.items()):
  valid=[r for r in rr if r["valid"]];k=sum(r["success"] for r in valid);n=len(valid);lo,hi=wilson(k,n)
  result.append(dict(variant=v,condition=c,success=k,n=n,rate=k/n,lower=lo,upper=hi,
   excluded=len(rr)-n,wall_mean_s=float(np.mean([r["wall_s"] for r in valid]))))
 return result
def savefig(name,fig):
 for ext in ("svg","png","pdf"):fig.savefig(OUT/"figures"/(name+"."+ext),bbox_inches="tight")
 plt.close(fig)
data={}
for name in ("baseline","scan","mechanism","confirmation"):
 print("Audit",name,flush=True);data[name]=audited(OLD/name)
for name in ("local_confirmation","eval_current_support_101","eval_random_101","eval_stratified_101"):
 print("Audit",name,flush=True);data[name]=audited(NEW/name)
for name,rows in data.items():csvout(name+".csv",summaries(rows))
read(NEW/"manifest.json");read(OLD/"manifest.json")
dataset=read(OLD/"expert_collection/dataset.json");oracle=read(NEW/"oracle/terminal.json")
# Check receipt identities and accepted membership; this is not full NPZ replay verification.
receipts=[read(p) for p in sorted((OLD/"expert_collection/receipts").glob("*.json"))]
assert len(receipts)==248 and len(dataset["episodes"])==243
local=summaries(data["local_confirmation"])
comparisons=[]
for cond,a,b in [("target_x_p020","act_a0","diffusion"),("target_x_p020","act_a2","diffusion"),("joint_x_p020","act_a2","diffusion")]:
 aa={r["seed"]:r for r in data["local_confirmation"] if r["condition"]==cond and r["variant"]==a and r["valid"]}
 bb={r["seed"]:r for r in data["local_confirmation"] if r["condition"]==cond and r["variant"]==b and r["valid"]}
 keys=sorted(aa.keys()&bb.keys());ba=sum(aa[k]["success"] and not bb[k]["success"] for k in keys)
 bc=sum(bb[k]["success"] and not aa[k]["success"] for k in keys)
 comparisons.append(dict(condition=cond,a=a,b=b,paired_n=len(keys),a_only=ba,b_only=bc,p_exact=pair(ba,bc)))
roll=0
for i,r in enumerate(sorted(comparisons,key=lambda r:r["p_exact"])):
 roll=max(roll,min(1.,(3-i)*r["p_exact"]));r["p_holm3"]=roll
csvout("local_primary_recomputed.csv",comparisons)
# Figure 1: conceptual schematic, explicitly not a measured environment image.
fig,ax=plt.subplots(figsize=(11,2.7));ax.axis("off")
boxes=[("Fixed policies","ACT A0 / A2\nDiffusion DDPM"),("Spatial probes","Object / goal / joint\nExplore -> confirm"),("Simulator expert","Physics-based actions\nQuality + replay gates"),("ACT students","20 demonstrations\nHome / random / balanced")]
for i,(title,txt) in enumerate(boxes):
 x=.02+i*.25
 ax.text(x+.1,.6,title+"\n\n"+txt,ha="center",va="center",transform=ax.transAxes,
  bbox=dict(boxstyle="round,pad=.7",fc=["#e8edf5","#e3f0ef","#f7ecd9","#efe7f4"][i],ec="#64748b"))
 if i<3:ax.annotate("",xy=(x+.25,.6),xytext=(x+.205,.6),xycoords="axes fraction",arrowprops=dict(arrowstyle="->"))
ax.text(.5,.08,"Completed confirmation + completed seed-101 student block; later replicates excluded",ha="center",transform=ax.transAxes)
savefig("fig1_design",fig)
# Figure 2: discrete spatial scan heatmap. No interpolation.
fig,axes=plt.subplots(3,2,figsize=(10,6.8),sharex=True)
scan={(r["variant"],r["condition"]):r for r in summaries(data["scan"])}
mm=[-40,-20,-10,10,20,40]
for ki,kind in enumerate(("object","target","joint")):
 for ai,axis in enumerate("xy"):
  ax=axes[ki,ai];mat=np.empty((2,6))
  for vi,v in enumerate(("act_a2","diffusion")):
   for j,m in enumerate(mm):
    c=f"{kind}_{axis}_{'m' if m<0 else 'p'}{abs(m):03d}";r=scan[v,c];mat[vi,j]=r["rate"]
    ax.text(j,vi,f'{r["success"]}/{r["n"]}',ha="center",va="center",color="white" if r["rate"]<.45 else "black",fontsize=9)
  im=ax.imshow(mat,vmin=0,vmax=1,cmap="viridis",aspect="auto")
  ax.set_yticks([0,1],["ACT A2","Diffusion"]);ax.set_xticks(range(6),mm);ax.set_title(f"{kind.capitalize()} translation: {axis}")
  if ki==2:ax.set_xlabel("Displacement (mm)")
fig.subplots_adjust(right=.89,hspace=.55);cax=fig.add_axes([.92,.16,.017,.68]);fig.colorbar(im,cax=cax,label="Success probability")
savefig("fig2_spatial_scan",fig)
# Figure 3: all local confirmation units with pointwise Wilson intervals.
fig,ax=plt.subplots(figsize=(9,4.7));colors=["#2563a6","#de8a23","#29826c"]
for i,v in enumerate(("act_a0","act_a2","diffusion")):
 rr=[next(r for r in local if r["variant"]==v and r["condition"]==c) for c in ("home","target_x_p020","joint_x_p020")]
 x=np.arange(3)+(i-1)*.22;y=np.array([r["rate"] for r in rr])
 ax.errorbar(x,y,yerr=[y-np.array([r["lower"] for r in rr]),np.array([r["upper"] for r in rr])-y],
  fmt="o",capsize=4,color=colors[i],label=["ACT A0","ACT A2","Diffusion"][i])
 for xx,r in zip(x,rr):ax.annotate(f'{r["success"]}/100',(xx,r["rate"]),xytext=(0,12 if i!=1 else -19),textcoords="offset points",ha="center",fontsize=8)
ax.set_xticks(range(3),["Home","Goal +20 mm (x)","Joint +20 mm (x)"]);ax.set_ylabel("Success probability")
ax.set_ylim(0,1);ax.grid(axis="y",alpha=.2);ax.legend(loc="upper center",ncol=3)
savefig("fig3_local_confirmation",fig)
# Figure 4: completed seed block only, condition-standardized macro means.
student=[]
for group in ("current_support","random","stratified"):
 rows=data["eval_"+group+"_101"]
 for v in ("act_a0","act_a2"):
  for region in ("home","interp10","train20","extra30"):
   rr=[r for r in rows if r["variant"]==v and ("home" if r["condition"]=="home" else {"010":"interp10","020":"train20","030":"extra30"}[r["condition"][-3:]])==region]
   vv=[r for r in rr if r["valid"]];by=collections.defaultdict(list)
   for r in vv:by[r["condition"]].append(r)
   macro=float(np.mean([np.mean([r["success"] for r in vvv]) for vvv in by.values()]))
   student.append(dict(group=group,training_seed=101,variant=v,region=region,success=sum(r["success"] for r in vv),n=len(vv),pooled_rate=sum(r["success"] for r in vv)/len(vv),macro_rate=macro))
csvout("student_seed101.csv",student)
fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
for ax,v in zip(axes,("act_a0","act_a2")):
 for j,g in enumerate(("current_support","random","stratified")):
  rr=[next(r for r in student if r["group"]==g and r["variant"]==v and r["region"]==reg) for reg in ("home","interp10","train20","extra30")]
  ax.bar(np.arange(4)+(j-1)*.25,[r["macro_rate"] for r in rr],width=.24,label=["Home-only","Random","Balanced"][j],color=colors[j])
 ax.set_xticks(range(4),["Home","±10 mm","±20 mm","±30 mm"]);ax.set_title(v.replace("act_","ACT ").upper()+"; training seed 101")
 ax.set_ylim(0,.6);ax.grid(axis="y",alpha=.15);ax.set_xlabel("Goal translation region")
axes[0].set_ylabel("Condition-macro success rate");axes[1].legend(fontsize=9)
fig.suptitle("Exploratory: one trained model per group; no across-training-seed uncertainty",fontsize=11)
fig.tight_layout();savefig("fig4_student_coverage",fig)
# Figure 5: actual recorded expert frames, deterministic selection (smallest home train seed).
example=min((r for r in dataset["episodes"] if r["cell"]=="home" and r["split"]=="train"),key=lambda r:(r["seed"],r["id"]))
p=Path(example["path"]);assert sha(p)==example["sha256"];provenance[str(p.relative_to(ROOT))]=sha(p)
with np.load(p,allow_pickle=False) as z:
 indices=[0,len(z["cam_top"])//2,len(z["cam_top"])-1]
 fig,axes=plt.subplots(2,3,figsize=(9,6))
 for i,k in enumerate(("cam_top","cam_side")):
  for j,t in enumerate(indices):
   axes[i,j].imshow(z[k][t]);axes[i,j].axis("off");axes[i,j].set_title(f'{k}; frame {t}',fontsize=10)
 fig.suptitle(f"Recorded simulator expert demonstration: home, seed {example['seed']}",fontsize=12)
 fig.tight_layout();savefig("fig5_recorded_expert",fig)
write("evidence/expert_figure_source.json",dict(id=example["id"],seed=example["seed"],path=str(p),sha256=example["sha256"],frames=indices))
# Figure 6: raw actual update losses, no smoothing or invented iterations.
fig,ax=plt.subplots(figsize=(9,4))
trainmeta={}
for g,col in zip(("current_support","random","stratified"),colors):
 stage=NEW/("train_"+g+"_101");term=read(stage/"terminal.json");manifest=read(stage/"manifest.json")
 assert term["updates"]==5000
 values={}
 for p in sorted((stage/"logs").glob("*.jsonl")):
  provenance[str(p.relative_to(ROOT))]=sha(p)
  for line in p.read_text(encoding="utf-8-sig").splitlines():
   r=json.loads(line)
   if "loss" in r:
    step=r["updates"]
    if step in values: assert abs(values[step]-r["loss"])<1e-6, "Ambiguous repeated update"
    values[step]=r["loss"]
 ax.plot(sorted(values),[values[k] for k in sorted(values)],lw=.6,alpha=.7,label=g,color=col)
 trainmeta[g]={"terminal":term,"manifest":manifest,"logged_updates":len(values)}
ax.set_yscale("log");ax.set_xlabel("Optimizer update");ax.set_ylabel("Training objective (log scale)")
ax.set_title("Actual ACT training logs; seed 101");ax.legend();savefig("fig6_training_curves",fig)
write("evidence/train_metadata.json",trainmeta)
state=read(NEW/"heartbeat.json")
counts=[dict(stage=k,records=len(v),valid=sum(r["valid"] for r in v),success=sum(r["valid"] and r["success"] for r in v)) for k,v in data.items()]
csvout("audited_counts.csv",counts)
write("evidence/snapshot.json",dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),active_state_observed=state,
 included=list(data),excludes="All incomplete student stages and all seed-202/303 results, including completed training without complete paired group block.",
 audit_scope="All included episode JSON identities, job hashes and gate counts; one figure NPZ hash. No full trace replay or full NPZ rehash.",
 expert_accepted=len(dataset["episodes"]),expert_attempted=len(receipts),expert_by_split=dict(collections.Counter(r["split"] for r in dataset["episodes"])),
 oracle=oracle,counts=counts,local_primary=comparisons))
write("evidence/input_sha256.json",provenance)
print("Figures and numerical audit complete",flush=True)

