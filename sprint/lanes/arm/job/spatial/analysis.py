"""Descriptive inference with seed-level aggregation; never claims causality."""
import math
import statistics
from collections import defaultdict
from .core import wilson,paired,write_json,write_csv,atomic_bytes,ROOT

def cluster_interval(rows,seed=73001,reps=2000):
    grouped=defaultdict(list)
    for r in rows:
        if r["valid"]: grouped[r["seed"]].append(float(r["success"]))
    means=[sum(v)/len(v) for v in grouped.values()]
    if not means: return None,None
    # Independent environment-seed means are bounded [0,1].
    # Hoeffding avoids degenerate bootstrap intervals at all-zero/all-one outcomes.
    h=math.sqrt(math.log(40)/(2*len(means)))
    mean=sum(means)/len(means)
    return max(0.,mean-h),min(1.,mean+h)

def summarize(rows,tau=.8):
    groups=defaultdict(list)
    for row in rows: groups[(row["variant"],row["condition"])].append(row)
    summary=[]
    for (variant,condition),group in sorted(groups.items()):
        valid=[r for r in group if r["valid"]]
        by_seed=defaultdict(list)
        for r in valid: by_seed[r["seed"]].append(float(r["success"]))
        means=[sum(v)/len(v) for v in by_seed.values()]
        rate=sum(means)/len(means) if means else None
        repeated=any(len(v)>1 for v in by_seed.values())
        lo,hi=cluster_interval(group) if repeated else wilson(sum(r["success"] for r in valid),len(valid))
        classification=("unknown" if lo is None else "evidence_reliable" if lo>=tau
                        else "evidence_below_threshold" if hi<tau else "uncertain")
        summary.append({"variant":variant,"condition":condition,"episodes":len(group),
                        "valid_rollouts":len(valid),"independent_initial_states":len(by_seed),
                        "successes":sum(r["success"] for r in valid),"rate":rate,"lower":lo,"upper":hi,
                        "interval":"seed_mean_Hoeffding95_conservative" if repeated else "Wilson95",
                        "classification":classification,"initial_excluded":len(group)-len(valid),
                        "mean_wall_s":statistics.mean(r["wall_s"] for r in group),
                        "mean_final_dxy":statistics.mean(r["final_dxy"] for r in group)})
    return summary

def paired_table(rows):
    groups=defaultdict(dict)
    for r in rows:
        groups[(r["condition"],r["variant"])][(r["seed"],r["repeat"])]=r
    result=[]
    names=sorted({r["variant"] for r in rows})
    for cond in sorted({r["condition"] for r in rows}):
        for i,a in enumerate(names):
            for b in names[i+1:]:
                aa=groups[(cond,a)]; bb=groups[(cond,b)]
                keys=[k for k in aa.keys()&bb.keys() if aa[k]["valid"] and bb[k]["valid"]]
                if not keys: continue
                aonly=sum(aa[k]["success"] and not bb[k]["success"] for k in keys)
                bonly=sum(bb[k]["success"] and not aa[k]["success"] for k in keys)
                repeated=len({k[0] for k in keys})!=len(keys)
                result.append({"condition":cond,"a":a,"b":b,"paired_rollouts":len(keys),
                               "paired_initial_states":len({k[0] for k in keys}),
                               "a_only":aonly,"b_only":bonly,
                               "p_exact":None if repeated else paired(aonly,bonly),
                               "note":"repeated seeds: McNemar not applied" if repeated else "exploratory unadjusted"})
    return result

def report_stage(out,rows,tau=.8,root=ROOT,plots=True):
    from .core import inside
    out=inside(root,out)
    out.mkdir(parents=True,exist_ok=False)
    summary=summarize(rows,tau)
    write_csv(out/"episodes.csv",rows,root)
    write_csv(out/"summary.csv",summary,root)
    write_csv(out/"paired.csv",paired_table(rows),root)
    lines=["# Stage analysis","",
           "Observed checkpoints and conditions only. No architecture superiority or causal claim.",
           "Repeated inference is clustered by environment seed; not independent training replication.",
           "Axes are discrete samples, not a continuous certified region. Unknown feasibility is retained.",
           "Initial-success exclusions differ across conditions; paired analyses use common valid states.","",
           "|Variant|Condition|Success/valid|Rate|Interval|","|---|---|---|---|---|"]
    for r in summary:
        rate="unknown" if r["rate"] is None else f'{r["rate"]:.3f}'
        interval="unknown" if r["lower"] is None else f'[{r["lower"]:.3f}, {r["upper"]:.3f}]'
        lines.append(f'|{r["variant"]}|{r["condition"]}|{r["successes"]}/{r["valid_rollouts"]}|{rate}|{interval}|')
    atomic_bytes(out/"report.md",("\n".join(lines)+"\n").encode(),root)
    if plots and summary:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from .core import conditions
        lookup={x["id"]:x for x in conditions()}
        fig,axes=plt.subplots(3,2,figsize=(12,11),sharey=True)
        for ki,kind in enumerate(("object","target","joint")):
            for axis in (0,1):
                ax=axes[ki,axis]
                for variant in sorted({r["variant"] for r in summary}):
                    pts=[]
                    for r in summary:
                        c=lookup[r["condition"]]
                        if r["variant"]==variant and r["rate"] is not None and (c["kind"]=="home" or
                           (c["kind"]==kind and c["delta"][1-axis]==0 and c["delta"][axis]!=0)):
                            pts.append((1000*c["delta"][axis],r))
                    pts.sort(key=lambda x:x[0])
                    if pts:
                        ax.errorbar([p[0] for p in pts],[p[1]["rate"] for p in pts],
                                    yerr=[[max(0,p[1]["rate"]-p[1]["lower"]) for p in pts],
                                          [max(0,p[1]["upper"]-p[1]["rate"]) for p in pts]],
                                    fmt="o-",label=variant,capsize=2)
                ax.axhline(tau,color="grey",linestyle="--"); ax.set_ylim(-.05,1.05)
                ax.set_title(f"{kind} / {'xy'[axis]} displacement (mm)"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out/"discrete_curves.png",dpi=150); plt.close(fig)
    return summary

def diagnostics(rows):
    # Translation-following slope is descriptive; uncertain feasibility and path changes remain confounds.
    groups=defaultdict(list)
    for r in rows:
        if r.get("kind")=="target" and r["valid"]: groups[r["variant"]].append(r)
    result={}
    for v,group in groups.items():
        axes=[]
        for axis in (0,1):
            samples=[r for r in group if r["delta"][axis]!=0]
            x=[r["delta"][axis] for r in samples]
            # final relative error + target displacement gives final position relative to home.
            y=[r.get("final_dx" if axis==0 else "final_dy",0)+r["delta"][axis] for r in samples]
            if len(x)>1 and statistics.pvariance(x)>0:
                mx=statistics.mean(x); my=statistics.mean(y)
                slope=sum((a-mx)*(b-my) for a,b in zip(x,y))/sum((a-mx)**2 for a in x)
            else: slope=None
            axes.append({"axis":"xy"[axis],"endpoint_response_slope":slope,"n":len(samples)})
        result[v]=axes
    return {"status":"DESCRIPTIVE_ONLY","target_response":result,
            "limitations":["First-hit stopping can confound endpoint comparison.",
                           "A slope alone does not establish target blindness.",
                           "Joint shifts do not translate robot or camera.",
                           "10 mm shifts are below the 15 mm success tolerance."]}






