from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
O=Path(__file__).resolve().parent
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","pdf.fonttype":42})
def save(name,fig):
 for ext in ("png","svg","pdf"):fig.savefig(O/"figures"/(name+"."+ext),bbox_inches="tight",dpi=300)
 plt.close(fig)
fig,ax=plt.subplots(figsize=(11.5,2.7));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")
items=[("Fixed policies","ACT A0 / A2\nDiffusion DDPM"),("Spatial probes","Object / goal / joint\nExplore → confirm"),("Simulator expert","Physics-based actions\nQuality + replay gates"),("ACT students","20 demonstrations\nHome / random / balanced")]
for i,(title,sub) in enumerate(items):
 x=.01+i*.253
 box=FancyBboxPatch((x,.35),.215,.5,boxstyle="round,pad=.009",fc=["#e8edf5","#e3f0ef","#f7ecd9","#efe7f4"][i],ec="#64748b")
 ax.add_patch(box);ax.text(x+.1075,.72,title,ha="center",va="center",weight="bold",fontsize=10)
 ax.text(x+.1075,.49,sub,ha="center",va="center",fontsize=9)
 if i<3:ax.annotate("",xy=(x+.241,.60),xytext=(x+.225,.60),arrowprops=dict(arrowstyle="->",lw=1.4))
ax.text(.5,.12,"Completed confirmation and seed-101 student block; later training replicates excluded",ha="center",fontsize=10)
save("fig1_design",fig)
rows=list(csv.DictReader((O/"tables/scan.csv").open(encoding="utf-8-sig")))
scan={(r["variant"],r["condition"]):r for r in rows}
fig,axes=plt.subplots(3,2,figsize=(11.5,7),sharex=True)
mm=[-40,-20,-10,10,20,40]
for ki,kind in enumerate(("object","target","joint")):
 for ai,axis in enumerate("xy"):
  ax=axes[ki,ai];mat=np.empty((2,6))
  for vi,v in enumerate(("act_a2","diffusion")):
   for j,m in enumerate(mm):
    r=scan[v,f"{kind}_{axis}_{'m' if m<0 else 'p'}{abs(m):03d}"];mat[vi,j]=float(r["rate"])
    ax.text(j,vi,f'{r["success"]}/{r["n"]}',ha="center",va="center",fontsize=9,color="white" if float(r["rate"])<.45 else "black")
  im=ax.imshow(mat,vmin=0,vmax=1,cmap="viridis",aspect="auto")
  ax.set_yticks([0,1],["ACT A2","Diffusion"]);ax.set_xticks(range(6),mm);ax.set_title(kind.capitalize()+" translation: "+axis)
  if ki==2:ax.set_xlabel("Displacement (mm)")
fig.subplots_adjust(left=.11,right=.88,wspace=.37,hspace=.55)
cb=fig.add_axes([.92,.16,.016,.68]);fig.colorbar(im,cax=cb,label="Success probability")
save("fig2_spatial_scan",fig)

