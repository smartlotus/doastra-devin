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
ax.text(.5,.12,"Complete study: nine students, both A0 and A2, 23400 evaluations",ha="center",fontsize=10)
save("fig1_design",fig)

