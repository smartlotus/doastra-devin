from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.known_endgame import config

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg=config.load();cfg_run=config.RUN;out=common.ROOT/'reports/known_endgame_learning_20261011'
    curves=[]
    for model in cfg['models']:
        row,a=common.episode_unit(cfg_run/'evaluation','evaluation',model);curves.append((model,a,row['success']))
    row,a=common.episode_unit(common.ROOT/'runs/late_supervision_20261011/collection','collection','20287007');curves.append(('reference teacher source',a,row['success']))
    colors={'control_6101':'#999999','control_6102':'#555555','candidate_6101':'#d75a29','candidate_6102':'#2463b3','reference teacher source':'#328a57'}
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,layout='constrained')
    for model,a,success in curves:
        x=np.arange(len(a['dxy'])-600);style='--' if model.startswith('control') or model.startswith('reference') else '-'
        axes[0].plot(x,a['dxy'][600:]*1000,label=model+(' (success)' if success else ' (failure)'),color=colors[model],linestyle=style,linewidth=1.8)
        axes[1].plot(x,np.linalg.norm(a['ee_xy'][600:]-a['block_xy'][600:],axis=1)*1000,color=colors[model],linestyle=style,linewidth=1.5)
    axes[0].axhline(15,color='#222222',linewidth=.8,linestyle=':');axes[0].set_ylabel('Block-goal distance (mm)');axes[0].legend(fontsize=8,loc='upper left')
    axes[1].set_ylabel('EE-frame to block center (mm)');axes[1].set_xlabel('Steps after the fixed 600-action prefix')
    for ax in axes:ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('N18: known-state label fitting and closed-loop recovery',fontsize=12)
    fig.savefig(out/'N18_BEHAVIOR.png',dpi=180);plt.close(fig)
    print(out/'N18_BEHAVIOR.png')

if __name__=='__main__':main()
