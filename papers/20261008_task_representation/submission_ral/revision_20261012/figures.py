"""Publication figures derived from the revision's audit, at column font size."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
    'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7,
    'ytick.labelsize': 7, 'legend.fontsize': 7, 'pdf.fonttype': 42,
    'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, number):
    fig.savefig(HERE/f'figure_{number}.pdf', bbox_inches='tight')
    fig.savefig(HERE/f'figure_{number}.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


def build():
    a = json.loads((HERE/'EVIDENCE_AUDIT.json').read_text())
    sampler=json.loads((HERE/'SAMPLER_PUBLICATION.json').read_text())
    robot=json.loads((HERE/'ROBOT_PRIOR_PUBLICATION.json').read_text())
    blue, gray, dark = '#315a71', '#a1adb5', '#33404c'
    fig, ax = plt.subplots(figsize=(3.5, 1.85))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    boxes = [(.02, .65, .27, 'Task-trained\ndiffusion\nteacher'),
             (.37, .65, .26, 'Frozen\nconditioning\nencoder'),
             (.71, .65, .27, 'New two-layer\naction MLP'),
             (.02, .12, .27, '24 additional\ntraining\ntrajectories'),
             (.71, .12, .27, 'Six XY targets;\nthen feedback')]
    for x, y, w, text in boxes:
        ax.text(x+w/2, y+.12, text, ha='center', va='center', fontsize=7,
                bbox=dict(boxstyle='round,pad=.45', facecolor='#edf2f5', edgecolor=dark))
    for start, end in [((.28,.77),(.38,.77)), ((.62,.77),(.71,.77)),
                       ((.28,.24),(.81,.62)), ((.85,.62),(.85,.36))]:
        ax.annotate('', xy=end, xytext=start, arrowprops=dict(arrowstyle='->', color=dark))
    ax.text(.02, .99, 'Inherited knowledge', fontsize=7, va='top')
    ax.text(.02, .49, 'New supervised data', fontsize=7, va='bottom')
    save(fig, 1)

    names = list(a['models'])
    overview=dict(a['models'])
    overview['ddim25']={'successes':sampler['successes'],'wilson_95':sampler['wilson_95']}
    overview.update(robot['summary'])
    display_names=list(overview)
    labels=['FTE 6101','FTE 6102','ImageNet frozen 6101','ImageNet frozen 6102',
            'ImageNet FT 6101','ImageNet FT 6102','DDPM100','Hold',
            'DDIM25 (later)','R3M 6101 (later)','R3M 6102 (later)']
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.5, 4.65),
                               gridspec_kw={'height_ratios': [1.05, 1]}, layout='constrained')
    rates = np.array([overview[n]['successes'] for n in display_names])
    cis = np.array([overview[n]['wilson_95'] for n in display_names])*100
    ax.barh(range(11), rates, color=[blue if n.startswith('fte') else gray for n in display_names], height=.65)
    ax.errorbar(rates, range(11), xerr=np.maximum(0, np.array([rates-cis[:,0], cis[:,1]-rates])), fmt='none', color=dark, capsize=2, lw=.8)
    ax.set_yticks(range(11), labels); ax.set_xlabel('Success (%)'); ax.set_xlim(0,100);ax.invert_yaxis()
    ax.set_title('(a) Shared 100 home states; Wilson 95% intervals')
    keys = [f'fte_{seed}_vs_{arm}_{seed}' for seed in (6101,6102) for arm in ('imagenet_frozen','imagenet_finetuned')]
    v = [a['contrasts'][k] for k in keys]
    p = np.array([s['difference_pp'] for s in v]); ci = np.array([s['paired_bootstrap_95_pp'] for s in v])
    bx.errorbar(p, range(4), xerr=[p-ci[:,0],ci[:,1]-p], fmt='o', ms=3.5, color=blue, capsize=2, lw=.9)
    bx.axvline(0, color=gray, lw=.8)
    bx.set_yticks(range(4), ['6101 vs frozen','6101 vs FT','6102 vs frozen','6102 vs FT'])
    bx.invert_yaxis(); bx.set_xlim(-2,50); bx.set_xlabel('FTE minus BC (percentage points)')
    bx.set_title('(b) Paired reset-bootstrap 95% intervals')
    save(fig, 2)

    fig, ax = plt.subplots(figsize=(3.5,2.25), layout='constrained')
    positions = {'fte_6101':(9,0), 'fte_6102':(9,-7), 'teacher':(-40,15)}
    short = {'fte_6101':'FTE 6101', 'fte_6102':'FTE 6102', 'teacher':'DDPM100'}
    for name in names[:-1]:
        c = a['costs'][name]; s = a['models'][name]['successes']
        ax.scatter(c['warm_ms_p50'], s, s=2*c['parameters_total']/1e6,
                   color=blue if name.startswith('fte') else gray, alpha=.7, edgecolor=dark, lw=.5)
        if name in short:
            ax.annotate(short[name],(c['warm_ms_p50'],s),xytext=positions[name], textcoords='offset points',fontsize=7,
                        arrowprops=dict(arrowstyle='-',color=dark,lw=.4))
    ax.annotate('BC: four models',(3.3,15),xytext=(22,0),textcoords='offset points',fontsize=7,
                arrowprops=dict(arrowstyle='-',color=dark,lw=.4))
    sc=sampler['cost']
    ax.scatter(sc['warm_ms_p50'],sampler['successes'],s=2*sc['parameters_total']/1e6,
               color='#738c7d',alpha=.7,edgecolor=dark,lw=.5)
    ax.annotate('DDIM25',(sc['warm_ms_p50'],sampler['successes']),xytext=(-28,-28),
                textcoords='offset points',fontsize=7,arrowprops=dict(arrowstyle='-',color=dark,lw=.4))
    for name,c in robot['costs'].items():
        ax.scatter(c['warm_ms_p50'],robot['summary'][name]['successes'],
                   s=2*c['parameters_total']/1e6,color='#9a755f',alpha=.8,edgecolor=dark,lw=.5)
    ax.annotate('R3M: two models',(5.5,4),xytext=(25,6),textcoords='offset points',fontsize=7,
                arrowprops=dict(arrowstyle='-',color=dark,lw=.4))
    ax.set_xscale('log'); ax.set_xlim(2,5000); ax.set_ylim(0,100)
    ax.set_xlabel('Warm generation p50 (ms; log scale)'); ax.set_ylabel('Success (%)')
    ax.text(.03,.97,'Circle area: deployed parameters',transform=ax.transAxes,va='top',fontsize=7)
    save(fig,3)

    fig,(ax,bx) = plt.subplots(1,2,figsize=(3.5,1.9),layout='constrained')
    correction=json.loads((HERE/'CORRECTION_AUDIT.json').read_text())
    values=[correction['arms'][name]['reported_mae_mm'] for name in ('teacher_only_continuation','student_state_correction')]
    ax.bar([0,1],values,color=[gray,blue]);ax.set_ylim(0,4)
    ax.set_xticks([0,1],['Cont.','Corr.']);ax.set_ylabel('Coordinate MAE (mm)')
    for i,v in enumerate(values):ax.text(i,v+.08,f'{v:.2f}',ha='center',fontsize=7)
    bx.bar([0,1,2],[50,50,60],color=[gray,blue,'#d4d8dc']);bx.set_ylim(0,100)
    bx.set_xticks([0,1,2],['Cont.','Corr.','Orig.']);bx.set_ylabel('Success (%)')
    for i,v in enumerate([10,10,12]):bx.text(i,v*5+3,f'{v}/20',ha='center',fontsize=7)
    ax.set_title('(a) Same 52 labels');bx.set_title('(b) Same 20 resets')
    save(fig,4)


if __name__ == '__main__':
    build()
