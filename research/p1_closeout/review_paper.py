"""Offline editorial build and raw-record audit; no model, rollout or runtime-state writes."""
from pathlib import Path
import csv
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.skill_recovery import common
from research.p1_closeout import contract, paper

RUN=contract.RUN
OUT=contract.PAPER/'reviewed_20261009'

REFERENCES=[
    ('nair2022r3m','Suraj Nair and Aravind Rajeswaran and Vikash Kumar and Chelsea Finn and Abhinav Gupta',
     'R3M: A Universal Visual Representation for Robot Manipulation','2022','2203.12601v3'),
    ('chi2024diffusion','Cheng Chi and Zhenjia Xu and Siyuan Feng and Eric Cousineau and Yilun Du and Benjamin Burchfiel and Russ Tedrake and Shuran Song',
     'Diffusion Policy: Visuomotor Policy Learning via Action Diffusion','2024','2303.04137v5'),
    ('wang2024onedp','Zhendong Wang and Zhaoshuo Li and Ajay Mandlekar and Zhenjia Xu and Jiaojiao Fan and Yashraj Narang and Linxi Fan and Yuke Zhu and Yogesh Balaji and Mingyuan Zhou and Ming-Yu Liu and Yu Zeng',
     'One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation','2024','2410.21257v1'),
    ('zhou2026freeze','Jian Zhou and Sihao Lin and Shuai Fu and Zerui Li and Gengze Zhou and Qi Wu',
     'Freeze, Share, Shrink: Rethinking the Action Backbone in Diffusion Policies','2026','2511.12101v3'),
    ('dong2026flow','Ju Dong and Liding Zhang and Lei Zhang and Yu Fu and Kaixin Bai and Zoltan-Csaba Marton and Zhenshan Bing and Zhaopeng Chen and Alois Christian Knoll and Jianwei Zhang',
     'From Flow to One Step: Real-Time Multi-Modal Trajectory Policies via Implicit Maximum Likelihood Estimation-based Distribution Distillation','2026','2603.09415v1'),
    ('deng2026robotdift','Yu Deng and Yufeng Jin and Xiaogang Jia and Jiahong Xue and Gerhard Neumann and Georgia Chalvatzaki',
     'Robot-DIFT: Correspondence-Sensitive Diffusion Features for Contact-Rich Robot Manipulation','2026','2602.11934v2')]


def bibliography():
    lines=[];bib=[];records=[]
    for index,(key,authors,title,year,identifier) in enumerate(REFERENCES,1):
        url='https://arxiv.org/abs/'+identifier
        lines.append(f'{index}. {authors.replace(" and ",", ")}. *{title}*. arXiv:{identifier}, {year}. [{identifier}]({url}).')
        bib.append(f'@misc{{{key},\n  author = {{{authors}}},\n  title = {{{{{title}}}}},\n  year = {{{year}}},\n  eprint = {{{identifier.split("v")[0]}}},\n  archivePrefix = {{arXiv}},\n  url = {{{url}}}\n}}')
        records.append({'key':key,'url':url,'checked':'2026-10-09','metadata_verified':True,
                        'claim_scope':'representation reuse / distribution matching / conditioning; no cross-paper score comparison',
                        'full_text_review':'method/introduction passages checked' if index in (3,4,6) else 'metadata and abstract'})
    url='https://proceedings.mlr.press/v15/ross11a.html'
    lines.append(f'7. Stephane Ross, Geoffrey Gordon, and Drew Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*. AISTATS, PMLR 15:627–635, 2011. [Publisher record]({url}).')
    bib.append('@inproceedings{ross2011dagger,\n  author = {Ross, Stephane and Gordon, Geoffrey and Bagnell, Drew},\n  title = {{A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning}},\n  booktitle = {Proceedings of the Fourteenth International Conference on Artificial Intelligence and Statistics},\n  volume = {15},\n  pages = {627--635},\n  year = {2011},\n  url = {'+url+'}\n}')
    records.append({'key':'ross2011dagger','url':url,'checked':'2026-10-09','metadata_verified':True,
                    'full_text_review':'publisher abstract; no theoretical equivalence claim for this small correction experiment'})
    return '\n\n'.join(lines),'\n\n'.join(bib),records


def validate_records():
    state=contract.read(RUN/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(RUN):raise ValueError('review requires completed inactive P1 run')
    analysis=contract.read(RUN/'ANALYSIS.json');total=0;initials=None;source_checks={}
    def pin(path):source_checks[str(Path(path).relative_to(ROOT))]=common.sha256_file(path)
    pin(RUN/'PIPELINE_STATE.json');pin(RUN/'ANALYSIS.json');pin(contract.PLAN/'CONTRACT.json')
    for record in state['stages'].values():
        path=Path(record['run'])/'RESULT.json'
        if record['status']!='COMPLETE' or common.sha256_file(path)!=record['sha256']:raise ValueError('stage receipt drift')
        pin(path)
    for name,rows in analysis['rows'].items():
        if len(rows)!=100 or len({r['reset_seed'] for r in rows})!=100:raise ValueError('wrong denominator')
        for row in rows:
            key=f'{name}|home|{row["reset_seed"]}'
            saved=common.episode_unit(RUN/'evaluation'/name,'evaluation',key)
            if not saved or saved[0]!=row or not row['valid']:raise ValueError('trajectory/summary mismatch')
        states={r['reset_seed']:r['initial_state_sha256'] for r in rows}
        if initials is not None and states!=initials:raise ValueError('physical pairing drift')
        initials=states
        if sum(r['success'] for r in rows)!=analysis['summary'][name]['successes']:raise ValueError('arithmetic drift')
        total+=len(rows)
    if total!=800:raise ValueError('final episode count differs')
    costs={p.parent.name:contract.read(p) for p in (RUN/'cost').glob('*/RESULT.json')}
    if len(costs)!=8:raise ValueError('cost measurement incomplete')
    protocols={contract.digest(c['protocol']) for c in costs.values()}
    hardware={(c['hardware'],c['torch'],c['device']) for c in costs.values()}
    if len(protocols)!=1 or len(hardware)!=1:raise ValueError('incompatible cost protocol')
    correction={}
    for arm in ('teacher_only_continuation','student_state_correction'):
        path=ROOT/'runs/fte_correction_20261008'/arm/'RESULT_CORRECTION.json';pin(path)
        result=contract.read(path);correction[arm]=result['student_state_fit_metrics']['mae_coord_mm']
    assert correction=={'teacher_only_continuation':3.4794,'student_state_correction':1.1858}
    path=ROOT/'runs/fte_correction_20261008_dev/DEV_CLOSED_LOOP.json';pin(path)
    closed=contract.read(path)
    # The raw historical development result is retained, not rewritten.
    success={name:sum(r['success'] for r in rows) for name,rows in closed['rows'].items()}
    assert success=={'fte6_original':12,'teacher_only_continuation':10,'student_state_correction':10}
    return analysis,costs,source_checks,correction


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    analysis,costs,sources,correction=validate_records()
    main=(contract.PAPER/'main_table.md').read_text(encoding='utf-8')
    paired='| FTE minus seed-matched BC | Difference (pp) | Paired bootstrap 95% interval (pp) | Wins / losses | Exact McNemar p |\n|---|---:|---:|---:|---:|\n'
    for seed in (6101,6102):
        for arm in ('imagenet_frozen','imagenet_finetuned'):
            v=analysis['paired'][f'fte_{seed}_vs_{arm}_{seed}'];lo,hi=v['paired_bootstrap_95_percent_interval_pp']
            paired+=f'| FTE {seed} − {arm} {seed} | +{v["difference_pp"]:.0f} | {lo:.1f} to {hi:.1f} | {v["candidate_only_wins"]}/{v["reference_only_wins"]} | {v["exact_two_sided_mcnemar_p"]:.3g} |\n'
    teacher=costs['teacher'];a=costs['fte_6101'];b=costs['fte_6102']
    cost_summary=f'''FTE has {a['parameters_total']:,} deployed parameters versus {teacher['parameters_total']:,} for DDPM, a {teacher['parameters_total']/a['parameters_total']:.2f}-fold parameter reduction ({(1-a['parameters_total']/teacher['parameters_total'])*100:.2f}% fewer). Warm p50 is {b['warm_ms_p50']:.2f}–{a['warm_ms_p50']:.2f} ms versus {teacher['warm_ms_p50']:.2f} ms, giving observed generation-time ratios of {teacher['warm_ms_p50']/a['warm_ms_p50']:.1f}–{teacher['warm_ms_p50']/b['warm_ms_p50']:.1f}×. These savings accompany lower task success.

| Model | Load (ms) | First call (ms) | Warm p50 / p95 (ms) | CUDA peak allocated / reserved (MiB; includes loading) |
|---|---:|---:|---:|---:|
'''
    for name,c in costs.items():
        cost_summary+=f'| {name} | {c["model_load_ms"]:.2f} | {c["cold_first_call_ms"]:.2f} | {c["warm_ms_p50"]:.2f} / {c["warm_ms_p95"]:.2f} | {c["cuda_peak_allocated_bytes"]/2**20:.1f} / {c["cuda_peak_reserved_bytes"]/2**20:.1f} |\n'
    captions='''**Figure 1. Inherited task knowledge and new control.** FTE reuses the frozen conditioning pathway of an existing task-trained teacher and fits a six-action head using 24 additional teacher-success trajectories. The inherited teacher pretraining is distinct from new head training; the U-Net is removed from student deployment.

**Figure 2. Fixed-state success and paired advantage.** Left: all eight policy instances on the same 100 valid physical initial states; whiskers are 95% Wilson intervals conditional on these trained models. Right: four seed-matched FTE–BC differences with 95% paired reset-bootstrap intervals. No seed-pooled population interval is claimed.

**Figure 3. Deployment cost, parameters and capability.** Warm synchronized raw-observation-to-physical-action-array latency is plotted against final success. Circle area is proportional to total deployment parameters, including the encoder. The log latency axis spans BC/FTE and DDPM; labels distinguish recipes and training seeds. Loading and first-call behavior are tabulated separately, and the plot is not a robot-loop-frequency claim.

**Figure 4. Matched-budget fitting and closed-loop outcome.** On the same 52 historical student-state labels, teacher-only continuation and student-state correction have coordinate MAE 3.4794 and 1.1858 mm. Both +1,000-update arms achieved 10/20 successes. The unchanged original FTE achieved 12/20 in that round and is displayed separately as a reference with no inferred correction-label MAE. This small, phase-imbalanced comparison supports neither equivalence nor a general rejection of correction methods.
'''
    references,bib,reference_records=bibliography()
    text=(OUT/'manuscript_template_en.md').read_text(encoding='utf-8')
    for key,value in {'MAIN_TABLE':main,'PAIRED_TABLE':paired,'COST_SUMMARY':cost_summary,'REFERENCES':references,'CAPTIONS':captions}.items():
        text=text.replace('{{'+key+'}}',value)
    if '{{' in text:raise ValueError('unresolved manuscript template token')
    (OUT/'manuscript_en.md').write_text(text.rstrip()+'\n',encoding='utf-8')
    (OUT/'references.bib').write_text(bib+'\n',encoding='utf-8')
    (OUT/'figure_captions_en.md').write_text(captions,encoding='utf-8')
    (OUT/'main_table.md').write_text(main,encoding='utf-8')
    (OUT/'paired_table.md').write_text(paired,encoding='utf-8')
    (OUT/'cost_scope_and_measurements.md').write_text('# Cost scope and measurements\n\n'+cost_summary,encoding='utf-8')
    common.write_json(OUT/'REFERENCE_VERIFICATION.json',{'status':'PRIMARY_SOURCES_VERIFIED','records':reference_records,
                      'boundary':'bibliographic identity and limited positioning checked; no comprehensive novelty verdict'})
    for name in ('episodes.csv','paired_results.csv','main_results.json','training_costs.json','behavior_examples.json'):
        shutil.copyfile(contract.PAPER/name,OUT/name)
    # Figure 1's validated structure is unchanged; only result figures are rebuilt.
    for suffix in ('png','pdf'):
        write_artifact(OUT/f'figure_1.{suffix}',(contract.PAPER/f'figure_1.{suffix}').read_bytes())
    improve_figures(analysis,costs,correction)
    common.write_json(OUT/'EDITORIAL_AUDIT.json',{'status':'PASS','valid_episodes':800,'completed_stages':22,
        'physical_initial_state_pairing_verified':True,'scientific_outputs_changed':False,'experiment_launched':False,
        'figure4_original_error':'continuation MAE was mislabeled as original FTE and paired with the wrong success percentage',
        'corrected_figure4':{'labels':correction,'matched_successes':[10,10],'denominator':20,'original_reference_successes':12},
        'source_checksums':sources,'author_metadata_complete':False,'submission_ready':False})
    artifacts={p.name:common.sha256_file(p) for p in OUT.iterdir() if p.is_file() and p.name!='ARTIFACT_MANIFEST.json'}
    common.write_json(OUT/'ARTIFACT_MANIFEST.json',{'schema':'reviewed-paper-artifacts-v1','created_utc':common.now_utc(),
        'source_run':str(RUN),'contract_digest':contract.read(RUN/'ANALYSIS.json')['contract_digest'],
        'offline_builder_sha256':common.sha256_file(__file__),
        'files':artifacts,'status':'EDITORIAL_REVIEW_COMPLETE_AUTHOR_FIELDS_PENDING',
        'raw_trajectories_and_large_checkpoints':'local preserved; not uploaded by this paper/code backup'})
    print('Offline reviewed paper build PASS; 800 units verified; no experiment launched')


def improve_figures(analysis,costs,correction):
    import matplotlib.pyplot as plt
    import numpy as np
    names=list(analysis['summary']);labels=[n.replace('imagenet_','').replace('_',' ') for n in names]
    fig,(ax,paired_ax)=plt.subplots(1,2,figsize=(12,5.3),gridspec_kw={'width_ratios':[1.35,1]},constrained_layout=True)
    y=np.array([analysis['summary'][n]['success_rate']*100 for n in names])
    ci=np.array([analysis['summary'][n]['wilson_95'] for n in names])*100
    ax.bar(np.arange(8),y,color=['#315a71' if n.startswith('fte') else '#a1adb5' for n in names])
    ax.errorbar(np.arange(8),y,yerr=np.maximum(0,np.stack([y-ci[:,0],ci[:,1]-y])),fmt='none',color='black',capsize=3)
    ax.set_xticks(np.arange(8),labels,rotation=40,ha='right');ax.set_ylim(0,100);ax.set_ylabel('Success (%)');ax.set_title('Same 100 home states; 95% Wilson intervals')
    points=[];bounds=[];contrasts=[]
    for seed in (6101,6102):
        for arm in ('imagenet_frozen','imagenet_finetuned'):
            p=analysis['paired'][f'fte_{seed}_vs_{arm}_{seed}'];points.append(p['difference_pp']);bounds.append(p['paired_bootstrap_95_percent_interval_pp']);contrasts.append(f'{seed}: FTE − '+arm.replace('imagenet_',''))
    points=np.array(points);bounds=np.array(bounds)
    paired_ax.errorbar(points,np.arange(4),xerr=np.stack([points-bounds[:,0],bounds[:,1]-points]),fmt='o',color='#315a71',capsize=4)
    paired_ax.axvline(0,color='#777',linewidth=1);paired_ax.set_yticks(np.arange(4),contrasts);paired_ax.invert_yaxis();paired_ax.set_xlim(-2,50)
    paired_ax.set_xlabel('Paired success difference (percentage points)');paired_ax.set_title('FTE advantage; 95% paired reset bootstrap')
    save(fig,2)
    fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
    offsets={'fte_6101':(9,9),'fte_6102':(9,-18),'imagenet_frozen_6101':(9,10),'imagenet_frozen_6102':(-12,-25),
             'imagenet_finetuned_6101':(-4,-12),'imagenet_finetuned_6102':(10,-23),'teacher':(-120,18)}
    for name in names:
        if name=='hold':continue
        c=costs[name];s=analysis['summary'][name]
        ax.scatter(c['warm_ms_p50'],s['success_rate']*100,s=25*c['parameters_total']/1e6,
                   alpha=.55,color='#315a71' if name.startswith('fte') else '#a1adb5',edgecolor='#334')
        ax.annotate(name.replace('imagenet_','').replace('_',' '),(c['warm_ms_p50'],s['success_rate']*100),
                    xytext=offsets[name],textcoords='offset points',fontsize=9)
    ax.set_xscale('log');ax.set_xlim(2,5000);ax.set_ylim(0,100);ax.set_xlabel('Warm action-generation p50 (ms; log scale)');ax.set_ylabel('Success (%)')
    ax.set_title('Circle area ∝ total parameters; DDPM 266.55M vs FTE 11.34M')
    save(fig,3)
    fig,(left,right)=plt.subplots(1,2,figsize=(10,4.8),constrained_layout=True)
    colors=['#a1adb5','#315a71']
    left.bar([0,1],list(correction.values()),color=colors);left.set_xticks([0,1],['Teacher-only\ncontinuation','Student-state\ncorrection']);left.set_ylabel('Coordinate MAE on 52 collected labels (mm)')
    left.set_title('Equal +1,000-update budget: label fitting')
    right.bar([0,1,2],[50,50,60],color=colors+['#ddd']);right.set_xticks([0,1,2],['Teacher-only\ncontinuation','Student-state\ncorrection','Unchanged FTE\n(reference)']);right.set_ylim(0,100);right.set_ylabel('Success on 20 same-round states (%)')
    for x,label in enumerate(['10/20','10/20','12/20']):right.text(x,[50,50,60][x]+2,label,ha='center')
    right.set_title('Matched continuation/correction: no net gain')
    save(fig,4)


def save(fig,number):
    import io
    import matplotlib.pyplot as plt
    for extension in ('png','pdf'):
        buffer=io.BytesIO();fig.savefig(buffer,format=extension,dpi=200)
        write_artifact(OUT/f'figure_{number}.{extension}',buffer.getvalue())
    plt.close(fig)


def write_artifact(path,content):
    import os
    import time
    path=Path(path);temp=path.with_name(path.name+f'.{time.time_ns()}.tmp')
    with temp.open('wb') as handle:
        handle.write(content);handle.flush();os.fsync(handle.fileno())
    common.atomic_replace(temp,path)


if __name__=='__main__':build()
