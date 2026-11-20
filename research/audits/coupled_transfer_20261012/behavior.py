"""Post-registration trajectory reading; geometry envelopes are exploratory diagnostics."""
from pathlib import Path
from collections import Counter
import csv,hashlib
import numpy as np
from research.skill_recovery import common
from research.coupled_transfer import config
from research.coupled_goal import config as teacher_cfg

OUT=common.ROOT/'reports/coupled_transfer_20261012'

def read():
    cfg=config.load();config.validate(cfg)
    audit=common.read_json(OUT/'N31_RAW_AUDIT.json')
    if audit['status']!='PASS':raise ValueError('validity audit required first')
    tc=teacher_cfg.load();tr,ta=common.episode_unit(teacher_cfg.RUN/'evaluation','evaluation',tc['cell']['id']+'|teacher')
    queries=np.array([q['step'] for q in tr['queries']]);d=ta['dxy'][queries];y=ta['yaw_error_deg'][queries]
    envelope={'distance_m':[float(d.min()),float(d.max())],'yaw_deg':[float(y.min()),float(y.max())],
        'query_steps':queries.tolist(),'scope':'posthoc scalar bounding rectangle; neither image-feature support nor a causal visitation decomposition'}
    summary={};examples={};all_rows=[];unit_pins={}
    for phase,proof in audit['phases'].items():
        phase_summary={};examples[phase]={}
        for model in cfg['models']:
            rows=[]
            for seed in proof['accepted_seeds']:
                key=model+'|'+str(seed);r,a=common.episode_unit(config.RUN/phase/'evaluation','evaluation',key)
                stem=hashlib.sha256(key.encode()).hexdigest();p=config.RUN/phase/'evaluation/units/evaluation'/(stem+'.npz');unit_pins[str(p)]=common.sha256_file(p)
                inside=(a['dxy']>=d.min())&(a['dxy']<=d.max())&(a['yaw_error_deg']>=y.min())&(a['yaw_error_deg']<=y.max())
                coarse='complete' if r['success'] else ('approach' if not (a['dxy']<.030).any() else ('rotation_completion' if not (a['yaw_error_deg']<=5).any() else 'endgame'))
                if coarse=='approach':coarse='approach_contact_no_progress' if a['ee_block_contact'].any() else 'approach_no_contact'
                if coarse!=r['stage']:raise ValueError('raw coarse failure-stage mismatch')
                indices=np.flatnonzero(inside)
                m=proof['units'][key]|{'phase':phase,'model':model,'geometric_envelope_ever':bool(len(indices)),
                    'first_geometric_envelope_state':int(indices[0]) if len(indices) else None,'states_in_envelope':int(inside.sum())}
                rows.append(m);all_rows.append(m)
            phase_summary[model]={'successes':sum(r['success'] for r in rows),'failure_stages':proof['summary'][model]['failure_stages'],
                'ever_envelope':sum(r['geometric_envelope_ever'] for r in rows),
                'failed_without_envelope':sum(not r['success'] and not r['geometric_envelope_ever'] for r in rows),
                'failed_after_envelope':sum(not r['success'] and r['geometric_envelope_ever'] for r in rows)}
        for seed in cfg['seeds']:
            ex={}
            for category,states in proof['discordances'][str(seed)].items():
                if states:ex[category]=min(states)
            examples[phase][str(seed)]=ex
        summary[phase]=phase_summary
    fields=[k for k in all_rows[0] if k not in ('initial_sha256','endpoint_sha256')]
    with (OUT/'ALL_TRAJECTORY_MEASURES.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(all_rows)
    # The exact next diagnostic selection is model-result dependent development, frozen before new reference queries.
    selection=[]
    proof=audit['phases']['screen']
    for seed in cfg['seeds']:
        losses=proof['discordances'][str(seed)]['control_only']
        if not losses:continue
        reset=min(losses);model=f'candidate_{seed}';key=model+'|'+str(reset)
        r,a=common.episode_unit(config.RUN/'screen/evaluation','evaluation',key)
        if r['success'] or r['steps']!=1000:raise ValueError('next selection source must be complete failure')
        stem=hashlib.sha256(key.encode()).hexdigest();folder=config.RUN/'screen/evaluation/units/evaluation'
        selection.append({'model':model,'optimizer_seed':seed,'reset_seed':reset,'source_run':str(config.RUN/'screen/evaluation'),
            'source_stage':'evaluation','source_key':key,'source_npz_sha256':common.sha256_file(folder/(stem+'.npz')),
            'source_receipt_sha256':common.sha256_file(folder/(stem+'.json')),'source_initial_state_sha256':r['initial_state_sha256'],
            'cut_step':600,'continuation_steps':400,'source_prefix_action_sha256':hashlib.sha256(np.ascontiguousarray(a['action_xy'][:600]).tobytes()).hexdigest(),
            'at_cut_dxy_mm':float(a['dxy'][600]*1000),'at_cut_yaw_deg':float(a['yaw_error_deg'][600]),
            'selection_rule':'first ascending candidate loss to its matched control per optimizer seed; fixed600-step H6 boundary before new teacher results'})
    common.write_json(config.PLAN/'NEXT_SELECTION.json',{'status':'OFFLINE_DEVELOPMENT_SELECTION_NOT_LAUNCHED',
        'source_contract_digest':cfg['digest'],'selection':selection,'new_teacher_queries':0,'new_simulation':0,
        'scope':'two result-selected development failures, not confirmation'})
    evidence={'status':'COMPLETE_EXPLORATORY_READING','contract_digest':cfg['digest'],'audit_sha256':common.sha256_file(OUT/'N31_RAW_AUDIT.json'),
        'analysis_source_sha256':common.sha256_file(__file__),'teacher_query_envelope':envelope,'summary':summary,
        'first_ascending_seed_discordance_examples':examples,'unit_sha256':unit_pins,'all_rows':all_rows,
        'next_selection':selection,'limits':['Fresh-state outcomes measure fixed endpoints, not new training.','Rectangular geometry loses signed pose, contact configuration, history and pixels.',
            'Coarse stage uses30mm near position, while actual success is15mm/5deg; endgame bucket does not imply ever meeting15mm.',
            'Recorded contact is T_block against the named end-effector body at post-action samples, not every robot contact or all integration substeps.',
            'Entering it does not establish being in distribution; never entering suggests restricted visitation but does not prove the causal reason for failure.',
            'Exploratory geometry is never used to change the registered primary outcome or confirmation gate.']}
    common.write_json(OUT/'N31_BEHAVIOR_READING.json',evidence)
    plot(cfg,examples,audit)
    print(summary);print(examples);return evidence

def plot(cfg,examples,audit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected=[(phase,int(seed),category,state) for phase,per_seed in examples.items() for seed,per_category in per_seed.items() for category,state in per_category.items()]
    if not selected:return
    fig,axes=plt.subplots(len(selected),2,figsize=(11,3*len(selected)),squeeze=False,layout='constrained')
    for i,(phase,seed,category,state) in enumerate(selected):
        for model,color in ((f'control_{seed}','#385a7c'),(f'candidate_{seed}','#b85f29')):
            r,a=common.episode_unit(config.RUN/phase/'evaluation','evaluation',model+'|'+str(state))
            axes[i,0].plot(np.arange(len(a['dxy'])),a['dxy']*1000,label=model,color=color,linewidth=1.3)
            axes[i,1].plot(np.arange(len(a['yaw_error_deg'])),a['yaw_error_deg'],label=model,color=color,linewidth=1.3)
        for j,label,threshold in ((0,'Goal distance (mm)',15),(1,'Yaw error (degrees)',5)):
            ax=axes[i,j];ax.axhline(threshold,color='#888',linestyle='--',linewidth=.8);ax.set_xlabel('Executed action step');ax.set_ylabel(label)
            ax.set_title(f'{phase}: seed {seed}, reset {state}, {category.replace("_"," ")}');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUT/'PAIRED_FAILURE_TRACES.png',dpi=160);plt.close(fig)

if __name__=='__main__':read()
