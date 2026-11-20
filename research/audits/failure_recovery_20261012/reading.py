"""All four audited N32 continuations, without selecting favorable cases."""
from pathlib import Path
import csv
import numpy as np
from research.skill_recovery import common
from research.failure_recovery import config

OUT=common.ROOT/'reports/failure_recovery_20261012'

def main():
    cfg=config.load();config.validate(cfg);audit=common.read_json(OUT/'N32_RAW_AUDIT.json')
    if audit['status']!='PASS':raise ValueError('full raw audit required')
    rows=[];plots=[]
    for cell in cfg['cells']:
        for arm in cfg['arms']:
            row,a=common.episode_unit(config.RUN/'evaluation','evaluation',cell['id']+'|'+arm)
            cut=cell['cut_step'];x=a['dxy'][cut:]*1000;y=a['yaw_error_deg'][cut:]
            near=x<=15;aligned=y<=5
            details=next(dict(u) for u in audit['units'] if u['cell_id']==cell['id'] and u['arm']==arm)
            details.update(post_cut_distance_span_mm=float(np.ptp(x)),post_cut_yaw_span_deg=float(np.ptp(y)),
                separately_reached_not_joint=bool(near.any() and aligned.any() and not (near&aligned).any()),
                first_contact_after_cut=next((int(i+cut) for i,v in enumerate(a['ee_block_contact'][cut:]) if v),None),
                last_action_norm_mm=float(np.linalg.norm(a['action_xy'][-1]-a['ee_xy'][-2])*1000))
            if arm=='student':
                src=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]
                details['original_student_action_max_abs_error']=float(np.abs(a['action_xy'][cut:]-src['action_xy'][cut:]).max())
                details['original_student_joint_max_abs_error']=float(np.abs(a['joint_state'][cut:]-src['joint_state'][cut:]).max())
            else:
                details['original_student_action_max_abs_error']=None;details['original_student_joint_max_abs_error']=None
            rows.append(details);plots.append((cell,arm,x,y))
    fields=list(rows[0])
    with (OUT/'ALL_CONTINUATION_MEASURES.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    source=Path(__file__)
    report={'status':'COMPLETE_DESCRIPTIVE_READING','contract_digest':cfg['digest'],'audit_sha256':common.sha256_file(OUT/'N32_RAW_AUDIT.json'),
        'analysis_source_sha256':common.sha256_file(source),'units':rows,'reading':audit['reading'],
        'population_inference':False,'limits':['Two result-selected reused states; no random population sampling.',
            'One DDPM100 sample schedule per state; negative outcomes do not show physical impossibility.',
            'Contact flags sample only the named end-effector/block body after actions, not all contact/substeps.',
            'Historical RGB equality and first matched bank identity are reported separately.',
            'No student weights were trained; this is reference feasibility, not new student skill.']}
    common.write_json(OUT/'N32_BEHAVIOR_READING.json',report)
    if audit['reading']['reading']=='both_losses_reference_recoverable':
        episodes=[]
        for cell in cfg['cells']:
            samples=[s for s in audit['samples'] if s['cell_id']==cell['id']]
            teacher_row=next(r for r in rows if r['cell_id']==cell['id'] and r['arm']=='teacher')
            episodes.append({'cell_id':cell['id'],'reset_seed':cell['seed'],'success_step':teacher_row['steps'],
                'contexts':len(samples),'executed_lanes':sum(s['valid_lanes'] for s in samples),'terminal_valid_lanes':samples[-1]['valid_lanes']})
        labeled_samples=[dict(q,input_visitation_source='student_induced_cut_bank' if q['step']==600 else 'teacher_recovery_visitation') for q in audit['samples']]
        manifest={'status':'PASS_TWO_GENUINE_RECOVERY_TRAJECTORIES','source_contract_digest':cfg['digest'],
            'source_audit_sha256':common.sha256_file(OUT/'N32_RAW_AUDIT.json'),'source_result_sha256':common.sha256_file(config.RUN/'RESULT.json'),
            'teacher_weights_sha256':cfg['teacher_weights_sha256'],'scheduler':'DDPMScheduler','nfe':100,'raw_slice':[1,7],
            'contexts':len(audit['samples']),'executed_lanes':sum(q['valid_lanes'] for q in audit['samples']),
            'episodes':episodes,'samples':labeled_samples,'student_induced_cut_contexts':2,'teacher_recovery_contexts':51,
            'additional_teacher_queries':0,'training_executed':False,
            'scope':'verified actual inputs/physical execution on two reused development recoveries; terminal unexecuted lanes must be masked; not independent data coverage or learned student improvement'}
        common.write_json(OUT/'SUPERVISION_MANIFEST.json',manifest)
    plot(cfg,plots);print(rows)
    return report

def plot(cfg,plots):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for i,cell in enumerate(cfg['cells']):
        for _,arm,x,y in [p for p in plots if p[0]['id']==cell['id']]:
            color,label=('#365c7d','Fixed candidate student') if arm=='student' else ('#b8652c','DDPM100 reference')
            for j,value in ((0,x),(1,y)):
                axes[i,j].plot(np.arange(len(value)),value,color=color,label=label,linewidth=1.4)
        for j,name,bound in ((0,'Goal distance (mm)',15),(1,'Yaw error (degrees)',5)):
            ax=axes[i,j];ax.axhline(bound,linestyle='--',color='#888',linewidth=.8);ax.set_xlabel('Actions after the shared cut at step 600');ax.set_ylabel(name)
            ax.set_title(f"Source {cell['model']}, reset {cell['seed']}");ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUT/'REFERENCE_VS_STUDENT_TRACES.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
