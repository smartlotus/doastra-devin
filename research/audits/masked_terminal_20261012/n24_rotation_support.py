"""Describe angular label support and fix reference cases before teacher outputs."""
import hashlib
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.terminal_development import config

def analyze():
    cfg=config.load();run=config.RUN
    pool=common.read_json(run/'pool/RESULT.json')['resets'];selected=[];eligible_by_seed={}
    for optimizer_seed in cfg['seeds']:
        eligible=[]
        for entry in pool:
            model=f'candidate_{optimizer_seed}';key=model+'|'+str(entry['seed'])
            row,a=common.episode_unit(run/'evaluation','evaluation',key)
            control,_=common.episode_unit(run/'evaluation','evaluation',f'control_{optimizer_seed}|{entry["seed"]}')
            contact=np.flatnonzero(a['ee_block_contact'][:600])
            if row['success'] or control['success'] or row['steps']!=1000 or not len(contact) or a['dxy'][600]>.03 or a['yaw_error_deg'][600]<=5:continue
            first=int(contact[0]);early=((first+1+5)//6)*6
            stem=hashlib.sha256(key.encode()).hexdigest();folder=run/'evaluation/units/evaluation'
            case={'optimizer_seed':optimizer_seed,'model':model,'seed':entry['seed'],'source_run':str(run/'evaluation'),
                'source_stage':'evaluation','source_key':key,'source_unit_sha256':common.sha256_file(folder/(stem+'.npz')),
                'source_receipt_sha256':common.sha256_file(folder/(stem+'.json')),'initial_state_sha256':entry['initial_state_sha256'],
                'first_recorded_contact_after_action':first,'early_cut_step':early,'late_cut_step':600,
                'cuts':{}}
            for name,cut in (('early',early),('late',600)):
                index=int(np.flatnonzero(a['captured_replan_steps']==cut)[0])
                case['cuts'][name]={'step':cut,'dxy_mm':float(a['dxy'][cut]*1000),'yaw_deg':float(a['yaw_error_deg'][cut]),
                    'camera_sha256':[{c:v['sha256'] for c,v in f.items()} for f in row['camera_receipts'][index]],
                    'prefix_action_sha256':hashlib.sha256(np.ascontiguousarray(a['action_xy'][:cut]).tobytes()).hexdigest()}
            eligible.append(case)
        eligible.sort(key=lambda c:c['seed']);eligible_by_seed[str(optimizer_seed)]=[c['seed'] for c in eligible]
        if not eligible:raise ValueError('no predeclared eligible angular-failure reference case')
        selected.append(eligible[0])
    source_row,source_a=common.episode_unit(common.ROOT/'runs/late_supervision_20261011/collection','collection','20287007')
    label_yaw=[float(source_a['yaw_error_deg'][q['step']]) for q in source_row['queries']]
    report={'status':'COMPLETE_OFFLINE','source_label_yaw_range_deg':[min(label_yaw),max(label_yaw)],
        'eligible_resets':eligible_by_seed,'selection_rule':'per optimizer seed choose lowest reset seed among shared failures reaching1000 steps, recorded contact before600, dxy600<=30mm and yaw600>5deg',
        'selection':selected,'teacher_action_queries':0,'training_updates':0,
        'interpretation':'supervised source windows begin already angle-aligned; selected new failures undergo large rotation after contact. Label-support mismatch is descriptive, not causal proof.'}
    out=common.ROOT/'reports/terminal_development_20261012';common.write_json(out/'N24_ROTATION_SUPPORT.json',report)
    plan=common.ROOT/'plans/20261012_rotation_reference';common.write_json(plan/'SELECTION.json',report)
    print({'source_label_yaw_range_deg':report['source_label_yaw_range_deg'],'selected':[(c['model'],c['seed'],c['early_cut_step'],c['cuts']['early']['yaw_deg'],c['cuts']['late']['yaw_deg']) for c in selected]})
    return report

if __name__=='__main__':analyze()
