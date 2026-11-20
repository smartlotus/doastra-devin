"""CPU-only retrospective fit and rollout reading; no new optimization."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.angular_supervision import config,training
from research.baseline_stability.training import load_checkpoint
from .n26_result import require

OUT=common.ROOT/'reports/angular_supervision_20261012'


def main():
    import torch
    torch.set_num_threads(4)
    cfg=config.load();config.validate(cfg)
    audit=common.read_json(OUT/'N27_RAW_AUDIT.json')
    require(audit['status']=='PASS' and audit['reading']['reading']=='angular_local_gain_not_established','audited closed recipe required')
    angular=training.feature_pool(config.RUN/'features');old=training.feature_pool(cfg['old_features'])
    support=common.read_json(cfg['angular_manifest']);stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    paths={**{f'source_{seed}':v['run'] for seed,v in cfg['initial'].items()},**{m:str(config.RUN/'training'/m) for m in cfg['models']}}
    scores={};predictions={};first_matches=[];trajectory=[]
    for model,path in paths.items():
        payload,pointer=load_checkpoint(path)
        head=bridge.build_head(cfg['feature_dim'],{'head':cfg['head']});head.load_state_dict(payload['head']);head.eval()
        scores[model]={'endpoint_sha256':pointer['sha256']}
        for name,pool in (('angular',angular),('old_late',old)):
            with torch.inference_mode():pred=head(torch.as_tensor(pool['z'])).numpy()
            raw=stats.unnormalize(pred);truth=stats.unnormalize(pool['labels']);mask=pool['masks']
            error=np.abs(raw-truth)*1000
            per_context=(error*mask).sum((1,2))/mask.sum((1,2))
            groups=np.unique(pool['reset_seeds'])
            scores[model][name]={str(int(seed)):{'contexts':int((pool['reset_seeds']==seed).sum()),
                'mean_context_legal_coordinate_mae_mm':float(per_context[pool['reset_seeds']==seed].mean()),
                'p95_context_legal_coordinate_mae_mm':float(np.quantile(per_context[pool['reset_seeds']==seed],.95))} for seed in groups}
            if name=='angular':predictions[model]=raw
    for cell in cfg['states']:
        if not cell['id'].startswith('angular_'):continue
        first=next(i for i,s in enumerate(support['samples']) if s['reset_seed']==cell['seed'] and s['step']==cell['cut_step'])
        source_cell=next(c for c in support['selection'] if c['seed']==cell['seed'])
        teacher,truth=common.episode_unit(common.ROOT/'runs/banked_rotation_20261012/evaluation','evaluation',source_cell['id']+'|teacher')
        for model in cfg['models']:
            row,a=common.episode_unit(config.RUN/'evaluation','evaluation',model+'|'+cell['id'])
            idx=list(a['captured_replan_steps']).index(cell['cut_step'])
            recorded=a['captured_predicted_chunks'][idx]
            deviation=float(np.abs(recorded-predictions[model][first]).max())
            require(deviation<1e-6,'CPU archived input head does not reproduce first served chunk')
            first_matches.append({'model':model,'state_id':cell['id'],'max_abs_error_m':deviation,
                'teacher_first_chunk_mae_mm':float(np.abs(recorded-stats.unnormalize(angular['labels'][first])).mean()*1000)})
            cut=cell['cut_step'];tail=range(cut,row['steps']+1)
            samples=[step for step in (cut,cut+6,cut+24,cut+60,cut+120,cut+240,cut+400) if step<=row['steps']]
            trajectory.append({'model':model,'state_id':cell['id'],'success':row['success'],
                'minimum_distance_mm':float(a['dxy'][cut:].min()*1000),'minimum_yaw_deg':float(a['yaw_error_deg'][cut:].min()),
                'contact_steps':int(a['ee_block_contact'][cut:].sum()),
                'samples':[{'step':step,'distance_mm':float(a['dxy'][step]*1000),'yaw_deg':float(a['yaw_error_deg'][step]),
                    'teacher_distance_mm':float(truth['dxy'][min(step,teacher['steps'])]*1000),
                    'teacher_yaw_deg':float(truth['yaw_error_deg'][min(step,teacher['steps'])])} for step in samples]})
    deltas={}
    for seed in cfg['seeds']:
        deltas[str(seed)]={str(reset):{'source_mae_mm':scores[f'source_{seed}']['angular'][str(reset)]['mean_context_legal_coordinate_mae_mm'],
            'control_mae_mm':scores[f'control_{seed}']['angular'][str(reset)]['mean_context_legal_coordinate_mae_mm'],
            'candidate_mae_mm':scores[f'candidate_{seed}']['angular'][str(reset)]['mean_context_legal_coordinate_mae_mm']} for reset in np.unique(angular['reset_seeds'])}
    report={'status':'COMPLETE_OFFLINE','source_audit_sha256':common.sha256_file(OUT/'N27_RAW_AUDIT.json'),
        'scores':scores,'angular_comparisons':deltas,'first_served_chunk_checks':first_matches,'trajectories':trajectory,
        'new_teacher_action_queries':0,'new_training_updates':0,'new_reset_states':0,
        'scope':'retrospective fit on training/previously used states; no causal claim, new run, new supervised student-visitation RGB or independent generalization'}
    common.write_json(OUT/'N27_FIT_AND_TRAJECTORY_READING.json',report)
    print(deltas)
    return report


if __name__=='__main__':main()
