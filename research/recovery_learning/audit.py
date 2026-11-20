"""Recompute N33 from checksummed units; same-agent audit, not confirmation."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability.training import load_checkpoint
from research.late_supervision.training import state_digest
from research.angular_supervision.training import feature_pool
from research.rotation_reference.runner import arrays_digest
from research import lane_provenance
from . import config,training,features

def fit(cfg,endpoint,pool):
    import torch
    head=bridge.build_head(cfg['feature_dim'],{'head':cfg['head']})
    saved,_=load_checkpoint(endpoint);head.load_state_dict(saved['head']);head.eval()
    with torch.no_grad():pred=head(torch.as_tensor(pool['z']))
    target=torch.as_tensor(pool['labels']);mask=torch.as_tensor(pool['masks'])
    per=(torch.abs(pred-target)*mask).sum((1,2))/mask.sum((1,2))
    return {str(int(s)):float(per[pool['reset_seeds']==s].mean()) for s in np.unique(pool['reset_seeds'])}

def main():
    cfg=config.load();config.validate(cfg);run=config.RUN
    state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run):raise ValueError('released complete N33 required')
    recovery=feature_pool(run/'features');support=common.read_json(config.MANIFEST)
    features.validate_masks(recovery['labels'],recovery['masks'],[s['valid_lanes'] for s in support['samples']])
    if len(recovery['z'])!=53 or recovery['masks'].sum()!=626:raise ValueError('source53/313-lane mask count')
    rows=[];behavior=[];raw={};endpoints={};fit_rows={}
    for model in cfg['models']:
        endpoint=run/'training'/model;saved,pointer=load_checkpoint(endpoint)
        result=common.read_json(endpoint/'RESULT.json');seed=int(model.split('_')[1]);arm=model.split('_')[0]
        if (saved['step']!=200 or training.optimizer_steps(saved['optimizer'])!=3800
            or result['endpoint_sha256']!=pointer['sha256'] or result['contract_digest']!=cfg['digest']
            or saved['identity']!=f"{cfg['digest']}|{arm}|{seed}" or set(saved['sampler_rng'])!={'original','late','angular','coupled','recovery'}):
            raise ValueError('N33 complete matched endpoint identity')
        init=common.read_json(endpoint/'INITIALIZATION.json')
        if init['source_endpoint_sha256']!=cfg['initial'][str(seed)]['sha256'] or init['source_sampler_sha256']!=init['restored_source_sampler_sha256']:raise ValueError('source restoration')
        endpoints[model]={'sha256':pointer['sha256'],'sampler_sha256':state_digest(saved['sampler_rng']),'step':3800}
        fit_rows[model]={'recovery':fit(cfg,endpoint,recovery),'retained':fit(cfg,endpoint,feature_pool(cfg['coupled_features']))}
        for cell in cfg['states']:
            key=model+'|'+cell['id'];row,a=common.episode_unit(run/'evaluation','evaluation',key)
            if not lane_provenance.reconcile(a)['matches']:raise ValueError('action provenance')
            source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]
            bank=common.episode_unit(cell['bank_run'],'bank',cell['bank_key'])[0]
            cut=cell['cut_step'];count=len(a['action_xy'])
            if (not np.array_equal(a['action_xy'][:cut],source['action_xy'][:cut]) or count!=row['steps']
                or row['cut_physical_sha256']!=bank['physical_sha256'] or row['first_policy_input_sha256']!=bank['input_sha256']
                or row['endpoint_sha256']!=pointer['sha256'] or row['teacher_action_queries']!=0
                or not cut<count<=cut+cell['continuation_steps']):raise ValueError('prefix/bank/endpoint/bounded action admission')
            success=bool(a['dxy'][-1]<=.015 and a['yaw_error_deg'][-1]<=5)
            if success!=row['success'] or not row['valid'] or not row['camera_health_all_valid']:raise ValueError('raw success/camera validity')
            if not all(v['healthy'] for receipt in row['camera_receipts'] for frame in receipt for v in frame.values()):raise ValueError('camera receipts')
            rows.append(row);raw[key]=a
            d=a['dxy'][cut:];yaw=a['yaw_error_deg'][cut:];actions=a['action_xy'][cut:]
            marks=sorted(set([0,len(d)-1,*[min(t,len(d)-1) for t in (6,30,60,130,268,400)]]))
            snapshots=[{'continuation_step':t,'dxy_mm':float(d[t]*1000),'yaw_deg':float(yaw[t])} for t in marks]
            behavior.append({'model':model,'state_id':cell['id'],'success':success,'continuation_actions':count-cut,
                'final_dxy_mm':float(d[-1]*1000),'final_yaw_deg':float(yaw[-1]),'minimum_dxy_mm':float(d.min()*1000),
                'minimum_yaw_deg':float(yaw.min()),'fraction_distance_satisfied':float(np.mean(d<=.015)),
                'fraction_angle_satisfied':float(np.mean(yaw<=5)),'mean_action_norm':float(np.linalg.norm(actions,axis=1).mean()),
                'snapshots':snapshots})
    for seed in cfg['seeds']:
        if endpoints[f'control_{seed}']['sampler_sha256']!=endpoints[f'candidate_{seed}']['sampler_sha256']:raise ValueError('paired five streams')
    paired=[]
    for cell in cfg['states']:
        for seed in cfg['seeds']:
            control=next(r for r in rows if r['state_id']==cell['id'] and r['model']==f'control_{seed}')
            candidate=next(r for r in rows if r['state_id']==cell['id'] and r['model']==f'candidate_{seed}')
            paired.append({'state_id':cell['id'],'seed':seed,'control':control['success'],'candidate':candidate['success'],
                'success_delta_pp':100*(int(candidate['success'])-int(control['success'])),
                'final_dxy_delta_mm':1000*(candidate['final_dxy']-control['final_dxy']),
                'final_yaw_delta_deg':candidate['final_yaw_error_deg']-control['final_yaw_error_deg']})
    ledgers={}
    for name,path in [('features',run/'features'),*[(m,run/'training'/m) for m in cfg['models']],('evaluation',run/'evaluation')]:
        ledger=common.read_json(path/'budget_ledger.json')
        if not ledger.get('hard_time_cap') or ledger['spent_seconds']>=ledger['cap_seconds']:raise ValueError('hard budget accounting')
        ledgers[name]=ledger
    report={'status':'PASS','contract_digest':cfg['digest'],'result_sha256':common.sha256_file(run/'RESULT.json'),
        'reading':config.decide(cfg,rows),'endpoints':endpoints,'contexts':53,'source_executed_lanes':313,
        'training_updates':800,'episodes':len(rows),'teacher_action_queries':0,'new_reset_states':0,
        'behavior':behavior,'paired':paired,'offline_normalized_legal_lane_mae':fit_rows,'budgets':ledgers,
        'uncertainty':'two selected correlated states and two optimization descendants; no population CI or independent transfer inference',
        'audit_scope':'same Agent raw recomputation; not independent model review or independent data confirmation'}
    common.write_json(config.ROOT/'reports/recovery_learning_20261012/N33_RAW_AUDIT.json',report)
    print('N33 RAW AUDIT PASS',report['reading']['reading'])
    return 0
if __name__=='__main__':raise SystemExit(main())
