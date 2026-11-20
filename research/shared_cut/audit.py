import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.rotation_reference.runner import arrays_digest
from research import lane_provenance
from . import config,model,runner


def main():
    cfg=config.load();config.validate(cfg)
    if common.read_json(config.RUN/'PIPELINE_STATE.json')['status']!='COMPLETE' or common.owner_alive(config.RUN):raise ValueError('released completed shared cut required')
    er=config.RUN/'evaluation';state=cfg['states'][0]
    br,ba=common.episode_unit(state['bank_run'],'bank',state['bank_key'])
    cr,ca=common.episode_unit(state['bank_run'],'first_prediction','common_input')
    if arrays_digest({k:ba[k] for k in ('cam_top','cam_side','joint_state')})!=br['input_sha256'] or cr['input_sha256']!=br['input_sha256'] or cr['physical_sha256']!=br['physical_sha256']:raise ValueError('common bank input/cache changed')
    with np.load(cfg['patch_file'],allow_pickle=False) as f:bank={k:f[k] for k in f.files}
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']));patch=model.Patch(bank,6102)
    src=common.episode_unit(state['source_run'],state['source_stage'],state['source_key'])[1]
    rows=[];behavior=[];first=[]
    for name in cfg['models']:
        arm=name.rsplit('_',1)[0];row,a=common.episode_unit(er,'evaluation',name+'|'+state['id'])
        cut=state['cut_step'];n=row['steps'];d=np.linalg.norm(a['block_xy']-a['target_xy'],axis=1);hits=np.flatnonzero((d<=.015)&(a['yaw_error_deg']<=5))
        if not row['valid'] or row['contract_digest']!=cfg['digest'] or not lane_provenance.reconcile(a)['matches'] or not np.array_equal(a['action_xy'][:cut],src['action_xy'][:cut]):raise ValueError('raw prefix/identity/provenance')
        if row['cut_physical_sha256']!=br['physical_sha256'] or row['first_policy_input_sha256']!=br['input_sha256']:raise ValueError('common cut/input pairing')
        if row['base_sha256']!=cfg['base']['6102']['sha256'] or row['patch_sha256']!=common.sha256_file(cfg['patch_file']):raise ValueError('head/patch identity')
        if not np.allclose(d,a['dxy'],rtol=0,atol=1e-12) or bool(len(hits))!=row['success'] or (len(hits) and hits[0]!=n) or (not len(hits) and n!=330):raise ValueError('physical first success')
        if not np.array_equal(a['edit_z'][0],ca['z']) or not np.array_equal(a['edit_base'][0],ca['base']):raise ValueError('first predictor not common')
        for i,(z,b) in enumerate(zip(a['edit_z'],a['edit_base'])):
            pred,info=patch.apply(z,b,arm,first=(i==0));out=stats.unnormalize(pred).astype(np.float32)
            if not np.array_equal(pred,a['edit_prediction'][i]) or not np.array_equal(out,a['edit_out'][i]):raise ValueError('reconstructed intervention output')
            for k in ('index','gate','weight','new_distance','old_distance'):
                if info[k]!=a['edit_'+k][i]:raise ValueError('intervention metadata')
            if not np.array_equal(out[:min(6,n-cut-i*6)],a['action_xy'][cut+i*6:min(n,cut+(i+1)*6)]):raise ValueError('intervention not executed')
        if row['policy_generations']!=(n-cut+5)//6 or not all(v['healthy'] for fs in row['camera_receipts'] for frame in fs for v in frame.values()):raise ValueError('query count/camera health')
        rows.append(row);first.append(a['edit_base'][0])
        motions={}
        for horizon in (6,18):
            stop=min(cut+horizon,n)
            motions[str(horizon)]={'steps':stop-cut,'dxy_before_mm':float(d[cut]*1000),'dxy_after_mm':float(d[stop]*1000),
                'yaw_before_deg':float(a['yaw_error_deg'][cut]),'yaw_after_deg':float(a['yaw_error_deg'][stop]),
                'block_path_mm':float(np.linalg.norm(np.diff(a['block_xy'][cut:stop+1],axis=0),axis=1).sum()*1000),
                'ee_path_mm':float(np.linalg.norm(np.diff(a['ee_xy'][cut:stop+1],axis=0),axis=1).sum()*1000),
                'specified_contact_steps':int(a['ee_block_contact'][cut:stop].sum())}
        behavior.append({'arm':arm,'success':row['success'],'continuation_steps':n-cut,'active_calls':int((a['edit_weight']>0).sum()),
            'first_weight':float(a['edit_weight'][0]),'first_support':int(a['edit_index'][0]),
            'final_dxy_mm':float(d[-1]*1000),'final_yaw_deg':float(a['yaw_error_deg'][-1]),'motion':motions})
    attempted=common.read_json(er/'CALLS.json')['attempted'];setup=common.read_json(config.RUN/'bank/CALLS.json')['attempted'];used=sum(r['policy_generations'] for r in rows)
    if not used<=attempted or setup+attempted>102 or setup+attempted-(1+used)>11:raise ValueError('common-cut cumulative work cap')
    gpu=common.read_json(er/'RESULT.json')['dedicated_gpu_checks']
    if not gpu or not all(g['compute_device']=='cuda:0' and 'NVIDIA' in g['gl_vendor'] and 'RTX 5060' in g['gl_renderer'] for g in gpu):raise ValueError('dedicated GPU evidence')
    out={'status':'PASS','episodes':3,'contract_digest':cfg['digest'],'reading':runner.decide(cfg,rows),'behavior':behavior,
        'common_first_input_sha256':br['input_sha256'],'common_cut_physical_sha256':br['physical_sha256'],
        'serving_requests':attempted,'first_prediction_preparation_requests':setup,'total_counted_requests':attempted+setup,
        'committed_serving_requests':used,'teacher_queries':0,'optimizer_updates':0,'dedicated_gpu_checks':gpu,
        'scope':'one newly rendered common development cut;shared first predictor,source/action/physics audit;not population inference or complete historical RGB reconstruction'}
    common.write_json(config.REPORT/'RAW_AUDIT.json',out);print('Shared cut raw audit PASS:',out['reading']);return out
