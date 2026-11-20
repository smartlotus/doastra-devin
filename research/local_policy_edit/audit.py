from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.rotation_reference.runner import arrays_digest
from research import lane_provenance
from . import config
from .model import Patch


def main():
    cfg=config.load();config.validate(cfg)
    if common.read_json(config.RUN/'PIPELINE_STATE.json')['status']!='COMPLETE' or common.owner_alive(config.RUN):raise ValueError('released complete pilot required')
    er=config.RUN/'evaluation';rows=[];behavior=[];sources={}
    with np.load(cfg['patch_file'],allow_pickle=False) as material:bank={k:material[k] for k in material.files}
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    for name in cfg['models']:
        arm,seed=name.rsplit('_',1);patch=Patch(bank,int(seed))
        for state in cfg['states']:
            key=name+'|'+state['id'];unit=common.episode_unit(er,'evaluation',key)
            if unit is None:raise ValueError('missing registered policy/state')
            row,a=unit;cut=state['cut_step'];n=row['steps'];source=common.episode_unit(state['source_run'],state['source_stage'],state['source_key'])[1]
            original=common.episode_unit(state['bank_run'],'bank',state['bank_key'])[0]
            if not row['valid'] or not lane_provenance.reconcile(a)['matches'] or not np.array_equal(a['action_xy'][:cut],source['action_xy'][:cut]):raise ValueError('raw source/prefix/lanes differ')
            if row['cut_physical_sha256']!=original['physical_sha256'] or row['first_policy_input_sha256']!=original['input_sha256']:raise ValueError('paired cut/input differs')
            if row['base_sha256']!=cfg['base'][seed]['sha256'] or row['patch_sha256']!=common.sha256_file(cfg['patch_file']):raise ValueError('policy identity differs')
            d=np.linalg.norm(a['block_xy']-a['target_xy'],axis=1);hits=np.flatnonzero((d<=.015)&(a['yaw_error_deg']<=5))
            if not np.allclose(d,a['dxy'],rtol=0,atol=1e-12) or bool(len(hits))!=row['success'] or (len(hits) and hits[0]!=n) or (not len(hits) and n!=cut+state['continuation_steps']):raise ValueError('physical first attainment differs')
            if not all(v['healthy'] for receipt in row['camera_receipts'] for f in receipt for v in f.values()):raise ValueError('unhealthy saved camera')
            if len(a['edit_z'])!=row['policy_generations'] or row['policy_generations']!=(n-cut+5)//6:raise ValueError('actual postcut forward count differs')
            for i,(z,base) in enumerate(zip(a['edit_z'],a['edit_base'])):
                pred,info=patch.apply(z,base,arm)
                if not np.array_equal(pred,a['edit_prediction'][i]) or not np.array_equal(stats.unnormalize(pred).astype(np.float32),a['edit_out'][i]):raise ValueError('residual/gate reconstruction differs')
                for field in ('index','gate','weight','new_distance','old_distance'):
                    if info[field]!=a['edit_'+field][i]:raise ValueError('stored gate accounting differs')
                actual=a['action_xy'][cut+i*6:min(n,cut+(i+1)*6)]
                if not np.array_equal(actual,a['edit_out'][i][:len(actual)]):raise ValueError('edited chunk not actually executed')
            rows.append(row)
            behavior.append({'model':name,'state_id':state['id'],'success':row['success'],'continuation_actions':n-cut,
                'final_dxy_mm':float(d[-1]*1000),'final_yaw_deg':float(a['yaw_error_deg'][-1]),
                'block_path_mm':float(np.linalg.norm(np.diff(a['block_xy'][cut:],axis=0),axis=1).sum()*1000),
                'gate_active_fraction':float(np.mean(a['edit_weight']>0)),'mean_gate_weight':float(a['edit_weight'].mean())})
    calls=common.read_json(er/'CALLS.json')['attempted'];committed=sum(r['policy_generations'] for r in rows)
    if not committed<=calls<=cfg['max_forward_attempts'] or calls-committed>cfg['replay_allowance']:raise ValueError('work accounting differs')
    out={'status':'PASS','episodes':len(rows),'reading':config.decide(cfg,rows),'behavior':behavior,'actual_calls':calls,'committed_calls':committed,
         'optimizer_updates':0,'teacher_action_queries':0,'contract_digest':cfg['digest'],
         'scope':'source/action/gate/physical saved-evidence audit;known training-related cuts,not independent confirmation;later RGB receipts are not all raw pixels'}
    common.write_json(config.REPORT/'RAW_AUDIT.json',out)
    print('Local edit raw audit PASS:',len(rows),'units;',out['reading']['reading'])
    return out


if __name__=='__main__':main()
