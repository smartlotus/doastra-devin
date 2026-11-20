import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research import lane_provenance
from . import config,runner
from .model import Patch


def main():
    cfg=config.load();config.validate(cfg)
    state=common.read_json(config.RUN/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(config.RUN):raise ValueError('released complete temporal matrix required')
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    with np.load(cfg['patch_file'],allow_pickle=False) as f:bank={k:f[k] for k in f.files}
    rows=[];behavior=[]
    for name in cfg['models']:
        arm,seed=name.rsplit('_',1)
        for reset in cfg['resets']:
            patch=Patch(bank,int(seed))
            row,a=common.episode_unit(config.RUN/'evaluation','evaluation',f'{name}|home|{reset["seed"]}')
            n=row['steps'];d=np.linalg.norm(a['block_xy']-a['target_xy'],axis=1);hits=np.flatnonzero((d<=.015)&(a['yaw_error_deg']<=5))
            if row['initial_state_sha256']!=reset['initial_state_sha256'] or row['base_sha256']!=cfg['base'][seed]['sha256'] or row['contract_digest']!=cfg['digest']:raise ValueError('temporal identity')
            if not row['valid'] or not lane_provenance.reconcile(a)['matches'] or not np.allclose(d,a['dxy'],rtol=0,atol=1e-12):raise ValueError('temporal physics/actions')
            if bool(len(hits))!=row['success'] or (len(hits) and hits[0]!=n) or (not len(hits) and n!=1000):raise ValueError('temporal first success')
            if row['policy_generations']!=(n+5)//6 or len(a['edit_z'])!=row['policy_generations']:raise ValueError('temporal query count')
            for i,(z,b) in enumerate(zip(a['edit_z'],a['edit_base'])):
                pred,info=patch.apply(z,b,arm);out=stats.unnormalize(pred).astype(np.float32)
                if not np.array_equal(pred,a['edit_prediction'][i]) or not np.array_equal(out,a['edit_out'][i]):raise ValueError('temporal sequential output reconstruction')
                for k in ('index','gate','weight','new_distance','old_distance'):
                    if info[k]!=a['edit_'+k][i]:raise ValueError('temporal metadata:'+k)
                actual=a['action_xy'][i*6:min(n,(i+1)*6)]
                if not np.array_equal(out[:len(actual)],actual):raise ValueError('temporal chunk not executed')
            if not all(v['healthy'] for fs in row['camera_receipts'] for frame in fs for v in frame.values()):raise ValueError('camera health')
            active=np.flatnonzero(a['edit_weight']>0);idx=a['edit_index'][active]
            if arm=='sequence' and len(idx)>1 and not np.all(np.diff(idx)==1):raise ValueError('chronological suffix broken')
            behavior.append({'model':name,'reset_seed':reset['seed'],'success':row['success'],'steps':n,
               'final_dxy_mm':float(d[-1]*1000),'final_yaw_deg':float(a['yaw_error_deg'][-1]),'active_calls':int(len(active)),
               'active_support_indices':idx.tolist(),'repeated_active_indices':int(len(idx)-len(set(idx.tolist()))),
               'last100_ee_path_mm':float(np.linalg.norm(np.diff(a['ee_xy'][max(0,n-100):],axis=0),axis=1).sum()*1000),
               'last100_block_path_mm':float(np.linalg.norm(np.diff(a['block_xy'][max(0,n-100):],axis=0),axis=1).sum()*1000)})
            rows.append(row)
    used=sum(r['policy_generations'] for r in rows);calls=common.read_json(config.RUN/'evaluation/CALLS.json')['attempted']
    if not used<=calls<=cfg['max_forward_attempts'] or calls-used>cfg['replay_allowance']:raise ValueError('scientific budget')
    out={'status':'PASS','episodes':len(rows),'contract_digest':cfg['digest'],'reading':runner.decide(cfg,rows),'behavior':behavior,
         'attempted_calls':calls,'committed_calls':used,'replay_calls':calls-used,'teacher_queries':0,'optimizer_updates':0,
         'scope':'all saved action/physical/sequential-memory units;selected development resets;not all RGB reconstruction or novel method confirmation'}
    common.write_json(config.REPORT/'RAW_AUDIT.json',out)
    print('Temporal raw audit PASS:',len(rows),out['reading']['reading']);return out
